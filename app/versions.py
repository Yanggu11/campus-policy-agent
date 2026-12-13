"""文档版本元数据：从文档收集文件夹的 versions.csv 读出来，校验后写进数据库。

versions.csv 是版本信息的唯一来源（规则见 docs/version-chain.md 第 4 节）：文档族、翻译、取代关系、学年、
文件日期、生效区间、当前状态。数据库里的这些字段都由这里算出来，所以重新入库以后再跑一次就能恢复。

用法（在仓库根目录）：
    uv run python -m app.versions init                 # 没有 versions.csv 时，按 manifest 生成初稿（每份文档自成一族）
    uv run python -m app.versions check                # 只校验 versions.csv
    uv run python -m app.versions migrate [--write]    # 给旧数据库加版本相关的列和表（默认只打印 SQL）
    uv run python -m app.versions apply [--write]      # 默认 dry-run：打印变更报告；--write 时先备份再写入
    uv run python -m app.versions restore out/backups/versions-<时间>.json --write
    uv run python -m app.versions export-public        # 导出公开文档的清单和版本信息到 metadata/（进仓库，公开评测复现用）
"""
import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path

import psycopg

from app.config import settings
from app.ingest.manifest import DocRecord, load_manifest

COLUMNS = ["doc_id", "family_id", "family_title", "translation_of", "supersedes", "academic_year",
           "issued_on", "effective_from", "effective_to", "validity", "checked_at", "confidence",
           "status", "basis"]
VALIDITY = {"active", "archived", "unknown"}
CONFIDENCE = {"high", "medium", "low", ""}
STATUS = {"manifest", "proposed", "confirmed"}
YEAR_RE = re.compile(r"^\d{4}-\d{2}$")                       # 2026-27
PARTIAL_DATE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")    # 2021 / 2021-02 / 2021-02-01
BACKUP_DIR = Path("out/backups")
MIGRATIONS = Path(__file__).resolve().parent.parent / "db" / "migrations"


@dataclass
class VersionRow:
    doc_id: str
    family_id: str
    family_title: str = ""
    translation_of: str = ""
    supersedes: list[str] = field(default_factory=list)
    academic_year: str = ""
    issued_on: str = ""
    effective_from: str = ""
    effective_to: str = ""
    validity: str = "unknown"
    checked_at: str = ""
    confidence: str = ""
    status: str = "manifest"
    basis: str = ""


def _parse(row: dict) -> VersionRow:
    vals = {k: (row.get(k) or "").strip() for k in COLUMNS}
    vals["supersedes"] = [s.strip() for s in vals["supersedes"].split(";") if s.strip()]
    vals["validity"] = vals["validity"] or "unknown"
    vals["status"] = vals["status"] or "manifest"
    return VersionRow(**vals)


def load_versions(path: Path) -> list[VersionRow]:
    with path.open(encoding="utf-8", newline="") as f:
        return [_parse(r) for r in csv.DictReader(f)]


def save_versions(path: Path, rows: list[VersionRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r.doc_id):
            d = asdict(r)
            d["supersedes"] = ";".join(r.supersedes)
            w.writerow(d)


def rows_from_manifest(records: list[DocRecord]) -> list[VersionRow]:
    """初稿：每份文档自成一族，翻译和状态照抄 manifest。manifest 里的 effective_date 多是文件日期，放进 issued_on。"""
    rows = []
    for r in records:
        issued = r.effective_date if PARTIAL_DATE_RE.match(r.effective_date or "") else ""
        rows.append(VersionRow(
            doc_id=r.doc_id, family_id=r.doc_id, family_title=r.title, translation_of=r.pair_id,
            issued_on=issued, validity=r.validity if r.validity in VALIDITY else "unknown",
            status="manifest", basis="manifest 初稿"))
    # 翻译对合成一族：族名用编号小的那份
    by_id = {r.doc_id: r for r in rows}
    for r in rows:
        other = by_id.get(r.translation_of)
        if other and other.doc_id < r.doc_id:
            r.family_id, r.family_title = other.family_id, other.family_title
    return rows


# ---------- 校验 ----------

def _before(a: str, b: str) -> bool | None:
    """a 是否早于 b。支持只写到年或年月；共同前缀相同就判断不了，返回 None。"""
    if not a or not b:
        return None
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return None
    return a[:n] < b[:n]


def _is_date(s: str) -> bool:
    try:
        date.fromisoformat(s)
        return True
    except ValueError:
        return False


def _cycle(edges: dict[str, list[str]]) -> list[str] | None:
    """取代关系里找环，找到就返回环上的文档。"""
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        state[n] = 1
        stack.append(n)
        for m in edges.get(n, []):
            if state.get(m) == 1:
                return stack[stack.index(m):] + [m]
            if m not in state and (c := visit(m)):
                return c
        state[n] = 2
        stack.pop()
        return None

    for n in sorted(edges):
        if n not in state and (c := visit(n)):
            return c
    return None


def validate(rows: list[VersionRow], docs: dict[str, dict],
             manifest: dict[str, DocRecord] | None = None) -> tuple[list[str], list[str]]:
    """docs：要入库的文档 {doc_id: {"lang": ...}}。返回 (错误, 警告)；有错误就不能写库。"""
    errors, warns = [], []
    by_id: dict[str, VersionRow] = {}
    for r in rows:
        if r.doc_id in by_id:
            errors.append(f"{r.doc_id}: 重复的行")
        by_id[r.doc_id] = r
    for d in sorted(set(docs) - set(by_id)):
        errors.append(f"{d}: 要入库，但 versions.csv 里没有这一行")
    for d in sorted(set(by_id) - set(docs)):
        warns.append(f"{d}: versions.csv 里有，但不在可入库的文档里（已排除或没加 --include-private），忽略")

    titles: dict[str, set[str]] = {}
    for r in rows:
        if r.doc_id not in docs:
            continue
        p = f"{r.doc_id}:"
        if not r.family_id:
            errors.append(f"{p} family_id 不能为空")
        titles.setdefault(r.family_id, set()).add(r.family_title)
        if r.validity not in VALIDITY:
            errors.append(f"{p} validity 只能是 {sorted(VALIDITY)}")
        if r.confidence not in CONFIDENCE:
            errors.append(f"{p} confidence 只能是 high / medium / low")
        if r.status not in STATUS:
            errors.append(f"{p} status 只能是 {sorted(STATUS)}")
        if r.academic_year and not (YEAR_RE.match(r.academic_year)
                                    and int(r.academic_year[5:]) == (int(r.academic_year[:4]) + 1) % 100):
            errors.append(f"{p} academic_year 要写成 2026-27 这种相邻两年")
        if r.issued_on and not PARTIAL_DATE_RE.match(r.issued_on):
            errors.append(f"{p} issued_on 要写成 YYYY、YYYY-MM 或 YYYY-MM-DD")
        for k in ("effective_from", "effective_to", "checked_at"):
            v = getattr(r, k)
            if v and not _is_date(v):
                errors.append(f"{p} {k} 要写成 YYYY-MM-DD")
        if _is_date(r.effective_from) and _is_date(r.effective_to) and r.effective_from > r.effective_to:
            errors.append(f"{p} effective_from 晚于 effective_to")

        t = by_id.get(r.translation_of) if r.translation_of else None
        if r.translation_of:
            if t is None or r.translation_of not in docs:
                errors.append(f"{p} translation_of 指向的 {r.translation_of} 不在入库文档里")
            else:
                if t.translation_of != r.doc_id:
                    errors.append(f"{p} 和 {t.doc_id} 的翻译关系不对称（对方写的是 {t.translation_of or '空'}）")
                if t.family_id != r.family_id:
                    errors.append(f"{p} 翻译版 {t.doc_id} 不在同一族")
                if docs[t.doc_id].get("lang") == docs[r.doc_id].get("lang"):
                    errors.append(f"{p} 翻译版 {t.doc_id} 语言相同")
                if {r.validity, t.validity} == {"active", "archived"}:
                    errors.append(f"{p} 和翻译版 {t.doc_id} 一个 active、一个 archived")

        for old in r.supersedes:
            o = by_id.get(old)
            if old == r.doc_id:
                errors.append(f"{p} 不能取代自己")
            elif o is None or old not in docs:
                errors.append(f"{p} 取代的 {old} 不在入库文档里")
            else:
                if o.family_id != r.family_id:
                    errors.append(f"{p} 取代的 {old} 不在同一族")
                for k in ("academic_year", "issued_on", "effective_from"):
                    if _before(getattr(r, k), getattr(o, k)):
                        errors.append(f"{p} {k} 早于被它取代的 {old}，新旧可能写反了")
                if o.validity == "active" and (o.academic_year == r.academic_year):
                    warns.append(f"{old}: 被 {r.doc_id} 取代却仍标 active，学年也相同；确认 basis 里写了理由")

    for fid, ts in titles.items():
        if len(ts) > 1:
            errors.append(f"族 {fid}: family_title 不一致 {sorted(ts)}")
    if c := _cycle({r.doc_id: r.supersedes for r in rows if r.doc_id in docs}):
        errors.append(f"取代关系有环：{' → '.join(c)}")

    # 同族同语言、学年相同、都标 active 的版本，已知的生效区间不能重叠
    act = [r for r in rows if r.doc_id in docs and r.validity == "active" and _is_date(r.effective_from)]
    for i, a in enumerate(act):
        for b in act[i + 1:]:
            if (a.family_id, a.academic_year, docs[a.doc_id].get("lang")) != \
               (b.family_id, b.academic_year, docs[b.doc_id].get("lang")):
                continue
            a_end, b_end = a.effective_to or "9999-12-31", b.effective_to or "9999-12-31"
            if a.effective_from <= b_end and b.effective_from <= a_end:
                errors.append(f"{a.doc_id} 和 {b.doc_id}: 同族同语言同学年、都 active，生效区间重叠")

    if manifest:
        for r in rows:
            m = manifest.get(r.doc_id)
            if m is None or r.doc_id not in docs:
                continue
            if (m.pair_id or "") != r.translation_of:
                warns.append(f"{r.doc_id}: 翻译关系和 manifest 的 pair_id 不一致（{m.pair_id or '空'} → {r.translation_of or '空'}）")
            if m.validity in VALIDITY and m.validity != r.validity:
                warns.append(f"{r.doc_id}: validity 和 manifest 不一致（{m.validity} → {r.validity}）")
    return errors, warns


# ---------- 目标状态、比对、写库 ----------

VFIELDS = ("family_id", "translation_of", "academic_year", "issued_on", "effective_from", "effective_to", "validity",
           "version_status", "confidence", "checked_at", "basis")   # 后四个：判断有没有经本人确认、可信度、核对日、依据


@dataclass
class State:
    families: dict[str, dict]                # family_id → {title, publisher, doc_kind}
    versions: dict[str, dict]                # doc_id → {VFIELDS}
    supersedes: set[tuple[str, str, str]]    # (新, 旧, 状态)：状态取声明这条关系那一行的 status


def desired_state(rows: list[VersionRow], present: set[str],
                  family_info: dict[str, dict]) -> tuple[State, list[str]]:
    """present：数据库里已有的 doc_id。family_info：doc_id → {publisher, doc_kind}（族的发布方、类型取族里编号最小的那份）。
    指向还没入库文档的关系先不写，记警告。"""
    warns = []
    fams: dict[str, dict] = {}
    vers: dict[str, dict] = {}
    sup: set[tuple[str, str]] = set()
    for r in sorted(rows, key=lambda r: r.doc_id):
        if r.doc_id not in present:
            continue
        if r.family_id not in fams:
            info = family_info.get(r.doc_id, {})
            fams[r.family_id] = {"title": r.family_title or r.doc_id, "publisher": info.get("publisher"),
                                 "doc_kind": info.get("doc_kind", "other")}
        tr = r.translation_of if r.translation_of in present else None
        if r.translation_of and tr is None:
            warns.append(f"{r.doc_id}: 翻译版 {r.translation_of} 还没入库，翻译关系先不写")
        vers[r.doc_id] = {"family_id": r.family_id, "translation_of": tr,
                          "academic_year": r.academic_year or None, "issued_on": r.issued_on or None,
                          "effective_from": r.effective_from or None, "effective_to": r.effective_to or None,
                          "validity": r.validity, "version_status": r.status, "confidence": r.confidence or None,
                          "checked_at": r.checked_at or None, "basis": r.basis or None}
        for old in r.supersedes:
            if old in present:
                sup.add((r.doc_id, old, r.status))
            else:
                warns.append(f"{r.doc_id}: 被取代的 {old} 还没入库，取代关系先不写")
    return State(fams, vers, sup), warns


def current_state(conn: psycopg.Connection) -> State:
    fams = {f: {"title": t, "publisher": p, "doc_kind": k} for f, t, p, k in
            conn.execute("SELECT family_id, title, publisher, doc_kind FROM document_family")}
    vers = {}
    for row in conn.execute(f"SELECT doc_id, {', '.join(VFIELDS)} FROM document_version"):
        d = dict(zip(("doc_id",) + VFIELDS, row))
        for k in ("effective_from", "effective_to", "checked_at"):
            d[k] = d[k].isoformat() if d[k] else None
        vers[d.pop("doc_id")] = d
    sup = conn.execute("SELECT doc_id, supersedes, status FROM version_supersedes").fetchall()
    return State(fams, vers, {tuple(x) for x in sup})


@dataclass
class Changes:
    family_add: dict[str, dict] = field(default_factory=dict)
    family_update: dict[str, tuple[dict, dict]] = field(default_factory=dict)
    family_drop: list[str] = field(default_factory=list)
    version_update: dict[str, dict[str, tuple]] = field(default_factory=dict)   # doc_id → {字段: (旧, 新)}
    sup_add: set[tuple[str, str, str]] = field(default_factory=set)
    sup_drop: set[tuple[str, str, str]] = field(default_factory=set)

    def count(self) -> int:
        return (len(self.family_add) + len(self.family_update) + len(self.family_drop)
                + sum(len(v) for v in self.version_update.values()) + len(self.sup_add) + len(self.sup_drop))


def diff(cur: State, want: State) -> Changes:
    ch = Changes()
    for f, v in want.families.items():
        if f not in cur.families:
            ch.family_add[f] = v
        elif cur.families[f] != v:
            ch.family_update[f] = (cur.families[f], v)
    used = {v["family_id"] for v in want.versions.values()}
    # 库里有、但 versions.csv 没管到的文档（例如只入库了一部分）保留原来的族
    used |= {v["family_id"] for d, v in cur.versions.items() if d not in want.versions}
    ch.family_drop = sorted(f for f in cur.families if f not in want.families and f not in used)
    for d, v in want.versions.items():
        old = cur.versions.get(d, {})
        delta = {k: (old.get(k), v[k]) for k in VFIELDS if old.get(k) != v[k]}
        if delta:
            ch.version_update[d] = delta
    managed = set(want.versions)
    ch.sup_add = want.supersedes - cur.supersedes
    ch.sup_drop = {p for p in cur.supersedes - want.supersedes if p[0] in managed}
    return ch


def report(ch: Changes, rows: list[VersionRow] | None = None) -> str:
    proposed = {r.doc_id for r in rows or [] if r.status == "proposed"}
    lines = [f"共 {ch.count()} 处变更"]
    for f, v in sorted(ch.family_add.items()):
        lines.append(f"+ 族 {f}：{v['title']}")
    for f, (a, b) in sorted(ch.family_update.items()):
        lines.append(f"~ 族 {f}：{a} → {b}")
    for f in ch.family_drop:
        lines.append(f"- 族 {f}（不再有文档）")
    for d, delta in sorted(ch.version_update.items()):
        mark = "（proposed）" if d in proposed else ""
        lines.append(f"~ {d}{mark}：" + "；".join(f"{k} {a} → {b}" for k, (a, b) in delta.items()))
        if delta.get("translation_of", (None, None))[0] and not delta["translation_of"][1]:
            lines.append(f"  ！{d} 的翻译关系会被删掉，确认是有意的")
    for n, o, st in sorted(ch.sup_add):
        lines.append(f"+ {n} 取代 {o}（{st}）")
    for n, o, st in sorted(ch.sup_drop):
        lines.append(f"- {n} 不再取代 {o}（原 {st}）")
    return "\n".join(lines)


def backup(conn: psycopg.Connection, out_dir: Path = BACKUP_DIR) -> Path:
    """写库前把版本相关的三张表存成 JSON（内容字段不动，所以只存这些）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    s = current_state(conn)
    path = out_dir / f"versions-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"families": s.families, "versions": s.versions,
                                "supersedes": sorted(s.supersedes)}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return path


def write(conn: psycopg.Connection, ch: Changes, want: State) -> None:
    """一个事务里写完：先建族，再改文档（翻译关系最后写，避免指向还没归族的文档），再改取代关系，最后删空族。"""
    with conn.transaction():
        for f, v in {**ch.family_add, **{f: b for f, (_, b) in ch.family_update.items()}}.items():
            conn.execute("""INSERT INTO document_family (family_id, title, publisher, doc_kind)
                            VALUES (%s, %s, %s, %s)
                            ON CONFLICT (family_id) DO UPDATE SET title = EXCLUDED.title,
                                publisher = EXCLUDED.publisher, doc_kind = EXCLUDED.doc_kind""",
                         (f, v["title"], v["publisher"], v["doc_kind"]))
        for d in ch.version_update:
            v = want.versions[d]
            conn.execute("""UPDATE document_version SET family_id = %s, academic_year = %s, issued_on = %s,
                                effective_from = %s, effective_to = %s, validity = %s, version_status = %s,
                                confidence = %s, checked_at = %s, basis = %s WHERE doc_id = %s""",
                         (v["family_id"], v["academic_year"], v["issued_on"], v["effective_from"],
                          v["effective_to"], v["validity"], v["version_status"], v["confidence"],
                          v["checked_at"], v["basis"], d))
        for d in ch.version_update:
            conn.execute("UPDATE document_version SET translation_of = %s WHERE doc_id = %s",
                         (want.versions[d]["translation_of"], d))
        for n, o, _ in ch.sup_drop:
            conn.execute("DELETE FROM version_supersedes WHERE doc_id = %s AND supersedes = %s", (n, o))
        for n, o, st in ch.sup_add:
            conn.execute("INSERT INTO version_supersedes (doc_id, supersedes, status) VALUES (%s, %s, %s)", (n, o, st))
        for f in ch.family_drop:
            conn.execute("DELETE FROM document_family WHERE family_id = %s", (f,))
    conn.commit()   # 前面的查询已经开了隐式事务，上面的 transaction() 只是保存点，这里提交


def restore(conn: psycopg.Connection, path: Path) -> Changes:
    """按备份恢复：把备份当成目标状态，和现在比对后写回。旧备份里没有的字段（后加的列）按现状保留。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    cur = current_state(conn)
    sup = {tuple(x) if len(x) == 3 else (x[0], x[1], "proposed") for x in data["supersedes"]}
    versions = {d: {**cur.versions[d], **v} for d, v in data["versions"].items() if d in cur.versions}
    want = State(data["families"], versions, sup)
    ch = diff(cur, want)
    ch.sup_drop = cur.supersedes - want.supersedes
    write(conn, ch, want)
    return ch


# ---------- 入口 ----------

def family_info(records: list[DocRecord]) -> dict[str, dict]:
    from app.ingest.store import doc_kind
    return {r.doc_id: {"publisher": r.publisher or None, "doc_kind": doc_kind(r)} for r in records}


def sync(conn: psycopg.Connection, docs_dir: Path, include_private: bool, write_db: bool,
         quiet: bool = False) -> Changes | None:
    """入库命令结束时调用，也是 apply 子命令的实现。校验不过就不写，返回 None。"""
    path = docs_dir / "versions.csv"
    if not path.exists():
        print(f"没有 {path}，先运行 python -m app.versions init")
        return None
    records = load_manifest(docs_dir, include_private)
    rows = load_versions(path)
    docs = {r.doc_id: {"lang": r.lang, "access": r.access} for r in records}
    errors, warns = validate(rows, docs, {r.doc_id: r for r in records})
    present = {d for (d,) in conn.execute("SELECT doc_id FROM document_version")}
    want, w2 = desired_state([r for r in rows if r.doc_id in docs], present, family_info(records))
    for w in warns + w2:
        if not quiet:
            print("警告：", w)
    if errors:
        for e in errors:
            print("错误：", e)
        print(f"versions.csv 有 {len(errors)} 处错误，没有写库")
        conn.rollback()
        return None
    ch = diff(current_state(conn), want)
    print(report(ch, rows))
    if write_db and ch.count():
        print(f"已备份到 {backup(conn)}")
        write(conn, ch, want)
        print("已写入数据库")
    elif ch.count():
        print("dry-run：没有写库，加 --write 写入")
    # 上面的查询开了隐式事务；不结束的话，调用方之后的 conn.transaction() 会变成保存点，关连接时被回滚
    conn.commit()
    return ch


def _applied(conn: psycopg.Connection) -> set[str]:
    conn.execute("""CREATE TABLE IF NOT EXISTS schema_migration (
                        name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
    done = {n for (n,) in conn.execute("SELECT name FROM schema_migration")}
    # 001 是在有这张记录表之前执行的：看 version_supersedes 表在不在
    if "001_version_chain.sql" not in done and conn.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = 'version_supersedes'").fetchone():
        conn.execute("INSERT INTO schema_migration (name) VALUES ('001_version_chain.sql')")
        done.add("001_version_chain.sql")
    conn.commit()
    return done


def migrate(conn: psycopg.Connection, write_db: bool) -> None:
    """按文件名顺序执行 db/migrations/ 里还没执行过的脚本；执行前备份版本相关的表。"""
    done = _applied(conn)
    todo = [f for f in sorted(MIGRATIONS.glob("*.sql")) if f.name not in done]
    if not todo:
        print("没有要执行的迁移")
        return
    for f in todo:
        print(f"== {f.name}\n{f.read_text(encoding='utf-8')}")
    if not write_db:
        print("dry-run：没有执行，加 --write 执行")
        return
    print(f"已备份到 {backup_legacy(conn)}")
    for f in todo:
        with conn.transaction():
            for stmt in _statements(f.read_text(encoding="utf-8")):
                conn.execute(stmt)
            conn.execute("INSERT INTO schema_migration (name) VALUES (%s)", (f.name,))
        conn.commit()
        print(f"已执行 {f.name}")


def _statements(sql: str) -> list[str]:
    """去掉注释后按分号拆成单条语句（迁移脚本里没有函数体，分号只做分隔）。"""
    body = "\n".join(line.split("--", 1)[0] for line in sql.splitlines())
    return [s.strip() for s in body.split(";") if s.strip()]


def backup_legacy(conn: psycopg.Connection) -> Path:
    """迁移前的备份：表结构可能是旧的，按现有的列整表存下来。"""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in ("document_family", "document_version", "version_supersedes"):
        if conn.execute("SELECT 1 FROM information_schema.tables WHERE table_name = %s", (t,)).fetchone():
            cols = [c for (c,) in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = %s ORDER BY ordinal_position",
                (t,))]
            out[t] = {"columns": cols, "rows": conn.execute(f"SELECT * FROM {t}").fetchall()}
    path = BACKUP_DIR / f"pre-migration-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    conn.commit()
    return path


PUBLIC_MANIFEST_COLS = ["doc_id", "title", "url", "archive_url", "archived_at", "type", "lang", "pair_id",
                        "publisher", "version", "status", "local_path", "sha256", "downloaded_at"]


_DOC_ID = re.compile(r"\bcl-\d{3}\b")


def public_text(text: str | None, visible: set[str]) -> str:
    """给公开实例看的依据、族名：提到看不到的文档（非公开文件）时整段不给。
    只把编号换成"非公开文件"仍会泄露"有一份内部文件"（12-13 Codex 审查第 4 条），和 lookup_versions
    "看不到的文档和不存在的文档返回一样"的原则冲突。"""
    text = text or ""
    return "" if any(d not in visible for d in _DOC_ID.findall(text)) else text


def export_public(docs_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """公开评测复现用：只导出公开文档的清单和版本信息。
    指向非公开文档的翻译、取代关系去掉；依据、族名提到非公开文档的整段不导出（public_text）；manifest 的备注不导出。"""
    with (docs_dir / "manifest.csv").open(encoding="utf-8", newline="") as f:
        man = list(csv.DictReader(f))
    public = {r["doc_id"] for r in man if r["status"] == "done"}
    hidden = {r["doc_id"] for r in man} - public
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path, v_path = out_dir / "public-manifest.csv", out_dir / "public-versions.csv"
    with m_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PUBLIC_MANIFEST_COLS)
        w.writeheader()
        for r in man:
            if r["doc_id"] in public:
                w.writerow({k: r.get(k, "") if not (k == "pair_id" and r.get(k) in hidden) else ""
                            for k in PUBLIC_MANIFEST_COLS})
    rows = []
    for r in load_versions(docs_dir / "versions.csv"):
        if r.doc_id not in public:
            continue
        r.translation_of = r.translation_of if r.translation_of in public else ""
        r.supersedes = [x for x in r.supersedes if x in public]
        r.basis = public_text(r.basis, public)
        r.family_title = public_text(r.family_title, public) or r.family_id
        rows.append(r)
    save_versions(v_path, rows)
    return m_path, v_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "check", "migrate", "apply", "restore", "export-public"])
    ap.add_argument("backup_file", nargs="?", type=Path)
    ap.add_argument("--docs-dir", type=Path, default=settings.docs_dir)
    ap.add_argument("--include-private", action="store_true", default=settings.include_private)
    ap.add_argument("--write", action="store_true", help="真的写库（默认只打印变更）")
    ap.add_argument("--out-dir", type=Path, default=Path("metadata"), help="export-public 的输出目录（进仓库）")
    args = ap.parse_args()
    path = args.docs_dir / "versions.csv"

    if args.cmd == "init":
        if path.exists():
            sys.exit(f"{path} 已存在，不覆盖")
        save_versions(path, rows_from_manifest(load_manifest(args.docs_dir, include_private=True)))
        print(f"已生成 {path}")
        return
    if args.cmd == "check":
        records = load_manifest(args.docs_dir, args.include_private)
        errors, warns = validate(load_versions(path), {r.doc_id: {"lang": r.lang} for r in records},
                                 {r.doc_id: r for r in records})
        for w in warns:
            print("警告：", w)
        for e in errors:
            print("错误：", e)
        print(f"{len(errors)} 处错误，{len(warns)} 条警告")
        sys.exit(1 if errors else 0)

    if args.cmd == "export-public":
        for p in export_public(args.docs_dir, args.out_dir):
            print(f"已导出 {p}")
        return

    from app.db import connect
    with connect() as conn:
        if args.cmd == "migrate":
            migrate(conn, args.write)
        elif args.cmd == "apply":
            sync(conn, args.docs_dir, args.include_private, args.write)
        elif args.cmd == "restore":
            if not args.backup_file:
                sys.exit("要给出备份文件")
            if not args.write:
                print("dry-run：加 --write 才恢复")
                return
            print(report(restore(conn, args.backup_file)))


if __name__ == "__main__":
    main()
