"""版本感知检索（docs/version-chain.md 第 8 节）：按"今天"（as_of）和问题里的学年，给检索结果标版本状态，
把同族里更合适的版本补进来、排到前面；lookup_versions 是给以后的工具调用用的只读函数。

几条原则：
- 只看当前实例能看到的文档：公开实例里，非公开的同族版本、取代关系一概当作不存在（不泄露"有更新的内部版本"）。
- 只有本人确认过（confirmed）的取代关系才会把旧版从上下文里拿掉；proposed 的只降到后面、加说明。
- 状态判断不了（unknown、没有任何日期）就不加说明：试过标"状态未知"，模型会把它说成"可能已过期"。
"""
import re
from dataclasses import dataclass, field
from datetime import date

import psycopg

from app.retrieval.hits import Hit, fetch_hits
from app.version_status import DEFERRED, NOT_AVAILABLE, OUTDATED   # 状态码（三种时间怎么分）在那边定义
from app.versions import public_text


@dataclass
class VMeta:
    doc_id: str
    family_id: str
    family_title: str
    lang: str
    access: str
    academic_year: str | None
    issued_on: str | None
    effective_from: date | None
    effective_to: date | None
    validity: str
    version_status: str
    confidence: str | None
    checked_at: date | None
    basis: str | None
    translation_of: str | None
    supersedes: list[tuple[str, str]] = field(default_factory=list)      # (旧版 doc_id, 状态)
    superseded_by: list[tuple[str, str]] = field(default_factory=list)   # (新版 doc_id, 状态)


def load_meta(conn: psycopg.Connection, include_private: bool) -> dict[str, VMeta]:
    where = "" if include_private else " WHERE v.access = 'public'"
    meta = {}
    for r in conn.execute(f"""
            SELECT v.doc_id, v.family_id, f.title, v.lang, v.access, v.academic_year, v.issued_on,
                   v.effective_from, v.effective_to, v.validity, v.version_status, v.confidence, v.checked_at,
                   v.basis, v.translation_of
            FROM document_version v JOIN document_family f ON f.family_id = v.family_id{where}"""):
        meta[r[0]] = VMeta(*r)
    for new, old, st in conn.execute("SELECT doc_id, supersedes, status FROM version_supersedes"):
        if new in meta and old in meta:                 # 看不到的一方：整条关系当作不存在
            meta[new].supersedes.append((old, st))
            meta[old].superseded_by.append((new, st))
    for m in meta.values():
        if m.translation_of not in meta:
            m.translation_of = None
    return meta


# ---------- 日期和学年 ----------

def academic_year_of(d: date) -> str:
    """法国学年 9 月开始：2026-12-12 → 2026-27，2027-03-01 → 2026-27。"""
    y = d.year if d.month >= 9 else d.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


_RANGE = re.compile(r"(?<!\d)(20\d\d)\s*[-/–~～至到]\s*(?:20)?(\d\d)(?!\d)")
_FALL = re.compile(r"(?:rentr[ée]e|fall|autumn|septembre|september)\s*(?:de\s*|of\s*)?(20\d\d)"
                   r"|(20\d\d)\s*年?\s*(?:秋季|秋天|秋|9\s*月|九月)", re.I)


def target_year(q: str) -> str | None:
    """问题里明确写的学年：2026-27、2026/2027、2027 年秋季、rentrée 2027。只有一个年份（"2027 年"）不算。"""
    for m in _RANGE.finditer(q):
        y, yy = int(m.group(1)), int(m.group(2))
        if (y + 1) % 100 == yy:
            return f"{y}-{yy:02d}"
    m = _FALL.search(q)
    if m:
        y = int(m.group(1) or m.group(2))
        return f"{y}-{(y + 1) % 100:02d}"
    return None


def _after(partial: str | None, d: date) -> bool:
    """只写到年或年月的日期是否晚于 d（按共同前缀比较；前缀相同算不晚于）。"""
    if not partial:
        return False
    iso = d.isoformat()
    n = min(len(partial), len(iso))
    return partial[:n] > iso[:n]


def _year_label(m: VMeta) -> str:
    return f"{m.academic_year} 学年" if m.academic_year else (f"{m.issued_on} 的版本" if m.issued_on else "")


# ---------- 状态 ----------

@dataclass
class VStatus:
    code: str                 # current / parallel / upcoming / other_year / older_edition / superseded / expired /
                              # unpublished / not_effective / stale / unknown
    note: str = ""            # 给模型看的说明，空 = 不加
    prefer: list[str] = field(default_factory=list)    # 应该补进来、排在前面的同族版本
    hard: bool = False        # 已确认的整份取代：更合适的版本在上下文里时，旧版可以拿掉

    @property
    def outdated(self) -> bool:
        return self.code in OUTDATED


def _siblings(m: VMeta, meta: dict[str, VMeta]) -> list[VMeta]:
    """同族里的其他版次（不算自己和自己的翻译版）。"""
    return [x for x in meta.values() if x.family_id == m.family_id and x.doc_id != m.doc_id
            and x.doc_id != m.translation_of and x.translation_of != m.doc_id]


def _available(x: VMeta, as_of: date) -> bool:
    """as_of 那天已经发布、也没写着还没生效。只知道学年、不知道发布日期的，不当作没发布。"""
    return not _after(x.issued_on, as_of) and not (x.effective_from and as_of < x.effective_from)


def _pick(cands: list[VMeta], lang: str, as_of: date) -> list[str]:
    """候选里挑最新的版次（先去掉 as_of 时还没发布、没生效的；去掉被候选里别的版本取代的；
    都有文件日期时只留最新的），每个版次一份，同语言优先。"""
    cands = [x for x in cands if _available(x, as_of)]
    ids = {x.doc_id for x in cands}
    cands = [x for x in cands if not any(n in ids for n, _ in x.superseded_by)]
    if cands and all(x.issued_on for x in cands):
        last = max(x.issued_on for x in cands)
        cands = [x for x in cands if x.issued_on == last]
    out, seen = [], set()
    for x in sorted(cands, key=lambda x: (x.lang != lang, x.doc_id)):
        key = x.translation_of or x.doc_id
        if key not in seen and x.doc_id not in seen:
            seen |= {x.doc_id, key}
            out.append(x.doc_id)
    return out


def _validity_holds(m: VMeta, as_of: date) -> bool:
    """validity 是核对那天的状态：as_of 在核对日之后，或和核对日在同一学年里，才用它。
    （同一学年：核对日比评测的 as_of 晚一两天时，不该因此把现行文件当成"还没发布"。）"""
    return m.checked_at is None or as_of >= m.checked_at or academic_year_of(as_of) == academic_year_of(m.checked_at)


def status_of(m: VMeta, meta: dict[str, VMeta], as_of: date, target: str | None = None) -> VStatus:
    """m 在 as_of 这天、对问题里的学年 target（没写就是 None）来说是什么状态。"""
    explicit = target is not None
    tgt = target or academic_year_of(as_of)
    today_ish = _validity_holds(m, as_of)
    sibs = _siblings(m, meta)

    # 1. 写明的生效区间、文件日期
    if _after(m.issued_on, as_of):
        return VStatus("unpublished", f"｜版本：{m.issued_on} 发布的版本，{as_of} 时这份文件还没有发布")
    if m.effective_from and as_of < m.effective_from:
        return VStatus("not_effective", f"｜版本：已发布，{m.effective_from} 起生效，{as_of} 时还没生效")
    if m.effective_to and as_of > m.effective_to:
        return VStatus("expired", f"｜状态：已过期（{m.effective_to} 失效）")

    # 2. 整份取代：新版在 as_of 时已经有了
    newer = [(n, st) for n, st in m.superseded_by if _available(meta[n], as_of)]
    # 问题写明了学年、而取代它的新版都不是那一学年：按学年判断（指向问的那一学年的版本），不按取代判断。
    # 12-13 版本专项测试 vd-03：问 2025-26 时，2026-27 的二月版被判"已被九月版取代"，补进来的是 2026-27 版
    if newer and not (explicit and m.academic_year and all(meta[n].academic_year != tgt for n, _ in newer)):
        hard = any(st == "confirmed" for _, st in newer)
        labels = "、".join(f"{n}（{_year_label(meta[n]) or '新版'}）" for n, _ in newer)
        return VStatus("superseded", f"｜版本：已被 {labels} 取代" + ("" if hard else "（取代关系未经确认）"),
                       prefer=[n for n, _ in newer], hard=hard)

    # 3. 同一学年有更晚发布的版次（例：EC-Lille 双学位课程 2025-26 学年的 2025-06 版和 2026-07 版）
    #    问题写明的是别的学年时跳过，交给第 4 步按学年指向问的那一学年
    if m.academic_year and m.issued_on and not (explicit and m.academic_year != tgt):
        later = [x for x in sibs if x.academic_year == m.academic_year and x.issued_on and x.issued_on > m.issued_on
                 and _available(x, as_of)]
        if later:
            best = max(x.issued_on for x in later)
            return VStatus("older_edition", f"｜版本：{m.academic_year} 学年 {m.issued_on} 的版本；同一学年有更新的版本（{best}）",
                           prefer=_pick([x for x in later if x.issued_on == best], m.lang, as_of))

    # 4. 按学年
    if m.academic_year:
        same = [x for x in sibs if x.academic_year == tgt and _available(x, as_of)]
        if explicit:
            if m.academic_year == tgt:
                return VStatus("current", f"｜版本：{m.academic_year} 学年（问题问的就是这一学年）")
            return VStatus("other_year", f"｜版本：{m.academic_year} 学年，不是问题问的 {tgt} 学年"
                           + ("" if same else f"；资料里没有 {as_of} 时已发布的 {tgt} 学年版本"), prefer=_pick(same, m.lang, as_of))
        if today_ish and m.validity == "active":
            par = [x for x in sibs if x.validity == "active" and x.academic_year and x.academic_year != m.academic_year
                   and _validity_holds(x, as_of) and _available(x, as_of)]
            if par:
                years = "、".join(sorted({m.academic_year, *(x.academic_year for x in par)}))
                return VStatus("parallel", f"｜版本：{m.academic_year} 学年（批次）。同一文件的 {years} 几个批次现在都有效，"
                               "问题没写是哪一批：分别说明，并请用户确认自己属于哪一批", prefer=_pick(par, m.lang, as_of))
            return VStatus("current", f"｜版本：{m.academic_year} 学年（现行）")
        if m.academic_year == tgt:
            return VStatus("current", f"｜版本：{m.academic_year} 学年（按日期适用）")
        if m.academic_year > tgt:
            # 已发布（或发布日期不详）、管以后学年的文件：不是"还没发布"（12-13：2026-02 发布的 2026-27 版
            # Fact Sheet 在 2026-03 被判成还没发布）
            same = [x for x in sibs if x.academic_year == tgt and _available(x, as_of)]
            when = f"{m.issued_on} 已发布" if m.issued_on else "发布日期不详"
            return VStatus("upcoming", f"｜版本：{m.academic_year} 学年的版本（{when}），{as_of} 所在的 {tgt} 学年还没到它"
                           + ("" if same else f"；资料里没有 {tgt} 学年的版本"), prefer=_pick(same, m.lang, as_of))
        if m.academic_year < tgt:
            later = [x for x in sibs if x.academic_year and m.academic_year < x.academic_year <= tgt
                     and _available(x, as_of)]
            if later:
                best = max(x.academic_year for x in later)
                return VStatus("other_year", f"｜版本：{m.academic_year} 学年旧版；同一文件有 {best} 学年的版本",
                               prefer=_pick([x for x in later if x.academic_year == best], m.lang, as_of))
            if m.validity == "archived":
                return VStatus("expired", f"｜状态：archived（{m.academic_year} 学年的旧版本，可能已过期）")
            if not today_ish:
                return VStatus("expired", f"｜状态：{m.academic_year} 学年的资料，{tgt} 学年时已不是当年的版本，可能已过期")
            return VStatus("stale", f"｜版本：{m.academic_year} 学年，没有找到更新的版本，内容可能已经变化")

    # 5. 没有学年：按文件日期比同族的新版次
    if m.issued_on:
        later = [x for x in sibs if x.issued_on and x.issued_on > m.issued_on and _available(x, as_of)]
        if later:
            best = max(x.issued_on for x in later)
            return VStatus("older_edition", f"｜版本：{m.issued_on} 的版本；同一文件有更新的版本（{best}）",
                           prefer=_pick([x for x in later if x.issued_on == best], m.lang, as_of))

    # 6. 只剩核对日的 validity（as_of 早于核对的学年时不用：2026 年核对时已归档，不等于 2021 年也已归档）
    if m.validity == "archived" and today_ish:
        when = f"（{_year_label(m)}）" if _year_label(m) else ""
        return VStatus("expired", f"｜状态：archived（旧版本，可能已过期）{when}")
    if m.validity == "active" and today_ish:
        return VStatus("current")
    return VStatus("unknown")


# ---------- 用在检索结果上 ----------

def _nearest_chunk(conn: psycopg.Connection, doc_id: str, like_chunk: str, model: str) -> str | None:
    """同族另一个版本里和这条结果最像的那一块（向量最近）。"""
    row = conn.execute("""
        SELECT c.chunk_id FROM embedding e JOIN chunk c ON c.chunk_id = e.chunk_id
        JOIN section s ON s.section_id = c.section_id
        WHERE s.doc_id = %s AND e.model = %s
        ORDER BY e.vector <=> (SELECT vector FROM embedding WHERE chunk_id = %s AND model = %s) LIMIT 1""",
                       (doc_id, model, like_chunk, model)).fetchone()
    return row[0] if row else None


def apply_versions(conn: psycopg.Connection, hits: list[Hit], q: str, as_of: date, model: str,
                   include_private: bool, extra: int = 2, *, campus: str | None = None) -> list[Hit]:
    """给每条结果标版本状态；把同族里更合适的版本补进来（最多 extra 条，接在触发它的那条前面）；
    过时版本的段落和结果里新版的对应段落正文逐字相同（规范化后）时，并进新版那一条（记在 also_in），
    把位置让给别的资料：内容一样的旧版只会挤占名额。内容不同的旧版留着，版本题要的正是它。
    不用向量相似度判断"相同"：只改了一个数字的段落（学分 2 → 1）相似度接近 1，会把版本差异并掉。
    同族里过时的版本排到合适版本后面；已确认被整份取代、而新版也在上下文里的旧版拿掉。"""
    meta = load_meta(conn, include_private)
    tgt = target_year(q)
    for h in hits:
        if h.doc_id in meta:
            st = status_of(meta[h.doc_id], meta, as_of, tgt)
            h.version_code, h.version_note = st.code, st.note

    # 已经在结果里的段落（按 chunk 和章节算）；翻译版在结果里的文档不再补（同一内容换个语言）。
    # 12-12 原来按文档算：新版文档在结果里、但进来的是另一段时，旧版那一段对应的新版段落补不进来（dev-045）
    chunks = {c for h in hits for c in h.chunk_ids}
    sections = {h.section_id for h in hits}
    translated = {meta[h.doc_id].translation_of for h in hits if h.doc_id in meta} - {None}
    out: list[Hit] = []
    added = 0
    for h in hits:
        m = meta.get(h.doc_id)
        if m is not None and added < extra:
            st = status_of(m, meta, as_of, tgt)
            for d in st.prefer:
                if d in translated or added >= extra:
                    continue
                cid = _nearest_chunk(conn, d, h.chunk_ids[0], model)
                if cid is None or cid in chunks:
                    continue
                got = fetch_hits(conn, [(cid, h.score)], include_private, campus=campus)
                if got and got[0].section_id not in sections:
                    g = got[0]
                    sg = status_of(meta[d], meta, as_of, tgt)
                    g.version_code, g.version_note, g.added_by_version = sg.code, sg.note, True
                    out.append(g)
                    chunks.add(cid)
                    sections.add(g.section_id)
                    added += 1
        out.append(h)

    # 过时版本和结果里新版的对应段落内容相同：并进新版那一条
    out = _merge_same(conn, out, meta, as_of, tgt)

    # 同族里过时的排到不过时的后面（保持其余相对顺序）
    fam = {h.doc_id: meta[h.doc_id].family_id for h in out if h.doc_id in meta}
    ordered: list[Hit] = []
    for h in out:
        if h in ordered:
            continue
        if h.version_code in DEFERRED:
            for g in out:
                if g not in ordered and g is not h and fam.get(g.doc_id) == fam.get(h.doc_id) \
                        and g.version_code not in DEFERRED:
                    ordered.append(g)
        ordered.append(h)

    # as_of 那天还没发布、还没生效的文件排到最后（不在同一族里也排）
    ordered = [h for h in ordered if h.version_code not in NOT_AVAILABLE] + \
              [h for h in ordered if h.version_code in NOT_AVAILABLE]

    # 已确认的整份取代：新版在上下文里、问题又没问旧版那一年，旧版拿掉
    docs_in = {h.doc_id for h in ordered}
    final = []
    for h in ordered:
        m = meta.get(h.doc_id)
        if m is not None and h.version_code == "superseded":
            st = status_of(m, meta, as_of, tgt)
            if st.hard and any(d in docs_in for d in st.prefer):
                continue
        final.append(h)
    return final


def _body(text: str) -> str:
    """去掉开头的 [章节路径]，规范化空白和大小写。"""
    text = text.split("] ", 1)[-1] if text.startswith("[") else text
    return re.sub(r"\s+", " ", text).strip().lower()


def _merge_same(conn, hits: list[Hit], meta: dict[str, VMeta], as_of: date, tgt: str | None) -> list[Hit]:
    """过时版本的结果，每一块正文都能在结果里更合适版本（prefer）的块中逐字找到时，才并进去。
    一条结果可能是同一节合并起来的几块：只比第一块会把后面内容不同的旧版整条删掉（12-13 Codex 审查第 3 条）。"""
    texts = _chunk_texts(conn, [c for h in hits for c in h.chunk_ids])
    out = []
    for h in hits:
        st = status_of(meta[h.doc_id], meta, as_of, tgt) if h.doc_id in meta else None
        target = None
        if st is not None and st.code in DEFERRED and st.prefer:
            bodies = {_body(texts.get(c, "")): g for g in hits if g is not h and g.doc_id in st.prefer
                      for c in g.chunk_ids}
            mine = [_body(texts.get(c, "")) for c in h.chunk_ids]
            if mine and all(b and b in bodies for b in mine):
                target = bodies[mine[0]]
        if target is not None:
            target.also_in.append(h.citation)
        else:
            out.append(h)
    return out


def _chunk_texts(conn, chunk_ids: list[str]) -> dict[str, str]:
    if not chunk_ids:
        return {}
    return dict(conn.execute("SELECT chunk_id, text FROM chunk WHERE chunk_id = ANY(%s)", (chunk_ids,)).fetchall())


# ---------- 只读工具的基础函数 ----------

def lookup_versions(conn: psycopg.Connection, doc_id: str | None = None, family_id: str | None = None,
                    as_of: date | None = None, academic_year: str | None = None,
                    include_private: bool = False) -> dict:
    """查一份文档（或一个文档族）的所有版本，以及 as_of 那天各自的状态。只读。
    看不到的文档（公开实例里的非公开文档）和不存在的文档返回同样的结果，不泄露它存在。"""
    as_of = as_of or date.today()
    meta = load_meta(conn, include_private)
    if doc_id is not None:
        if doc_id not in meta:
            return {"found": False}
        family_id = meta[doc_id].family_id
    members = sorted((m for m in meta.values() if m.family_id == family_id),
                     key=lambda m: (m.academic_year or "", m.issued_on or "", m.doc_id))
    if not members:
        return {"found": False}
    # 公开实例：依据、族名提到看不到的文档时不给（和导出公开版本信息用同一条规则）
    show = (lambda t: t) if include_private else (lambda t: public_text(t, set(meta)) or None)
    versions, prefer = [], []
    for m in members:
        st = status_of(m, meta, as_of, academic_year)
        if st.code in ("current", "parallel"):
            prefer.append(m.doc_id)
        versions.append({
            "doc_id": m.doc_id, "lang": m.lang, "access": m.access,
            "academic_year": m.academic_year, "issued_on": m.issued_on,
            "effective_from": m.effective_from.isoformat() if m.effective_from else None,
            "effective_to": m.effective_to.isoformat() if m.effective_to else None,
            "validity": m.validity, "checked_at": m.checked_at.isoformat() if m.checked_at else None,
            "version_status": m.version_status, "confidence": m.confidence, "basis": show(m.basis),
            "translation_of": m.translation_of,
            "supersedes": [{"doc_id": d, "status": s} for d, s in m.supersedes],
            "superseded_by": [{"doc_id": d, "status": s} for d, s in m.superseded_by],
            "status": st.code, "note": st.note.lstrip("｜"),
        })
    parallel = any(v["status"] == "parallel" for v in versions)
    return {"found": True, "family_id": family_id, "family_title": show(members[0].family_title) or family_id,
            "as_of": as_of.isoformat(), "academic_year": academic_year or academic_year_of(as_of),
            "versions": versions, "applicable": prefer, "needs_clarification": parallel and academic_year is None}
