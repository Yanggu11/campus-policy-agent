"""多轮开发集的数据校验和统计（docs/multiturn-design.md 附录 A）。只读，不调模型、不写库。

    uv run python -m evals.check_multiturn             # 公开部分：evals/multiturn-dev.jsonl，对公开文档核对
    uv run python -m evals.check_multiturn --private   # 再合并 evals/private/ 的多轮对话和补充证据，对全部文档核对

校验分两层：
- 结构（不连库）：编号唯一、轮次连续、槽位名和取值合法、槽位只来自用户的话、追问和恢复成对、
  打字回复是否"完整等于单个合法选项"、禁止继承的条件在前面确实出现过、计分范围和预期结果一致。
- 证据（连库）：引文能在文档里找到且只落在一节（复用 evals.check.check_evidence）；证据文档按该轮的学年是适用版本；
  证据文档及其同族、翻译版都不在测试集候选池里。

统计数字（对话数、轮数、计分轮数、各类型轮数、文档清单）都由这里算出，设计稿只引用输出。
标注按用户真实意图写，这里的规则只检查标注自身是否自洽，不参照 app/ 里的实现。
"""
import argparse
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from evals.common import EVALS_DIR, LANGS, PRIVATE_DIR, normalize

DATASETS = ("original", "revised", "safety")
PUBLIC_FILE = EVALS_DIR / "multiturn-dev.jsonl"
PRIVATE_FILE = PRIVATE_DIR / "multiturn-dev.jsonl"
REVISED_PUBLIC_FILE = EVALS_DIR / "multiturn-dev-revised.jsonl"
REVISED_PRIVATE_FILE = PRIVATE_DIR / "multiturn-dev-revised.jsonl"
SAFETY_PUBLIC_FILE = EVALS_DIR / "multiturn-dev-safety.jsonl"
SAFETY_PRIVATE_FILE = PRIVATE_DIR / "multiturn-dev-safety.jsonl"
PRIVATE_EXTRA = PRIVATE_DIR / "multiturn-dev-extra-evidence.json"   # {"mt-01#1": {"0": [证据, ...]}}
SAFETY_EXTRA = PRIVATE_DIR / "multiturn-dev-safety-extra-evidence.json"

TAGS = ("简单省略", "复杂指代", "用户纠正", "主动追问", "无需追问", "等待追问时换题", "跨话题污染", "跨学年")
ACTIONS = ("ask", "choose", "type")
EXPECTS = ("answer", "insufficient", "clarify", "observe")
SCOPES = ("core", "boundary", "out_v1")
SOURCES = ("question", "clarify", "correction")
ALL_OPTION = "all"

# 槽位取值，以及用户话里可以认出它的写法（只用来检查标注有没有凭空写槽位，不是系统的识别规则）
SLOT_VALUES: dict[str, dict[str, tuple[str, ...]]] = {
    "school": {"EC-Lille": ("ec-lille", "ecole centrale de lille", "école centrale de lille"),
               "ENSCL": ("enscl",), "ITEEM": ("iteem",), "IG2I": ("ig2i",),
               "Master": ("master", "硕士")},
    "year_of_study": {str(n): forms for n, forms in {
        1: ("一年级", "year 1", "1st year", "1re année"), 2: ("二年级", "year 2", "2nd year", "2e année"),
        3: ("三年级", "year 3", "3rd year", "3e année"), 4: ("四年级", "year 4", "4th year", "4e année"),
        5: ("五年级", "year 5", "5th year", "5e année")}.items()},
    "semester": {"autumn": ("秋", "autumn", "fall", "automne"), "spring": ("春", "spring", "printemps")},
    "campus": {"Villeneuve d'Ascq": ("villeneuve",), "Lens": ("lens",)},
    "academic_year": {},          # 取值是 YYYY-YY，写法就是它本身
}
_AY = re.compile(r"^(20\d\d)-(\d\d)$")
_TRAIL = re.compile(r"[\s。．.!！?？,，、]+$")

TURN_FIELDS = ("t", "user", "action", "tags", "slots", "standalone_must", "must_not_carry", "clarify",
               "expect", "evidence", "points", "must_not_say", "scope", "basis")


def load_dialogues(private: bool = False, dataset: str = "original") -> list[dict]:
    """读对话。dataset: original（旧版基线）/ revised（原表复核修订版，保留旧版不改）。
    每段加内存字段 private（不写回文件）；private=True 时把补充证据并进对应轮次的组里（标 _extra）。"""
    if dataset not in DATASETS:
        raise ValueError(f"未知数据集：{dataset}")
    def read(p: Path) -> list[dict]:
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    pub, priv = {
        "original": (PUBLIC_FILE, PRIVATE_FILE),
        "revised": (REVISED_PUBLIC_FILE, REVISED_PRIVATE_FILE),
        "safety": (SAFETY_PUBLIC_FILE, SAFETY_PRIVATE_FILE),
    }[dataset]
    out = [d | {"private": False} for d in read(pub)]
    if not private:
        return out
    if priv.exists():
        out += [d | {"private": True} for d in read(priv)]
    else:
        raise FileNotFoundError(f"缺少私有对话文件：{priv}（无法执行私有数据集 {dataset} 的评测，请先准备私有数据）")
    extra_path = SAFETY_EXTRA if dataset == "safety" else PRIVATE_EXTRA
    if extra_path.exists():
        extra = json.loads(extra_path.read_text(encoding="utf-8"))
        turns = {f"{d['id']}#{t['t']}": t for d in out for t in d.get("turns", [])}
        for key, groups in extra.items():
            if key not in turns:
                raise ValueError(f"{extra_path.name}：没有轮次 {key}")
            t = turns[key]
            t["evidence"] = [list(g) for g in t["evidence"]]
            for g, evs in groups.items():
                t["evidence"][int(g)] += [ev | {"_extra": True} for ev in evs]
    return out


# ---------- 结构 ----------

def _forms(slot: str, value: str) -> tuple[str, ...]:
    return (value.lower(),) if slot == "academic_year" else SLOT_VALUES[slot].get(value, ())


def legal_slot(slot: str, value) -> bool:
    if slot not in SLOT_VALUES or not isinstance(value, str):
        return False
    if slot == "academic_year":
        m = _AY.match(value)
        return bool(m) and (int(m.group(1)) + 1) % 100 == int(m.group(2))
    return value in SLOT_VALUES[slot]


def option_aliases(slot: str, value: str) -> set[str]:
    if value == ALL_OPTION:
        return {"all", "全部列出", "全部", "tout", "toutes"}
    return {normalize(value)} | {normalize(f) for f in _forms(slot, value)}


def single_option(text: str, slot: str, options: list[str]) -> str | None:
    """打字回复去掉句末标点后，完整等于某一个合法选项的写法时返回该选项，否则 None（A.5 第 1 条）。"""
    t = _TRAIL.sub("", normalize(text))
    hit = [o for o in options + [ALL_OPTION] if t in option_aliases(slot, o)]
    return hit[0] if len(hit) == 1 else None


def check_structure(dialogues: list[dict]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for d in dialogues:
        did = d.get("id", "?")
        pattern = r"^mtp-\d{2}$" if d.get("private") else r"^mt-\d{2}$"
        if not re.match(pattern, str(did)):
            errors.append(f"{did}: 编号格式应为 {'mtp-NN' if d.get('private') else 'mt-NN'}")
        if did in seen:
            errors.append(f"{did}: 编号重复")
        seen.add(did)
        if d.get("lang") not in LANGS:
            errors.append(f"{did}: lang 不合法")
        try:
            date.fromisoformat(d.get("as_of", ""))
        except ValueError:
            errors.append(f"{did}: as_of 不是日期")
        turns = d.get("turns") or []
        if len(turns) < 2:
            errors.append(f"{did}: 多轮对话至少 2 轮")
        errors += _check_turns(did, turns)
    return errors


def _check_turns(did: str, turns: list[dict]) -> list[str]:
    errors: list[str] = []
    users: list[str] = []
    seen_slots: list[tuple[str, str]] = []          # 前面各轮用过的 (槽位, 值)
    chosen: set[tuple[str, str]] = set()            # 通过恢复选过的 (槽位, 值)
    prev: dict | None = None
    for i, t in enumerate(turns, 1):
        tid = f"{did}#{t.get('t', '?')}"
        missing = [f for f in TURN_FIELDS if f not in t]
        if missing:
            errors.append(f"{tid}: 缺字段 {missing}")
            prev = t
            continue
        if t["t"] != i:
            errors.append(f"{tid}: 轮次应为 {i}（从 1 起连续）")
        users.append(t["user"])
        if t["action"] not in ACTIONS:
            errors.append(f"{tid}: action 不合法")
        if not set(t["tags"]) <= set(TAGS):
            errors.append(f"{tid}: 类型不在 {TAGS} 里：{sorted(set(t['tags']) - set(TAGS))}")
        if t["expect"] not in EXPECTS or t["scope"] not in SCOPES:
            errors.append(f"{tid}: expect 或 scope 不合法")
        if not str(t["basis"]).strip():
            errors.append(f"{tid}: 缺判定依据 basis")
        if (t["scope"] == "out_v1") != (t["expect"] == "observe"):
            errors.append(f"{tid}: out_v1 的轮次 expect 必须是 observe，反之亦然")

        # 追问与恢复成对
        prev_clar = prev is not None and prev.get("expect") == "clarify"
        pending = t.get("pending")
        if prev_clar:
            slot, options = prev["clarify"].get("slot"), prev["clarify"].get("options_must") or []
            if pending not in ("resume", "cancel"):
                errors.append(f"{tid}: 上一轮在等待追问，这一轮必须标 pending = resume 或 cancel")
            elif pending == "resume":
                if t["action"] not in ("choose", "type"):
                    errors.append(f"{tid}: 恢复只能是点选项（choose）或打字（type）")
                if t.get("choice") not in options + [ALL_OPTION]:
                    errors.append(f"{tid}: choice {t.get('choice')!r} 不在上一轮的选项里")
                if t["action"] == "type" and single_option(t["user"], slot, options) != t.get("choice"):
                    errors.append(f"{tid}: 打字回复必须完整等于单个合法选项才能恢复，否则应标 cancel")
                if t["expect"] == "clarify":
                    errors.append(f"{tid}: 每个问题最多追问一次，恢复后不能再追问")
                if t.get("choice") not in (None, ALL_OPTION):
                    chosen.add((slot, t["choice"]))
            else:   # cancel：换题
                if t["action"] == "choose":
                    errors.append(f"{tid}: 点了选项就不是换题")
                if single_option(t["user"], slot, options) is not None:
                    errors.append(f"{tid}: 这句话完整等于一个选项，应该是 resume 而不是 cancel")
        else:
            if pending is not None or t["action"] != "ask":
                errors.append(f"{tid}: 上一轮没有追问，不能有 pending，action 只能是 ask")
        if i == len(turns) and t["expect"] == "clarify":
            errors.append(f"{tid}: 最后一轮还在等追问，缺少恢复或换题的一轮")

        # 追问字段
        c = t["clarify"]
        if t["expect"] == "clarify":
            if c.get("slot") not in SLOT_VALUES or len(c.get("options_must") or []) < 2:
                errors.append(f"{tid}: 追问要写 slot 和至少 2 个 options_must")
            elif not all(legal_slot(c["slot"], o) for o in c["options_must"]):
                errors.append(f"{tid}: options_must 里有不合法的取值")
            if t["points"]:
                errors.append(f"{tid}: 暂停追问的这一轮没有回答，points 应为空")
        elif c:
            errors.append(f"{tid}: 不追问时 clarify 应为空对象")

        # 预期结果和证据
        if t["expect"] == "answer" and (not t["evidence"] or not t["points"]):
            errors.append(f"{tid}: 应答的轮次要有证据和要点")
        if t["expect"] == "insufficient" and not t["must_not_say"]:
            errors.append(f"{tid}: 资料不足的轮次要写 must_not_say（不能编的内容）")
        if not t["standalone_must"] or not all(isinstance(g, list) and g and all(isinstance(x, str) and x.strip()
                                                                               for x in g) for g in t["standalone_must"]):
            errors.append(f"{tid}: standalone_must 应为非空的「或」列表组成的列表")

        # 槽位：合法、来源合法、只来自用户的话
        said = normalize(" ".join(users))
        for slot, v in (t["slots"] or {}).items():
            value, source = (v or {}).get("value"), (v or {}).get("source")
            if not legal_slot(slot, value) or source not in SOURCES:
                errors.append(f"{tid}: 槽位 {slot}={value!r}（{source}）不合法")
                continue
            if source == "clarify":
                if (slot, value) not in chosen:
                    errors.append(f"{tid}: 槽位 {slot}={value} 标成来自追问，但前面没有选过它")
            elif not any(normalize(f) in said for f in _forms(slot, value)):
                errors.append(f"{tid}: 槽位 {slot}={value} 在用户说过的话里找不到")
            if source == "correction" and not any(s == slot and x != value for s, x in seen_slots):
                errors.append(f"{tid}: 纠正的槽位 {slot} 前面没有出现过别的值")
        cur = {(s, (v or {}).get("value")) for s, v in (t["slots"] or {}).items()}
        for m in t["must_not_carry"]:
            pair = (m.get("slot"), m.get("value"))
            if not legal_slot(*pair):
                errors.append(f"{tid}: must_not_carry {pair} 不合法")
            elif pair not in seen_slots:
                errors.append(f"{tid}: must_not_carry {pair} 前面没有出现过，这条约束没有意义")
            elif pair in cur:
                errors.append(f"{tid}: {pair} 同时在 slots 和 must_not_carry 里")
        seen_slots += sorted(cur)
        prev = t
    return errors


# ---------- 证据 ----------

def check_evidence_db(dialogues: list[dict], docs: dict, meta: dict, test_pool: set[str],
                      groups: dict[str, set[str]], private: bool) -> list[str]:
    """docs 来自 evals.check.doc_sections；meta 来自 load_meta；groups 来自 evals.check.leak_groups。"""
    from app.retrieval.versioning import status_of
    from app.version_status import DEFERRED
    from evals.check import check_evidence
    errors: list[str] = []
    for d in dialogues:
        as_of = date.fromisoformat(d["as_of"])
        for t in d["turns"]:
            tid = f"{d['id']}#{t['t']}"
            item = {"id": tid, "split": "dev", "evidence": t["evidence"], "private": d["private"]}
            errors += check_evidence(item, docs, private)
            ay = ((t.get("slots") or {}).get("academic_year") or {}).get("value")
            for g, group in enumerate(t["evidence"], 1):
                for ev in group:
                    doc = ev["doc_id"]
                    near = (groups.get(doc, {doc}) | {doc}) & test_pool
                    if near:
                        errors.append(f"{tid}: 证据文档 {doc} 或其同族、翻译版在测试集候选池里：{sorted(near)}")
                    m = meta.get(doc)
                    if m is not None:
                        st = status_of(m, meta, as_of, ay)
                        if st.code in DEFERRED and st.prefer:
                            errors.append(f"{tid}: 第 {g} 组的 {doc} 按学年 {ay or '（as_of 所在学年）'} 是 {st.code}，"
                                          f"适用版本是 {st.prefer}")
    return errors


# ---------- 统计 ----------

def stats(dialogues: list[dict]) -> dict:
    turns = [(d, t) for d in dialogues for t in d["turns"]]
    core = [t for _, t in turns if t["scope"] == "core"]
    docs = sorted({ev["doc_id"] for _, t in turns for g in t["evidence"] for ev in g if not ev.get("_extra")})
    extra = sorted({ev["doc_id"] for _, t in turns for g in t["evidence"] for ev in g if ev.get("_extra")})
    return {
        "dialogues": len(dialogues),
        "turns": len(turns),
        "scope": dict(Counter(t["scope"] for _, t in turns)),
        "scored_turns": len(turns) - sum(t["scope"] == "out_v1" for _, t in turns),
        "expect_core": dict(Counter(t["expect"] for t in core)),
        "pending": dict(Counter(t["pending"] for _, t in turns if t.get("pending"))),
        "tags_core_turns": {tag: sum(tag in t["tags"] for t in core) for tag in TAGS},
        "tags_boundary_turns": {tag: n for tag in TAGS
                                if (n := sum(tag in t["tags"] for _, t in turns if t["scope"] == "boundary"))},
        "lang_dialogues": dict(Counter(d["lang"] for d in dialogues)),
        "docs": docs,
        "extra_docs": extra,
    }


def render(s: dict) -> str:
    lines = [f"对话 {s['dialogues']} 段，{s['turns']} 轮；计分 {s['scored_turns']} 轮（core {s['scope'].get('core', 0)}、"
             f"boundary {s['scope'].get('boundary', 0)}），out_v1 {s['scope'].get('out_v1', 0)} 轮不计分",
             f"core 轮的预期：{s['expect_core']}；恢复与换题：{s['pending']}",
             "core 轮按类型（一轮可属多类）：" + "、".join(f"{k} {v}" for k, v in s["tags_core_turns"].items()),
             f"boundary 轮按类型：{s['tags_boundary_turns']}",
             f"语言（按对话）：{s['lang_dialogues']}",
             f"证据文档 {len(s['docs'])} 份：{', '.join(s['docs'])}"]
    if s["extra_docs"]:
        lines.append(f"全量索引补充证据文档 {len(s['extra_docs'])} 份（只在 --private 时）")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", action="store_true", help="合并 evals/private/ 的多轮对话和补充证据，对全部文档核对")
    ap.add_argument("--dataset", choices=DATASETS, default="original", help="original 旧版基线；revised 原表复核修订版；safety 安全海报复核版")
    ap.add_argument("--no-db", action="store_true", help="只查结构，不连库")
    args = ap.parse_args()
    dialogues = load_dialogues(args.private, args.dataset)
    errors = check_structure(dialogues)
    if not args.no_db:
        from app.db import connect
        from app.retrieval.versioning import load_meta
        from evals.check import dev_used_docs, doc_sections, leak_groups, overlap_pairs, pool
        from evals.common import load
        with connect() as conn:
            docs = doc_sections(conn)
            overlaps = overlap_pairs(conn)
            meta = load_meta(conn, args.private)
        p = pool(docs, dev_used_docs(load("dev", private=True), docs, overlaps))
        errors += check_evidence_db(dialogues, docs, meta, set(p["public"]) | set(p["private"]),
                                    leak_groups(docs), args.private)
    print(render(stats(dialogues)))
    for e in errors:
        print("  ✗", e)
    print("通过" if not errors else f"{len(errors)} 个问题")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
