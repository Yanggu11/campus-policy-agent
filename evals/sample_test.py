"""测试集候选题：按 docs/eval-design.md 第 6 节抽章节、请大模型起草，等本人逐题核对。

  uv run python -m evals.sample_test plan            # 只抽样，打印抽样记录（不调大模型）
  uv run python -m evals.sample_test draft           # 抽样 + 起草，写 evals/private/test-draft.jsonl
  uv run python -m evals.sample_test extra           # 人工题没找够时，按 EXTRA 补抽（接着原来的排列往下取）
  uv run python -m evals.sample_test extra --redo test-009=原因   # 起草后查出问题的题换下一节重新起草
  uv run python -m evals.sample_test fix             # 片段加长到只落在一节、补上同样写着这句话的其他文档

- 候选池 = evals.check 的 pool：不在开发集泄漏组（同族、翻译、正文高度重合）里，也不在 TEST_EXCLUDED 里。
- 固定种子；按章节字数加权（加权随机排列），每份文档最多 8 题，公开文档最多 5 题，地图类最多 1 题。
- 抽到的章节太短、或大模型判断不适合出题（目录、页眉、纯表格边框），按顺序取下一个，不挑；都记进抽样记录。
- 起草时只给抽到的章节原文（多跳题另给同一文档的前后两节）、题型、提问语言和"学生口吻"的要求；
  不给系统输出，不给术语表。起草完只核对证据片段是不是原文里的话（不跑系统）。
- conflict、version 和 none 类拒答题按第 6 节要人工找，这里不抽，留给人工补。
- 抽样记录：公开部分写 evals/test-sampling-public.json（进仓库），全部写 evals/private/test-sampling.json；
  候选题全部写 evals/private/test-draft.jsonl（含公开题，冻结时公开题再挪到 evals/test.jsonl）。
"""
import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass

from app import llm
from app.db import connect
from evals.check import dev_used_docs, doc_sections, overlap_pairs, pool, same_edition
from evals.common import EVALS_DIR, load, normalize

SEED = 20261212
MIN_CHARS = 300                 # 比这短的章节不出题
MAX_CHARS = 6000                # 给大模型的章节原文最多这么长
CAP_DOC, CAP_PUBLIC, CAP_MAP = 8, 5, 1
MAP_TITLE = re.compile(r"\b(plan|map|carte)\b", re.I)

# 自动抽样的名额：(题型, 公开 / 非公开, 题数)。conflict 7、version 8、none 9 人工补，合计 100
SLOTS = [("fact", "public", 7), ("semantic", "public", 6), ("cross_lingual", "public", 6), ("multi_hop", "public", 3),
         ("fact", "private", 15), ("semantic", "private", 14), ("cross_lingual", "private", 9),
         ("multi_hop", "private", 7), ("insufficient", "private", 9)]
# 每种题型的提问语言（第 6 节第 2 条的表；insufficient 用 unanswerable 那一行去掉 none 的 9 题）
LANGS = {"fact": ["zh"] * 12 + ["en"] * 6 + ["fr"] * 4, "semantic": ["zh"] * 11 + ["en"] * 5 + ["fr"] * 4,
         "cross_lingual": ["zh"] * 13 + ["en"] * 2, "multi_hop": ["zh"] * 6 + ["en"] * 3 + ["fr"] * 1,
         "insufficient": ["zh"] * 5 + ["en"] * 2 + ["fr"] * 2}
MANUAL = {"conflict": 7, "version": 8, "none": 9}
# 人工题没找够的名额（第 6 节第 2 条：缺的给 multi_hop）。12-12：冲突题只找到 2 道站得住的，5 个名额补多跳，
# 语言用冲突那一行剩下的（中 4 英 2 法 1，人工题用掉中 1 英 1）
EXTRA = [("multi_hop", "private", "zh", "conflict"), ("multi_hop", "private", "zh", "conflict"),
         ("multi_hop", "private", "zh", "conflict"), ("multi_hop", "private", "en", "conflict"),
         ("multi_hop", "private", "fr", "conflict")]


@dataclass
class Section:
    doc_id: str
    section_id: str
    access: str
    lang: str
    title: str
    path: str
    text: str
    order: int                  # 起始页（网页没有页码，为 0）：多跳题按它找前后章节


def load_sections(conn) -> list[Section]:
    rows = conn.execute("""
        SELECT v.doc_id, s.section_id, v.access, f.title, array_to_string(s.path, ' › '), coalesce(s.page_start, 0),
               string_agg(c.text, '\n' ORDER BY c.seq), mode() WITHIN GROUP (ORDER BY c.lang)
        FROM section s JOIN document_version v ON v.doc_id = s.doc_id
        JOIN document_family f ON f.family_id = v.family_id
        JOIN chunk c ON c.section_id = s.section_id
        GROUP BY v.doc_id, s.section_id, v.access, f.title, s.path, s.page_start
        ORDER BY v.doc_id, s.page_start NULLS FIRST, s.section_id""").fetchall()
    out = []
    for d, sid, acc, title, path, order, text, lang in rows:
        body = "\n".join(line.split("] ", 1)[-1] if line.startswith("[") else line for line in text.split("\n"))
        out.append(Section(d, sid, acc, lang, title, path, body, order))
    return out


def weighted_order(sections: list[Section], rng: random.Random) -> list[Section]:
    """按字数加权的随机排列（Efraimidis–Spirakis：key = u^(1/w)，按 key 从大到小）。"""
    keyed = [(math.log(rng.random()) / max(len(s.text), 1), s) for s in sections]
    return [s for _, s in sorted(keyed, key=lambda x: -x[0])]


def plan(sections: list[Section]) -> tuple[list[dict], list[Section]]:
    """返回 (名额列表, 加权排列好的章节)。每个名额 = 题型、公开与否、提问语言；章节按排列顺序发给名额。"""
    rng = random.Random(SEED)
    langs = {t: rng.sample(v, len(v)) for t, v in LANGS.items()}
    order = weighted_order(sections, rng)
    slots = []
    for typ, acc, n in SLOTS:
        for _ in range(n):
            slots.append({"slot": len(slots) + 1, "type": typ, "access": acc, "lang": langs[typ].pop()})
    return slots, order


class Picker:
    """按加权排列的顺序给名额发章节，守住每份文档的题数上限。"""

    def __init__(self, order: list[Section]):
        self.order, self.used, self.per_doc, self.log = order, set(), Counter(), []

    def next(self, slot: dict, maps: set[str]):
        for s in self.order:
            if s.section_id in self.used or s.access != slot["access"]:
                continue
            if slot["type"] == "cross_lingual" and s.lang != "fr":
                continue
            cap = CAP_MAP if s.doc_id in maps else (CAP_PUBLIC if s.access == "public" else CAP_DOC)
            if self.per_doc[s.doc_id] >= cap:
                continue
            self.used.add(s.section_id)
            if len(s.text) < MIN_CHARS:
                self.log.append({"slot": slot["slot"], "section_id": s.section_id, "skip": f"太短（{len(s.text)} 字）"})
                continue
            return s
        return None

    def take(self, s: Section):
        self.per_doc[s.doc_id] += 1


SYSTEM = """你在为一个校园规章问答系统（法国 Centrale Lille，服务国际学生）出评测题。只根据给你的原文出题，不用自己的知识。
要求：
- 用学生的口吻提问，像真的会在群里问的问题，不要照抄原文措辞（尤其不要照抄标题）；问题用指定的语言写。
- evidence 是原文里能证明答案的片段，必须从原文里**逐字**复制（10–40 个词或 15–60 个汉字的一句话），不改写、不翻译、不加省略号。
- answer_points：标准答案的要点，用提问的语言，每条一句，写清原文里的限定条件（适用对象、学年、项目）。
- 答案取决于一个精确的字符串（日期、金额、条款号、课程代码、电话）时，tags 写 ["exact"]，否则 []。
- 不出答案是具体某个人（姓名、个人邮箱、个人电话）的题；问题、要点里都不写人名。要问联系方式时，只问部门或公共邮箱。
- 原文不适合出题（目录、页眉页脚、只有表格边框或名单、没有完整信息）时，suitable 设为 false，说明原因。
只输出 JSON。"""

TASK = {
    "fact": "出一道事实题：问一个具体信息（时间、地点、金额、条件、做法），答案在原文里有明确的一句话。",
    "semantic": "出一道语义题：用和原文不同的说法问（比如学生口语、换一种描述），答案在原文里，但关键词不直接重合。",
    "cross_lingual": "出一道跨语言题：原文是法语，问题用指定语言（中文或英文）问，不要在问题里夹法语原词。",
    "multi_hop": "出一道多跳题：需要把【原文 A】和【原文 B】（或【原文 C】）两处信息合起来才能答。evidence 要有两组，分别来自两段不同的原文。",
    "insufficient": ("出一道\"资料只能答一部分\"的题：问题里问两件事，其中一件原文有答案，另一件原文完全没写"
                     "（比如有手续但没写费用、有日期但没写地点），而且这是学生自然会追问的。"
                     "evidence 和 answer_points 只写能答的部分；missing_point 列出原文没写的那一点。"),
}
FORMAT = ('{"suitable": true, "reason": "", "question": "...", "evidence": [["原文片段"]], '
          '"answer_points": ["..."], "tags": [], "missing_point": []}')
LANG_NAME = {"zh": "中文", "en": "英文", "fr": "法文"}


def draft_one(slot: dict, s: Section, neighbors: list[Section]) -> dict:
    parts = [f"【原文 A】（{s.doc_id} · {s.title} · {s.path}）\n{s.text[:MAX_CHARS]}"]
    for tag, n in zip("BC", neighbors):
        parts.append(f"【原文 {tag}】（{n.doc_id} · {n.title} · {n.path}）\n{n.text[:MAX_CHARS // 2]}")
    prompt = ("\n\n".join(parts) + f"\n\n【任务】{TASK[slot['type']]}\n提问语言：{LANG_NAME[slot['lang']]}。"
              f"\n输出格式：{FORMAT}")
    private = slot.get("access") != "public" or any(x.access != "public" for x in (s, *neighbors))
    return llm.chat_json(prompt, system=SYSTEM, max_tokens=3000, timeout=90, temperature=0.3, private=private)


def quotes_ok(data: dict, texts: list[str]) -> list[str]:
    """证据片段必须是原文里的话（规范化后比较）；返回找不到的片段。"""
    norm = [normalize(t) for t in texts]
    bad = []
    for group in data.get("evidence") or []:
        for q in group:
            if not isinstance(q, str) or not any(normalize(q) in t for t in norm):
                bad.append(q)
    return bad


def run(write_drafts: bool, extra: bool = False, redo: dict[str, str] | None = None) -> None:
    with connect() as conn:
        docs = doc_sections(conn)
        overlaps = overlap_pairs(conn)
        sections = load_sections(conn)
        titles = dict(conn.execute("""SELECT v.doc_id, f.title FROM document_version v
                                      JOIN document_family f USING (family_id)""").fetchall())
    allowed = pool(docs, dev_used_docs(load("dev", private=True), docs, overlaps))
    maps = {d for d, t in titles.items() if MAP_TITLE.search(t or "")}
    pool_ids = set(allowed["public"]) | set(allowed["private"])
    sections = [s for s in sections if s.doc_id in pool_ids]
    slots, order = plan(sections)
    picker = Picker(order)
    prev_items: list[dict] = []
    if extra:                              # 重放第一轮：用过的、跳过的章节不再发，题数上限接着算
        prev = json.loads((EVALS_DIR / "private" / "test-sampling.json").read_text(encoding="utf-8"))
        for r in prev["slots"]:
            if r.get("section_id"):
                picker.used.add(r["section_id"])
                picker.per_doc[r["doc_id"]] += 1
        picker.used |= {x["section_id"] for x in prev["skipped"] if x.get("section_id")}
        picker.log = prev["skipped"]
        prev_items = [json.loads(x) for x in (EVALS_DIR / "private" / "test-draft.jsonl").open(encoding="utf-8")]
        record_prev = prev["slots"]
        if redo:                           # 起草后查出问题的题：这一节记为跳过，同一名额按顺序取下一节重新起草
            slots = []
            for iid, why in redo.items():
                r = next(r for r in record_prev if r.get("id") == iid)
                picker.per_doc[r["doc_id"]] -= 1
                picker.log.append({"slot": r["slot"], "section_id": r["section_id"], "skip": why})
                slots.append({k: r[k] for k in ("slot", "type", "access", "lang")} | {"redo_of": r["section_id"]})
            prev_items = [i for i in prev_items if i["id"] not in redo]
            record_prev = [r for r in record_prev if r.get("id") not in redo]
        else:
            n0 = max(r["slot"] for r in record_prev)
            slots = [{"slot": n0 + i + 1, "type": t, "access": a, "lang": lang, "replaces": why}
                     for i, (t, a, lang, why) in enumerate(EXTRA)]
    else:
        record_prev = []
    by_doc: dict[str, list[Section]] = {}
    for s in sections:                # load_sections 已按文档、页码排好
        by_doc.setdefault(s.doc_id, []).append(s)

    print(f"候选池：公开 {len(allowed['public'])} 份、非公开 {len(allowed['private'])} 份；"
          f"章节 {len(sections)} 个（≥{MIN_CHARS} 字的 {sum(len(s.text) >= MIN_CHARS for s in sections)} 个）")
    items, record = list(prev_items), list(record_prev)
    for slot in slots:
        while True:
            s = picker.next(slot, maps)
            if s is None:
                record.append(slot | {"section_id": None, "result": "候选章节用完"})
                print(f"  名额 {slot['slot']} {slot['type']}/{slot['access']}：候选章节用完")
                break
            sibs = by_doc[s.doc_id]
            i = next(k for k, x in enumerate(sibs) if x.section_id == s.section_id)
            neighbors = [x for x in (sibs[i + 1] if i + 1 < len(sibs) else None, sibs[i - 1] if i > 0 else None)
                         if x is not None and len(x.text) >= 100] if slot["type"] == "multi_hop" else []
            if slot["type"] == "multi_hop" and not neighbors:
                picker.log.append({"slot": slot["slot"], "section_id": s.section_id, "skip": "同一文档没有相邻章节"})
                continue
            entry = slot | {"doc_id": s.doc_id, "section_id": s.section_id, "chars": len(s.text),
                            "neighbors": [n.section_id for n in neighbors]}
            if not write_drafts:
                picker.take(s)
                record.append(entry)
                break
            try:
                data = draft_one(slot, s, neighbors)
                bad = quotes_ok(data, [s.text, *(n.text for n in neighbors)]) if data.get("suitable") else []
                if bad:                       # 片段不是原文：再起草一次
                    data = draft_one(slot, s, neighbors)
                    bad = quotes_ok(data, [s.text, *(n.text for n in neighbors)]) if data.get("suitable") else []
            except llm.LLMError as e:
                picker.log.append({"slot": slot["slot"], "section_id": s.section_id, "skip": f"起草失败：{e}"})
                continue
            if not data.get("suitable"):
                picker.log.append({"slot": slot["slot"], "section_id": s.section_id,
                                   "skip": f"大模型判断不适合：{str(data.get('reason'))[:60]}"})
                continue
            picker.take(s)
            item = make_item(slot, s, neighbors, data, bad)
            items.append(item)
            record.append(entry | {"id": item["id"], "quote_problems": len(bad)})
            print(f"  名额 {slot['slot']:>3} {slot['type']:<13} {slot['access']:<7} {slot['lang']} {s.section_id}"
                  f"{'  ⚠ 片段' if bad else ''}")
            break

    items.sort(key=lambda i: i["id"])
    record.sort(key=lambda r: r["slot"])
    out = {"seed": SEED, "min_chars": MIN_CHARS, "caps": {"doc": CAP_DOC, "public_doc": CAP_PUBLIC, "map": CAP_MAP},
           "pool": allowed, "maps": sorted(maps & pool_ids), "manual": MANUAL, "extra": [list(e) for e in EXTRA] if extra else [], "slots": record, "skipped": picker.log}
    priv_dir = EVALS_DIR / "private"
    (priv_dir / "test-sampling.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pub = {**{k: v for k, v in out.items() if k not in ("pool", "slots", "skipped", "maps")},
           "maps": [d for d in out["maps"] if d in allowed["public"]],
           "pool": {"public": allowed["public"], "private": len(allowed["private"])},
           "slots": [r for r in record if r["access"] == "public"],
           "skipped": [x for x in picker.log if x["section_id"] and docs.get(x["section_id"].split("#")[0], {})
                       .get("access") == "public"]}
    (EVALS_DIR / "test-sampling-public.json").write_text(json.dumps(pub, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    print(f"抽样记录：{len(record)} 个名额、跳过 {len(picker.log)} 个章节；每份文档题数 {dict(picker.per_doc.most_common(5))}…")
    if write_drafts:
        path = priv_dir / "test-draft.jsonl"
        path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
        print(f"起草 {len(items)} 题 → {path}")


def make_item(slot: dict, s: Section, neighbors: list[Section], data: dict, bad: list[str]) -> dict:
    evidence = []
    for group in data.get("evidence") or []:
        g = []
        for q in group:
            src = next((n.doc_id for n in [s, *neighbors] if normalize(q) in normalize(n.text)), s.doc_id)
            g.append({"doc_id": src, "quote": q})
        evidence.append(g)
    typ = "unanswerable" if slot["type"] == "insufficient" else slot["type"]
    item = {"id": f"test-{slot['slot']:03d}", "split": "test", "type": typ, "lang": slot["lang"],
            "question": data.get("question", ""), "answerable": slot["type"] != "insufficient",
            "evidence": evidence, "answer_points": data.get("answer_points") or [],
            "tags": [t for t in data.get("tags") or [] if t == "exact"], "source_doc": s.doc_id,
            "private": slot["access"] == "private", "author": "claude-draft", "reviewed": False,
            "notes": ("证据片段在原文里找不到，要人工改：" + "；".join(map(str, bad))) if bad else ""}
    if slot["type"] == "insufficient":
        item["refuse_kind"] = "insufficient"
        item["missing_point"] = data.get("missing_point") or []
    return item


def _extend(quote: str, raw: str, doc_norm: dict[str, str]) -> str | None:
    """在 raw（抽到的那一节原文）里找到 quote，往后（不够再往前）逐词加长，直到它在这份文档里只落在一节。"""
    words = quote.split()
    pat = re.compile(r"\s+".join(re.escape(w) for w in words), re.I)
    m = pat.search(raw)
    if not m:
        return None
    toks = list(re.finditer(r"\S+", raw))
    start = next(i for i, t in enumerate(toks) if t.end() > m.start())
    end = next(i for i, t in enumerate(toks) if t.end() >= m.end())
    for back in range(0, 15):
        for fwd in range(0, 30):
            i, j = max(start - back, 0), min(end + fwd, len(toks) - 1)
            cand = raw[toks[i].start():toks[j].end()]
            if sum(normalize(cand) in t for t in doc_norm.values()) == 1:
                return cand
    return None


def fix(paths: list) -> None:
    """自动修两类机械问题（不改题意）：
    - 片段在同一文档命中多个章节：在抽到的那一节里加长到唯一（人工题取第一个命中的章节）；
    - 同一版次的副本（同族、同学年、同文件日期）里也写着同一个片段：补进同一组。公开题补进来的非公开来源标 _extra，
      冻结时挪进 test-extra-evidence.json。别的学院、项目、学年里的同一句不自动补（evals/check.py 第 3 条）。"""
    with connect() as conn:
        docs = doc_sections(conn)
        sections = {s.section_id: s for s in load_sections(conn)}
    rec = {r["id"]: r for r in json.loads((EVALS_DIR / "private" / "test-sampling.json").read_text(encoding="utf-8"))["slots"]
           if r.get("id")}
    for path in paths:
        items = [json.loads(x) for x in path.open(encoding="utf-8")]
        n_ext = n_add = 0
        for it in items:
            r = rec.get(it["id"], {})
            own = [r.get("section_id"), *r.get("neighbors", [])]
            for group in it["evidence"]:
                for ev in list(group):
                    if ev.get("_extra"):
                        continue
                    d = ev["doc_id"]
                    if d not in docs:
                        continue
                    q = normalize(ev["quote"])
                    hits = sorted(sid for sid, t in docs[d]["sections"].items() if q in t)
                    if len(hits) > 1:
                        pick = next((x for x in own if x in hits), hits[0])
                        new = _extend(ev["quote"], sections[pick].text, docs[d]["sections"]) if pick in sections else None
                        if new:
                            ev["quote"] = new
                            n_ext += 1
                    listed = {e["doc_id"] for e in group}
                    q = normalize(ev["quote"])
                    for other, v in sorted(docs.items()):
                        if other not in listed and same_edition(v, docs[d]) and any(q in t for t in v["sections"].values()):
                            extra = not it["private"] and v["access"] != "public"
                            group.append({"doc_id": other, "quote": ev["quote"]} | ({"_extra": True} if extra else {}))
                            listed.add(other)
                            n_add += 1
        path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
        print(f"{path.name}：加长片段 {n_ext} 处，补来源 {n_add} 处")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "draft", "extra", "fix"])
    ap.add_argument("--redo", nargs="*", help="和 extra 一起用：题号=原因，这几题换下一节重新起草")
    args = ap.parse_args()
    if args.cmd == "fix":
        fix([EVALS_DIR / "private" / "test-draft.jsonl", EVALS_DIR / "private" / "test-draft-manual.jsonl"])
        return 0
    redo = {}
    for x in args.redo or []:
        iid, _, why = x.partition("=")
        redo[iid] = why or "起草后查出问题，换下一节"
    run(args.cmd in ("draft", "extra"), extra=args.cmd == "extra", redo=redo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
