"""评测集格式校验：字段齐全、取值合法，并到数据库里核对证据片段。

证据片段的三项检查（审核清单见 docs/eval-design.md 第 6 节）：
1. 片段确实出现在对应的公开文档里；
2. 片段在这份文档里只落在一个章节：太短的片段会同时命中别的章节，检索找到错的那节也被算成"命中"，分数虚高；
3. 别的公开文档里如果有一模一样的原文，必须也列进同一组：否则系统从另一份文档找到正确内容会被判成没命中，分数偏低。

用法：uv run python -m evals.check dev        （需要数据库里已经入库）
"""
import sys
from collections import Counter

from app.db import connect
from evals.common import LANGS, REQUIRED, SPLITS, TYPES, load, normalize

Docs = dict[str, dict]   # doc_id → {"access": str, "sections": {section_id: 规范化后的正文}}


def doc_sections(conn) -> Docs:
    rows = conn.execute("""
        SELECT v.doc_id, v.access, s.section_id, string_agg(c.text, ' ' ORDER BY c.seq)
        FROM document_version v JOIN section s ON s.doc_id = v.doc_id JOIN chunk c ON c.section_id = s.section_id
        GROUP BY v.doc_id, v.access, s.section_id""").fetchall()
    docs: Docs = {}
    for d, a, sec, text in rows:
        docs.setdefault(d, {"access": a, "sections": {}})["sections"][sec] = normalize(text or "")
    return docs


def check_fields(it: dict, split: str) -> list[str]:
    iid, errors = it["id"], []
    if it["split"] != split or it["split"] not in SPLITS:
        errors.append(f"{iid}: split 应为 {split}")
    if it["type"] not in TYPES:
        errors.append(f"{iid}: type 不合法 {it['type']}")
    if it["lang"] not in LANGS:
        errors.append(f"{iid}: lang 不合法 {it['lang']}")
    if it["answerable"] != bool(it["evidence"]) or (it["type"] == "unanswerable") == it["answerable"]:
        errors.append(f"{iid}: answerable、evidence、type 三者不一致")
    if it["answerable"] and not it["answer_points"]:
        errors.append(f"{iid}: 有依据的题要写 answer_points")
    return errors


def check_evidence(it: dict, docs: Docs) -> list[str]:
    iid, errors = it["id"], []
    public = {d: v for d, v in docs.items() if v["access"] == "public"}
    for g, group in enumerate(it["evidence"], 1):
        if not group:
            errors.append(f"{iid}: 第 {g} 组证据为空")
        listed = {ev["doc_id"] for ev in group}
        for ev in group:
            doc, quote = docs.get(ev["doc_id"]), normalize(ev["quote"])
            if doc is None:
                errors.append(f"{iid}: 文档 {ev['doc_id']} 不在库里")
                continue
            if doc["access"] != "public":
                errors.append(f"{iid}: 文档 {ev['doc_id']} 不是公开文档，公开题集不能用")
                continue
            secs = [s for s, t in doc["sections"].items() if quote in t]
            if not secs:
                errors.append(f"{iid}: 在 {ev['doc_id']} 里找不到片段「{ev['quote'][:40]}」")
            elif len(secs) > 1:
                errors.append(f"{iid}: 片段「{ev['quote'][:40]}」在 {ev['doc_id']} 里命中 {len(secs)} 个章节，"
                              f"请加长到只落在一节：{sorted(s.split('#', 1)[-1][:30] for s in secs)}")
            others = sorted(d for d, v in public.items()
                            if d not in listed and any(quote in t for t in v["sections"].values()))
            if others:
                errors.append(f"{iid}: 第 {g} 组漏列了同样写着「{ev['quote'][:30]}」的文档 {others}")
    return errors


def check(items: list[dict], split: str, docs: Docs) -> list[str]:
    errors, seen = [], set()
    for it in items:
        iid = it.get("id", "?")
        missing = [f for f in REQUIRED if f not in it]
        if missing:
            errors.append(f"{iid}: 缺字段 {missing}")
            continue
        if iid in seen:
            errors.append(f"{iid}: id 重复")
        seen.add(iid)
        errors += check_fields(it, split) + check_evidence(it, docs)
    return errors


def main(split: str = "dev") -> int:
    items = load(split)
    with connect() as conn:
        errors = check(items, split, doc_sections(conn))
    print(f"{split}: {len(items)} 题；已核对 {sum(i.get('reviewed') is True for i in items)} 题")
    print("题型：", dict(Counter(i.get("type") for i in items)))
    print("语言：", dict(Counter(i.get("lang") for i in items)))
    for e in errors:
        print("  ✗", e)
    print("通过" if not errors else f"{len(errors)} 个问题")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
