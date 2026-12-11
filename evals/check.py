"""评测集格式校验：字段齐全、取值合法，并到数据库里核对证据片段。

证据片段的三项检查（审核清单见 docs/eval-design.md 第 6 节）：
1. 片段确实出现在对应的文档里；
2. 片段在这份文档里只落在一个章节：太短的片段会同时命中别的章节，检索找到错的那节也被算成"命中"，分数虚高；
3. 别的文档里如果有一模一样的原文，必须也列进同一组：否则系统从另一份文档找到正确内容会被判成没命中，分数偏低。
   只看公开题时和公开文档比；--private 时和全部文档比，公开题漏列的非公开来源写进 evals/private/<split>-extra-evidence.json。

测试集另查出题文档 source_doc：不能是开发集证据里出现过的文档（连同翻译版），也不能是 TEST_EXCLUDED 里的文档。

用法：
  uv run python -m evals.check dev              # 公开题，和公开文档比（需要数据库里已经入库）
  uv run python -m evals.check dev --private    # 公开题 + 非公开题，和全部文档比
"""
import argparse
import sys
from collections import Counter
from datetime import date

from app.db import connect
from evals.common import LANGS, REFUSE_KINDS, REQUIRED, SPLITS, TAGS, TEST_EXCLUDED, TYPES, load, normalize

Docs = dict[str, dict]   # doc_id → {"access": str, "translation_of": str | None, "sections": {section_id: 规范化后的正文}}


def doc_sections(conn) -> Docs:
    rows = conn.execute("""
        SELECT v.doc_id, v.access, v.translation_of, s.section_id, string_agg(c.text, ' ' ORDER BY c.seq)
        FROM document_version v JOIN section s ON s.doc_id = v.doc_id JOIN chunk c ON c.section_id = s.section_id
        GROUP BY v.doc_id, v.access, v.translation_of, s.section_id""").fetchall()
    docs: Docs = {}
    for d, a, tr, sec, text in rows:
        docs.setdefault(d, {"access": a, "translation_of": tr, "sections": {}})["sections"][sec] = normalize(text or "")
    return docs


def _is_date(v) -> bool:
    try:
        date.fromisoformat(v)
        return True
    except (TypeError, ValueError):
        return False


def check_fields(it: dict, split: str) -> list[str]:
    iid, errors = it["id"], []
    if it["split"] != split or it["split"] not in SPLITS:
        errors.append(f"{iid}: split 应为 {split}")
    if it["type"] not in TYPES:
        errors.append(f"{iid}: type 不合法 {it['type']}")
    if it["lang"] not in LANGS:
        errors.append(f"{iid}: lang 不合法 {it['lang']}")
    if (it["type"] == "unanswerable") == it["answerable"]:
        errors.append(f"{iid}: answerable 和 type 不一致（只有 unanswerable 题是 answerable=false）")
    rk = it.get("refuse_kind")
    if it["answerable"]:
        if not it["evidence"]:
            errors.append(f"{iid}: answerable、evidence、type 三者不一致：有依据的题要写 evidence")
        if not it["answer_points"]:
            errors.append(f"{iid}: 有依据的题要写 answer_points")
        if rk is not None or "missing_point" in it:
            errors.append(f"{iid}: 有依据的题不能写 refuse_kind / missing_point")
    else:
        if rk is None and split == "test":
            errors.append(f"{iid}: 测试集的拒答题要写 refuse_kind（none / insufficient）")
        if rk is not None and rk not in REFUSE_KINDS:
            errors.append(f"{iid}: refuse_kind 不合法 {rk}")
        if rk == "insufficient":
            mp = it.get("missing_point")
            if not it["evidence"] or not it["answer_points"]:
                errors.append(f"{iid}: insufficient 题要用 evidence 和 answer_points 写能答的那部分")
            if not (isinstance(mp, list) and mp and all(isinstance(x, str) and x.strip() for x in mp)):
                errors.append(f"{iid}: insufficient 题要用 missing_point（字符串列表）逐条写缺的是哪一点")
        else:
            if it["evidence"] or "missing_point" in it:
                errors.append(f"{iid}: answerable、evidence、type 三者不一致：完全没有依据的拒答题不能写 evidence / missing_point")
    tags = it.get("tags", [])
    if not isinstance(tags, list) or not set(tags) <= TAGS:
        errors.append(f"{iid}: tags 只能是 {sorted(TAGS)} 里的值组成的列表")
    if "as_of" in it and not _is_date(it["as_of"]):
        errors.append(f"{iid}: as_of 要写成 YYYY-MM-DD")
    if it["type"] == "version" and "as_of" not in it:
        errors.append(f"{iid}: version 题要写 as_of（评测时当作今天）")
    if split == "test" and not it.get("source_doc"):
        errors.append(f"{iid}: 测试题要写出题文档 source_doc")
    return errors


def dev_used_docs(dev_items: list[dict], docs: Docs) -> set[str]:
    """开发集证据和出题文档里出现过的文档，连同翻译版。为全量索引补的来源（_extra）不算：那是同样的内容别处也写了，不是出题用的文档。"""
    used = {ev["doc_id"] for it in dev_items for g in it["evidence"] for ev in g if not ev.get("_extra")}
    used |= {it["source_doc"] for it in dev_items if it.get("source_doc")}
    for d, v in docs.items():
        tr = v.get("translation_of")
        if tr and (d in used or tr in used):
            used |= {d, tr}
    return used


def check_source(it: dict, docs: Docs, dev_docs: set[str]) -> list[str]:
    src, iid = it.get("source_doc"), it["id"]
    if not src:
        return []
    if src not in docs:
        return [f"{iid}: 出题文档 {src} 不在库里"]
    if src in TEST_EXCLUDED:
        return [f"{iid}: 出题文档 {src} 不能出测试题：{TEST_EXCLUDED[src]}"]
    if src in dev_docs:
        return [f"{iid}: 出题文档 {src} 开发集用过（或是开发集文档的翻译版），会泄漏"]
    return []


def check_evidence(it: dict, docs: Docs, private: bool = False) -> list[str]:
    iid, errors = it["id"], []
    pool = docs if private else {d: v for d, v in docs.items() if v["access"] == "public"}
    for g, group in enumerate(it["evidence"], 1):
        if not group:
            errors.append(f"{iid}: 第 {g} 组证据为空")
        listed = {ev["doc_id"] for ev in group}
        for ev in group:
            doc, quote = docs.get(ev["doc_id"]), normalize(ev["quote"])
            if doc is None:
                errors.append(f"{iid}: 文档 {ev['doc_id']} 不在库里")
                continue
            if doc["access"] != "public" and not (it.get("private") or ev.get("_extra")):
                errors.append(f"{iid}: 文档 {ev['doc_id']} 不是公开文档，公开题文件里不能用"
                              f"（全量索引上补的来源写进 evals/private/{it['split']}-extra-evidence.json）")
                continue
            secs = [s for s, t in doc["sections"].items() if quote in t]
            if not secs:
                errors.append(f"{iid}: 在 {ev['doc_id']} 里找不到片段「{ev['quote'][:40]}」")
            elif len(secs) > 1:
                errors.append(f"{iid}: 片段「{ev['quote'][:40]}」在 {ev['doc_id']} 里命中 {len(secs)} 个章节，"
                              f"请加长到只落在一节：{sorted(s.split('#', 1)[-1][:30] for s in secs)}")
            others = sorted(d for d, v in pool.items()
                            if d not in listed and any(quote in t for t in v["sections"].values()))
            if others:
                where = "（非公开来源写进 extra-evidence）" if not it.get("private") and any(
                    docs[d]["access"] != "public" for d in others) else ""
                errors.append(f"{iid}: 第 {g} 组漏列了同样写着「{ev['quote'][:30]}」的文档 {others}{where}")
    return errors


def check(items: list[dict], split: str, docs: Docs, private: bool = False,
          dev_docs: set[str] | None = None) -> list[str]:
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
        errors += check_fields(it, split) + check_evidence(it, docs, private)
        if split == "test":
            errors += check_source(it, docs, dev_docs or set())
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="dev")
    ap.add_argument("--private", action="store_true", help="合并 evals/private/ 里的题和证据，和全部文档比")
    args = ap.parse_args()
    items = load(args.split, args.private)
    with connect() as conn:
        docs = doc_sections(conn)
    dev_docs = dev_used_docs(load("dev", private=True), docs) if args.split == "test" else None
    errors = check(items, args.split, docs, args.private, dev_docs)
    print(f"{args.split}: {len(items)} 题（非公开 {sum(i['private'] for i in items)}）；"
          f"已核对 {sum(i.get('reviewed') is True for i in items)} 题")
    print("题型：", dict(Counter(i.get("type") for i in items)))
    print("语言：", dict(Counter(i.get("lang") for i in items)))
    print("拒答：", dict(Counter(i.get("refuse_kind", "none") for i in items if not i.get("answerable"))))
    print("exact：", sum("exact" in i.get("tags", []) for i in items))
    for e in errors:
        print("  ✗", e)
    print("通过" if not errors else f"{len(errors)} 个问题")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
