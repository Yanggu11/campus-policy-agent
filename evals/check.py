"""评测集格式校验：字段齐全、取值合法，并到数据库里核对证据片段。

证据片段的三项检查（审核清单见 docs/eval-design.md 第 6 节）：
1. 片段确实出现在对应的文档里；
2. 片段在这份文档里只落在一个章节：太短的片段会同时命中别的章节，检索找到错的那节也被算成"命中"，分数虚高；
3. 同一版次的另一份副本（同族、同一学年、同一文件日期，例如同一份文件挂在两个地方）里有一模一样的原文，必须也列进
   同一组：否则系统从副本找到正确内容会被判成没命中，分数偏低。
   只看公开题时和公开文档比；--private 时和全部文档比，公开题漏列的非公开来源写进 evals/private/<split>-extra-evidence.json。
   原文相同不等于等价证据（12-13 Codex 审查第 5 条）：别的学院、别的项目（交换 / 双学位）、别的适用对象、别的学年或版次
   里也写着同一句时，不强制列入，由审核的人按题目问的对象决定。test-v01 问双学位课程，交换项目手册里有同一行课程表，
   列进去的话只召回交换手册也能拿满分。
4. 非版本题的证据只列 as_of 时适用的版本：列了一份旧版（同族里有更适用的版本）就报错。版本题不查这一条。

测试集另查出题文档 source_doc：不能是开发集用过的文档，以及：
  - 和它同族（新旧版本、各语言版本）或互为翻译的文档（整组排除）；
  - 和这些文档正文高度重合的独立文档（相同 chunk 占较短一份的 OVERLAP 以上，例如全部交换课程和它的英语授课子集），
    连同它的同族、翻译。重合只算直接的一跳：A 和开发集文档重合、B 又和 A 重合，B 不因此排除
    （12-12 试过传递：两份文档共用的一页学校介绍就把另一所学院的整串课程手册都排除了）；
  - TEST_EXCLUDED 里的文档。
测试题的证据片段也不能出现在开发集用过的文档里：共用的介绍段落这类零散重合由这一条拦住。

  uv run python -m evals.check pool             # 统计测试集候选池（全部文档）

用法：
  uv run python -m evals.check dev              # 公开题，和公开文档比（需要数据库里已经入库）
  uv run python -m evals.check dev --private    # 公开题 + 非公开题，和全部文档比
"""
import argparse
import sys
from collections import Counter
from datetime import date

from app.db import connect
from app.retrieval.versioning import load_meta
from evals.common import LANGS, REFUSE_KINDS, REQUIRED, SPLITS, TAGS, TEST_EXCLUDED, TYPES, load, normalize

Docs = dict[str, dict]   # doc_id → {"access", "translation_of", "family_id", "academic_year", "issued_on",
                         #           "sections": {section_id: 规范化后的正文}}
OVERLAP = 0.3            # 正文重合到这个比例，和开发集文档重合的独立文档也排除


def doc_sections(conn) -> Docs:
    rows = conn.execute("""
        SELECT v.doc_id, v.access, v.translation_of, v.family_id, v.academic_year, v.issued_on, s.section_id,
               string_agg(c.text, ' ' ORDER BY c.seq)
        FROM document_version v JOIN section s ON s.doc_id = v.doc_id JOIN chunk c ON c.section_id = s.section_id
        GROUP BY v.doc_id, v.access, v.translation_of, v.family_id, v.academic_year, v.issued_on, s.section_id""").fetchall()
    docs: Docs = {}
    for d, a, tr, fam, year, issued, sec, text in rows:
        docs.setdefault(d, {"access": a, "translation_of": tr, "family_id": fam, "academic_year": year,
                            "issued_on": issued, "sections": {}})["sections"][sec] = normalize(text or "")
    return docs


def overlap_pairs(conn, threshold: float = OVERLAP) -> dict[tuple[str, str], float]:
    """正文重合的文档对：相同 chunk 正文（去掉开头的 [章节路径]）占较短一份的比例。"""
    bodies: dict[str, set[str]] = {}
    for d, text in conn.execute("SELECT s.doc_id, c.text FROM chunk c JOIN section s USING (section_id)"):
        body = text.split("] ", 1)[-1] if text.startswith("[") else text
        bodies.setdefault(d, set()).add(normalize(body))
    by_body: dict[str, set[str]] = {}
    for d, bs in bodies.items():
        for b in bs:
            by_body.setdefault(b, set()).add(d)
    shared: dict[tuple[str, str], int] = {}
    for ds in by_body.values():
        ds = sorted(ds)
        for i, a in enumerate(ds):
            for b in ds[i + 1:]:
                shared[(a, b)] = shared.get((a, b), 0) + 1
    out = {}
    for (a, b), n in shared.items():
        r = n / min(len(bodies[a]), len(bodies[b]))
        if r >= threshold:
            out[(a, b)] = round(r, 2)
    return out


def leak_groups(docs: Docs) -> dict[str, set[str]]:
    """doc_id → 它所在的组（同族、翻译两种边的连通分量）。"""
    parent = {d: d for d in docs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    fams: dict[str, str] = {}
    for d, v in docs.items():
        if v.get("translation_of"):
            union(d, v["translation_of"])
        f = v.get("family_id") or d
        if f in fams:
            union(d, fams[f])
        fams.setdefault(f, d)
    groups: dict[str, set[str]] = {}
    for d in docs:
        groups.setdefault(find(d), set()).add(d)
    return {d: groups[find(d)] for d in docs}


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
    if split == "test" and not it.get("source_doc") and it.get("refuse_kind") != "none":   # none 题不从文档出
        errors.append(f"{iid}: 测试题要写出题文档 source_doc")
    return errors


def dev_direct_docs(dev_items: list[dict]) -> set[str]:
    """开发集证据和出题文档里直接出现的文档。为全量索引补的来源（_extra）不算：那是同样的内容别处也写了，不是出题用的文档。"""
    used = {ev["doc_id"] for it in dev_items for g in it["evidence"] for ev in g if not ev.get("_extra")}
    return used | {it["source_doc"] for it in dev_items if it.get("source_doc")}


def dev_used_docs(dev_items: list[dict], docs: Docs, overlaps: dict | None = None) -> set[str]:
    """开发集用过的文档，连同同族、翻译版；再加上和它们正文高度重合的文档（只算一跳）及其同族、翻译版。"""
    groups = leak_groups(docs)
    used: set[str] = set()
    for d in dev_direct_docs(dev_items):
        used |= groups.get(d, {d})
    near = {b if a in used else a for a, b in (overlaps or {}) if (a in used) != (b in used)}
    for d in near:
        used |= groups.get(d, {d})
    return used


def check_evidence_leak(it: dict, dev_docs: set[str]) -> list[str]:
    """测试题每组 evidence 里的每个 doc_id（含附加证据）都不能落在 TEST_EXCLUDED 或开发集泄漏组。"""
    iid, errors = it["id"], []
    for g, group in enumerate(it.get("evidence", []), 1):
        for ev in group:
            doc_id = ev.get("doc_id")
            if not doc_id:
                continue
            if doc_id in TEST_EXCLUDED:
                errors.append(f"{iid}: 第 {g} 组证据文档 {doc_id} 不能用于测试题：{TEST_EXCLUDED[doc_id]}")
            if doc_id in dev_docs:
                errors.append(f"{iid}: 第 {g} 组证据文档 {doc_id} 和开发集用过的文档在同一泄漏组（同族、翻译或正文高度重合），会泄漏")
    return errors


def check_quote_leak(it: dict, docs: Docs, dev_docs: set[str]) -> list[str]:
    """测试题的证据片段不能出现在开发集用过的文档里（同样的原文开发集已经见过）。"""
    errors = []
    for group in it.get("evidence", []):
        for ev in group:
            q = normalize(ev["quote"])
            hit = sorted(d for d in dev_docs if d in docs and any(q in t for t in docs[d]["sections"].values()))
            if hit:
                errors.append(f"{it['id']}: 证据片段「{ev['quote'][:30]}」开发集用过的文档里也有 {hit[:3]}")
    return errors


def pool(docs: Docs, dev_docs: set[str]) -> dict[str, list[str]]:
    """测试集候选池：不在开发集泄漏组里、也不在 TEST_EXCLUDED 里的文档，按公开 / 非公开分。"""
    out: dict[str, list[str]] = {"public": [], "private": []}
    for d, v in sorted(docs.items()):
        if d not in dev_docs and d not in TEST_EXCLUDED:
            out[v["access"]].append(d)
    return out


def check_source(it: dict, docs: Docs, dev_docs: set[str]) -> list[str]:
    src, iid = it.get("source_doc"), it["id"]
    if not src:
        return []
    if src not in docs:
        return [f"{iid}: 出题文档 {src} 不在库里"]
    if src in TEST_EXCLUDED:
        return [f"{iid}: 出题文档 {src} 不能出测试题：{TEST_EXCLUDED[src]}"]
    if src in dev_docs:
        return [f"{iid}: 出题文档 {src} 和开发集用过的文档在同一泄漏组（同族、翻译或正文高度重合），会泄漏"]
    return []


def same_edition(a: dict, b: dict) -> bool:
    """同族、同一学年、同一文件日期：同一版次的副本。只有这种情况原文相同就自动算等价证据。"""
    return a.get("family_id") is not None and a.get("family_id") == b.get("family_id") \
        and a.get("academic_year") == b.get("academic_year") and a.get("issued_on") == b.get("issued_on")


def check_applicable(it: dict, meta: dict) -> list[str]:
    """非版本题：证据里列了旧版（as_of 时同族有更适用的版本）就报错。"""
    from app.retrieval.versioning import status_of, target_year
    from app.version_status import DEFERRED
    from evals.common import item_as_of
    if it.get("type") == "version":
        return []
    errors = []
    for g, group in enumerate(it["evidence"], 1):
        for ev in group:
            m = meta.get(ev["doc_id"])
            if m is None:
                continue
            st = status_of(m, meta, item_as_of(it), target_year(it["question"]))
            if st.code in DEFERRED and st.prefer:
                errors.append(f"{it['id']}: 第 {g} 组的 {ev['doc_id']} 在 as_of 时是 {st.code}（更适用的版本 {st.prefer}）："
                              "非版本题的证据只列适用的版本")
    return errors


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
                            if d not in listed and same_edition(v, doc) and any(quote in t for t in v["sections"].values()))
            if others:
                where = "（非公开来源写进 extra-evidence）" if not it.get("private") and any(
                    docs[d]["access"] != "public" for d in others) else ""
                errors.append(f"{iid}: 第 {g} 组漏列了同一版次的副本 {others}（同样写着「{ev['quote'][:30]}」）{where}")
    return errors


def check(items: list[dict], split: str, docs: Docs, private: bool = False,
          dev_docs: set[str] | None = None, meta: dict | None = None) -> list[str]:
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
        if meta is not None:
            errors += check_applicable(it, meta)
        if split == "test":
            dd = dev_docs or set()
            errors += check_source(it, docs, dd) + check_evidence_leak(it, dd) + check_quote_leak(it, docs, dd)
    return errors


def print_pool() -> int:
    with connect() as conn:
        docs = doc_sections(conn)
        overlaps = overlap_pairs(conn)
    direct = dev_direct_docs(load("dev", private=True))
    dev_docs = dev_used_docs(load("dev", private=True), docs, overlaps)
    p = pool(docs, dev_docs)
    print(f"库里 {len(docs)} 份文档；开发集直接用过 {len(direct & set(docs))} 份，连同泄漏组共 {len(dev_docs)} 份")
    print(f"正文重合 ≥ {OVERLAP} 的文档对 {len(overlaps)} 对：")
    for (a, b), r in sorted(overlaps.items(), key=lambda x: -x[1]):
        print(f"  {a} – {b} {r}")
    extra = sorted(dev_docs - direct)
    print(f"因同族 / 翻译 / 重合被一起排除的 {len(extra)} 份：{extra}")
    print(f"测试集候选池：公开 {len(p['public'])} 份 {p['public']}")
    print(f"            非公开 {len(p['private'])} 份 {p['private']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="dev", help="dev / test / pool（统计测试集候选池）")
    ap.add_argument("--private", action="store_true", help="合并 evals/private/ 里的题和证据，和全部文档比")
    args = ap.parse_args()
    if args.split == "pool":
        return print_pool()
    items = load(args.split, args.private)
    with connect() as conn:
        docs = doc_sections(conn)
        overlaps = overlap_pairs(conn) if args.split == "test" else {}
        meta = load_meta(conn, args.private)
    dev_docs = dev_used_docs(load("dev", private=True), docs, overlaps) if args.split == "test" else None
    errors = check(items, args.split, docs, args.private, dev_docs, meta)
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
