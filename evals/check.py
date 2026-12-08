"""评测集格式校验：字段齐全、取值合法，并到数据库里确认每条证据片段确实出现在对应的公开文档里。

用法：uv run python -m evals.check dev        （需要数据库里已经入库）
"""
import sys
from collections import Counter

from app.db import connect
from evals.common import LANGS, REQUIRED, SPLITS, TYPES, load, normalize


def doc_texts(conn) -> dict[str, tuple[str, str]]:
    """doc_id → (access, 全部 chunk 规范化后拼起来的文本)。"""
    rows = conn.execute("""
        SELECT v.doc_id, v.access, string_agg(c.text, ' ' ORDER BY s.section_id, c.seq)
        FROM document_version v JOIN section s ON s.doc_id = v.doc_id JOIN chunk c ON c.section_id = s.section_id
        GROUP BY v.doc_id, v.access""").fetchall()
    return {d: (a, normalize(t or "")) for d, a, t in rows}


def check(items: list[dict], split: str, docs: dict[str, tuple[str, str]]) -> list[str]:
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
        if it["split"] != split or it["split"] not in SPLITS:
            errors.append(f"{iid}: split 应为 {split}")
        if it["type"] not in TYPES:
            errors.append(f"{iid}: type 不合法 {it['type']}")
        if it["lang"] not in LANGS:
            errors.append(f"{iid}: lang 不合法 {it['lang']}")
        if it["answerable"] != bool(it["evidence"]) or (it["type"] == "unanswerable") == it["answerable"]:
            errors.append(f"{iid}: answerable、evidence、type 三者不一致")
        for g, group in enumerate(it["evidence"]):
            if not group:
                errors.append(f"{iid}: 第 {g + 1} 组证据为空")
            for ev in group:
                doc = docs.get(ev["doc_id"])
                if doc is None:
                    errors.append(f"{iid}: 文档 {ev['doc_id']} 不在库里")
                elif doc[0] != "public":
                    errors.append(f"{iid}: 文档 {ev['doc_id']} 不是公开文档，公开题集不能用")
                elif normalize(ev["quote"]) not in doc[1]:
                    errors.append(f"{iid}: 在 {ev['doc_id']} 里找不到片段「{ev['quote'][:40]}」")
    return errors


def main(split: str = "dev") -> int:
    items = load(split)
    with connect() as conn:
        errors = check(items, split, doc_texts(conn))
    print(f"{split}: {len(items)} 题；已核对 {sum(i.get('reviewed') is True for i in items)} 题")
    print("题型：", dict(Counter(i.get("type") for i in items)))
    print("语言：", dict(Counter(i.get("lang") for i in items)))
    for e in errors:
        print("  ✗", e)
    print("通过" if not errors else f"{len(errors)} 个问题")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
