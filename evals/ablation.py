"""消融实验：从基础向量 RAG 开始，每次加一个模块，看每一步带来多少变化。只用公开文档。

用法：
  uv run python -m evals.ablation dev                    # 只算检索指标（读存盘的改写结果，不调大模型，几分钟）
  uv run python -m evals.ablation dev --answer           # 再对每组配置跑生成 + 评判（每组约 5 分钟）
  uv run python -m evals.ablation test --answer --reviewed-only --private   # 测试集主表：全量索引、全部 100 题
  uv run python -m evals.ablation test --answer --reviewed-only             # 测试集附表：公开索引、公开 30 题（可复现）

两种看法都给：
- 递进：从基础向量 RAG 开始每次加一个模块，Δ 是相对上一行。缺点是模块的贡献取决于加入的顺序
  （开发集上 BM25 在没有改写时加入是负贡献，有了改写才有用）。
- 去掉一个：从当前系统里每次拿掉一个模块，Δ 是相对当前系统，看"少了它掉多少"，不受顺序影响。
参考行（纯 BM25）不算 Δ。另按 exact 标签、公开 / 非公开分组列 Hit@6（docs/eval-design.md 第 6 节）。
结果写到 evals/results/ablation-<split>[-answer].md 和同名 .json；--private 时写到 evals/private/results/。
开发集的数字只用来调系统，不对外。
"""
import argparse
import json
from dataclasses import asdict, dataclass

from app.db import connect
from app.retrieval.bm25 import build_index
from evals.common import EVALS_DIR, has_evidence, load, load_cache, results_dir, save_cache
from evals.run_answer import judge_and_score, run_generation
from evals.run_retrieval import evaluate, summarize_groups, summarize_rows


@dataclass(frozen=True)
class Config:
    key: str
    label: str
    mode: str
    rewrite: bool
    dedupe: bool
    kind: str = "chain"          # chain 递进；minus 从当前系统去掉一个；ref 参考行（不算 Δ，不跑回答层）

    @property
    def reference(self) -> bool:
        return self.kind == "ref"


CONFIGS = [
    Config("vector", "基础 RAG：纯向量（BGE-M3）", "vector", False, False),
    Config("hybrid", "+ BM25，RRF 合并", "hybrid", False, False),
    Config("dedupe", "+ 结果去重", "hybrid", False, True),
    Config("rewrite", "+ 查询改写（= 当前系统）", "hybrid", True, True),
    Config("no-bm25", "当前系统 − BM25（纯向量 + 改写 + 去重）", "vector", True, True, kind="minus"),
    Config("no-dedupe", "当前系统 − 去重", "hybrid", True, False, kind="minus"),
    Config("no-rewrite", "当前系统 − 改写", "hybrid", False, True, kind="minus"),
    Config("bm25", "参考：纯 BM25", "bm25", False, False, kind="ref"),
    # 拆开"改写帮了 BM25、拖累了向量"：和纯 BM25、「当前系统 − BM25」对照看
    Config("bm25-rewrite", "参考：BM25 + 改写 + 去重", "bm25", True, True, kind="ref"),
]

RETRIEVAL_COLS = [("hit@1", "Hit@1"), ("hit@3", "Hit@3"), ("hit@6", "Hit@6"), ("recall@6", "Recall@6"), ("rr", "MRR")]
ANSWER_COLS = [("false_refusal_rate", "误拒率", True), ("miss_refusal_rate", "漏拒率", True),
               ("citation_precision", "引用正确率", False), ("point_coverage", "要点覆盖", False),
               ("latency_p95", "P95 秒", True)]          # 第三项：越小越好


def fmt(v, digits=2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def delta(cur, prev) -> str:
    if cur is None or prev is None:
        return ""
    d = cur - prev
    return "±0" if abs(d) < 0.005 else f"{d:+.2f}"


def markdown_table(results: list[dict], with_answer: bool) -> str:
    head = ["配置"] + [name for _, name in RETRIEVAL_COLS] + ["Δ Hit@6"]
    if with_answer:
        head += [name for _, name, _ in ANSWER_COLS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    chain = [r for r in results if r["kind"] == "chain"]
    full = chain[-1] if chain else None              # 递进链最后一行就是当前系统
    prev = None
    for r in results:
        rs = r["retrieval"]["全部"]
        cells = [r["label"]] + [fmt(rs[k]) for k, _ in RETRIEVAL_COLS]
        base = prev if r["kind"] == "chain" else (full if r["kind"] == "minus" else None)
        cells.append("" if base is None else delta(rs["hit@6"], base["retrieval"]["全部"]["hit@6"]))
        if with_answer:
            a = r.get("answer") or {}
            cells += [fmt(a.get(k), 1 if k == "latency_p95" else 2) for k, _, _ in ANSWER_COLS]
        lines.append("| " + " | ".join(cells) + " |")
        if r["kind"] == "chain":
            prev = r
    return "\n".join(lines)


def by_type_table(results: list[dict]) -> str:
    """每个题型的 Hit@6，看每个模块主要帮了哪类题。"""
    types = [t for t in results[0]["retrieval"] if t != "全部"]
    lines = ["| 配置 | " + " | ".join(f"{t}（{results[0]['retrieval'][t]['n']}）" for t in types) + " |",
             "|" + "---|" * (len(types) + 1)]
    for r in results:
        lines.append(f"| {r['label']} | " + " | ".join(fmt(r["retrieval"][t]["hit@6"]) for t in types) + " |")
    return "\n".join(lines)


def group_table(results: list[dict]) -> str:
    """exact / 非 exact、公开 / 非公开各组的 Hit@6：BM25 在精确信息题上有没有用、公开附表的数字。"""
    names = list(results[0].get("groups", {}))
    if not names:
        return "（没有分组）"
    lines = ["| 配置 | " + " | ".join(f"{g}（{results[0]['groups'][g]['n']}）" for g in names) + " |",
             "|" + "---|" * (len(names) + 1)]
    for r in results:
        lines.append(f"| {r['label']} | " + " | ".join(fmt(r["groups"][g]["hit@6"]) for g in names) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="dev")
    ap.add_argument("--answer", action="store_true", help="对每组配置跑生成 + 评判（调大模型，慢）")
    ap.add_argument("--reviewed-only", action="store_true", help="只算本人核对过的题（对外报告时用）")
    ap.add_argument("--only", help="逗号分隔的配置名，只跑这几组：" + ",".join(c.key for c in CONFIGS))
    ap.add_argument("--private", action="store_true", help="全量索引 + 非公开题；结果和改写缓存写到 evals/private/")
    args = ap.parse_args()

    configs = [c for c in CONFIGS if not args.only or c.key in args.only.split(",")]
    items = [i for i in load(args.split, args.private) if i["reviewed"] or not args.reviewed_only]
    answerable = [i for i in items if has_evidence(i)]          # 有依据的题 + insufficient 题
    cache = load_cache(args.private)
    missing = [i["id"] for i in answerable if i["question"] not in cache]
    if missing and any(c.rewrite for c in configs):
        print(f"注意：{len(missing)} 道题还没有存盘的改写结果，这次会调大模型补上（{missing[:5]}…）")

    results = []
    with connect() as conn:
        idx = build_index(conn, args.private)
        for c in configs:
            rows = evaluate(conn, idx, answerable, cache, c.mode, c.rewrite, dedupe=c.dedupe, private=args.private)
            results.append({**asdict(c), "reference": c.reference, "retrieval": summarize_rows(rows),
                            "groups": summarize_groups(rows),
                            "misses": [r["id"] for r in rows if r["hit@6"] < 1]})
            print(f"  检索 {c.key:<8} Hit@6 {results[-1]['retrieval']['全部']['hit@6']:.2f}")
    if any(c.rewrite for c in configs):
        save_cache(cache, args.private)

    if args.answer:
        done: dict[tuple, dict] = {}       # 「当前系统 − 改写」和递进链的「+ 去重」是同一组配置，不重复跑
        for r in results:
            if r["reference"]:
                continue
            key = (r["mode"], r["rewrite"], r["dedupe"])
            if key not in done:
                print(f"\n回答层：{r['label']}")
                gen = run_generation(items, *key, private=args.private)
                done[key] = judge_and_score(items, gen)[1]
            r["answer"] = done[key]

    n_ans, n_unans = sum(i["answerable"] for i in items), sum(not i["answerable"] for i in items)
    n_ins = sum(i.get("refuse_kind") == "insufficient" for i in items)
    title = (f"# 消融实验（{args.split}，{len(items)} 题：有依据 {n_ans}、应拒答 {n_unans}"
             f"{f'（其中只有部分依据 {n_ins}）' if n_ins else ''}"
             f"{'，全量索引' if args.private else '，只用公开文档'}"
             f"{'，只含本人核对过的题' if args.reviewed_only else ''}）")
    md = "\n\n".join([
        title,
        "递进行：每行比上一行多一个模块，Δ 相对上一行。「当前系统 − X」行：Δ 相对当前系统。"
        "检索取前 6 条（和 /ask 一致），改写读存盘结果。",
        markdown_table(results, args.answer),
        "## 各题型 Hit@6",
        by_type_table(results),
        "## 分组 Hit@6（exact 标签、公开 / 非公开）",
        group_table(results),
        "## 每组没进前 6 的题",
        "\n".join(f"- {r['label']}：{', '.join(r['misses']) or '无'}" for r in results),
    ]) + "\n"
    print("\n" + md)
    stem = f"ablation-{args.split}{'-answer' if args.answer else ''}"
    out = results_dir(args.private)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    (out / f"{stem}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"结果已写入 {(out / stem).relative_to(EVALS_DIR.parent)}.md 和 .json")


if __name__ == "__main__":
    main()
