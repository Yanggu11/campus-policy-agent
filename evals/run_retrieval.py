"""检索指标：Hit@1/3/6、Recall@6、MRR，按题型拆开。默认只用公开文档和公开题；--private 用全部文档和全部题。

用法：
  uv run python -m evals.run_retrieval dev                 # 混合检索 + 查询改写（读存盘的改写结果）
  uv run python -m evals.run_retrieval dev --no-rewrite    # 不改写，做对比
  uv run python -m evals.run_retrieval dev --refresh       # 重新调大模型改写并覆盖存盘
  uv run python -m evals.run_retrieval dev --mode bm25     # 只用 BM25（或 vector）
  uv run python -m evals.run_retrieval dev --private      # 全量索引 + 非公开题，结果写到 evals/private/results/

有证据的题都算：有依据的题，以及只有部分依据的 insufficient 拒答题（docs/eval-design.md 第 6 节）。

查询改写走大模型时结果不稳定（决策 004），所以第一次跑时把改写结果存进 evals/cache/rewrite.json，
之后每次都读同一份，保证两次运行之间只有系统改动会影响分数。非公开题的改写存在 evals/private/cache/。
"""
import argparse
import json
from collections import defaultdict

from app.config import settings
from app.db import connect
from app.retrieval.bm25 import build_index
from app.retrieval.embed import get_embedder
from app.retrieval.pipeline import retrieve
from app.retrieval.rewrite import Rewrite, rewrite
from evals import common
from app.llm import collect, llm_summary
from evals import cost, runopts
from evals.common import (EVALS_DIR, current_profile, group_ranks, has_evidence, item_as_of, load, load_cache, results_dir,
                          retrieval_scores, save_cache)

K = 6            # 和 /ask 给大模型看的条数一致
DIAG_K = 20      # 没进前 6 时，再看看排在第几


def reusable(q: str, cache: dict) -> bool:
    """存盘的改写能不能直接用。当前配置的缓存只认大模型改写成功的结果（source == "llm"）；
    12-13 以前误存进去的兜底结果（超时后退回术语表）当作没有，下次重新请求。LEGACY 是历史记录，原样用。"""
    e = cache.get(q)
    return e is not None and (common.REWRITE_PROFILE == common.LEGACY or e.get("source") == "llm")


def cached_rewrite(q: str, cache: dict, refresh: bool, private: bool = False,
                   fresh: Rewrite | None = None) -> Rewrite:
    """读存盘的改写（当前改写配置那一份）；没有就现场调一次。旧缓存（LEGACY）缺的题不补。

    只把成功的大模型改写存进缓存：失败时这一次用兜底（和 /ask 一样），但不存，下次还会重新请求。
    private：这道题是非公开题（问题文本来自非公开文档）。fresh：调用方刚现场调过的改写（--timing 计时那次），
    缓存里没有时直接用它，不再调第二次。"""
    if refresh or not reusable(q, cache):
        if common.REWRITE_PROFILE == common.LEGACY:
            raise ValueError(f"旧改写缓存里没有这道题，不能用新模型补：{q}")
        r = fresh if fresh is not None and not refresh else (
            rewrite(q, private=private, refresh=True) if refresh else rewrite(q, private=private)
        )
        if r.source != "llm":
            if not reusable(q, cache):
                cache.pop(q, None)          # 以前误存的兜底结果不再写回；refresh 失败时保留原来成功的那条
            return r
        cache[q] = {"variants": r.variants, "source": r.source}
    return Rewrite(q, cache[q]["variants"], cache[q]["source"])


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


METRICS = ["hit@1", "hit@3", "hit@6", "recall@6", "rr"]


def evaluate(conn, idx, items: list[dict], cache: dict, mode: str, use_rewrite: bool,
             dedupe: bool = True, refresh: bool = False, private: bool = False,
             versions: bool | None = None) -> list[dict]:
    """对每道有证据的题跑一遍检索，返回每题的名次和分数。消融脚本也调这个函数。

    private：检索时是否包括非公开文档；idx 要用同样的 include_private 建。
    versions：开版本规则（不传时读 settings.version_rules），as_of 取题目的（没写就是 EVAL_AS_OF）。"""
    versions = settings.version_rules if versions is None else bool(versions)
    emb = lambda: get_embedder(settings.embedding_model)
    rows = []
    for it in items:
        q = it["question"]
        rw = cached_rewrite(q, cache, refresh, private=it.get("private", False)) if use_rewrite else Rewrite(q)
        run = lambda k: retrieve(conn, idx, emb, settings.embedding_model, q, k, mode,
                                 use_rewrite, private, True, rw=rw, dedupe=dedupe,
                                 versions=versions, as_of=item_as_of(it)).hits
        ranks = group_ranks(it["evidence"], run(K))
        diag = group_ranks(it["evidence"], run(DIAG_K)) if None in ranks else ranks
        rows.append({"id": it["id"], "type": it["type"], "lang": it["lang"], "question": q,
                     "private": it.get("private", False), "tags": it.get("tags", []),
                     "ranks": ranks, "ranks_top20": diag, **retrieval_scores(ranks)})
    return rows


def _avg(rs: list[dict]) -> dict:
    return {m: round(mean([r[m] for r in rs]), 3) for m in METRICS} | {"n": len(rs)}


def summarize_rows(rows: list[dict]) -> dict:
    """按题型和"全部"求各指标的平均。"""
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    return {name: _avg(rs) for name, rs in [*sorted(by_type.items()), ("全部", rows)]}


def summarize_groups(rows: list[dict]) -> dict:
    """按 exact 标签、公开 / 非公开分组求平均：看 BM25 在精确信息题上的作用、公开附表的数字。空组不列。"""
    groups = {
        "exact": [r for r in rows if "exact" in r.get("tags", [])],
        "非 exact": [r for r in rows if "exact" not in r.get("tags", [])],
        "公开题": [r for r in rows if not r.get("private")],
        "非公开题": [r for r in rows if r.get("private")],
    }
    return {name: _avg(rs) for name, rs in groups.items() if rs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="dev")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "vector"])
    ap.add_argument("--no-rewrite", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--versions", action=argparse.BooleanOptionalAction, default=None,
                    help="开启或关闭版本感知检索（默认读 VERSION_RULES）")
    ap.add_argument("--reviewed-only", action="store_true", help="只算本人核对过的题（对外报告时用）")
    ap.add_argument("--private", action="store_true", help="全量索引 + 非公开题；结果和改写缓存写到 evals/private/")
    runopts.add_args(ap)
    args = ap.parse_args()
    runopts.apply(args)

    use_rewrite = not args.no_rewrite
    use_versions = settings.version_rules if args.versions is None else bool(args.versions)
    items = runopts.select([i for i in load(args.split, args.private)
                            if has_evidence(i) and (i["reviewed"] or not args.reviewed_only)], args, args.split)
    if not items:
        raise SystemExit("没有符合筛选条件的题目")
    runopts.validate_unique_items(items)

    profile = current_profile()
    tag = (f"{args.split}-{args.mode}"
           + ("-norewrite" if args.no_rewrite else "")
           + ("-reviewed" if args.reviewed_only else "")
           + ("-quick" if args.quick else "")
           + ("-vrules" if use_versions else "")
           + ("" if args.no_rewrite else "-rw-" + ("legacy" if profile[0] == common.LEGACY
                                                    else f"{profile[1]['provider']}-{profile[1]['thinking']}")))
    base_out = results_dir(args.private) / f"{tag}.json"

    print(f"改写配置：{profile[0]}（缓存里没有的题会现场调一次改写）" if use_rewrite else "改写配置：关闭（--no-rewrite）")
    cache = load_cache(args.private)
    with runopts.reserve_output(base_out) as reserved:
        out = reserved.paths["out"]
        with connect() as conn, collect() as calls:
            idx = build_index(conn, args.private)
            rows = evaluate(conn, idx, items, cache, args.mode, use_rewrite, refresh=args.refresh,
                            private=args.private, versions=use_versions)
        if use_rewrite and common.REWRITE_PROFILE != common.LEGACY:
            save_cache(cache, args.private)
        if calls:
            print("改写调用费用：\n" + cost.format_report(cost.report(calls)))

        print(f"\n{tag}{'（全量索引）' if args.private else ''}：{len(rows)} 道有证据的题（名次 = 每个证据组在前 {K} 条里第一次出现的位置）\n")
        for r in rows:
            show = "/".join(str(x) if x else f">{K}" for x in r["ranks"])
            extra = "" if None not in r["ranks"] else "  前20：" + "/".join(str(x) if x else ">20" for x in r["ranks_top20"])
            print(f"  {r['id']} {r['type']:<13} {show:<8}{extra:<16} {r['question'][:40]}")
        summary = summarize_rows(rows)
        print(f"\n  {'题型':<14}{'题数':>4}" + "".join(f"{m:>10}" for m in METRICS))
        groups = summarize_groups(rows)
        for name, sm in {**summary, **groups}.items():
            print(f"  {name:<14}{sm['n']:>4}" + "".join(f"{sm[m]:>10.2f}" for m in METRICS))

        exec_config = {
            "version_rules": use_versions,
            "retrieval": runopts.effective_retrieval_config(
                mode=args.mode, k=K, diag_k=DIAG_K, use_rewrite=use_rewrite,
                dedupe=True, versions=use_versions, include_private=args.private,
                refresh=args.refresh,
            ),
            "llm": {"rewrite": llm_summary()["rewrite"] if use_rewrite else None},
            "cache": {
                "rewrite_disk_cache": ("legacy" if profile[0] == common.LEGACY else "current") if use_rewrite else "disabled",
                "rewrite_profile": profile[0] if use_rewrite else None,
                "refresh": bool(args.refresh and use_rewrite),
            },
            "subset": {
                "split": args.split,
                "reviewed_only": bool(args.reviewed_only),
                "quick": bool(args.quick),
                "private": bool(args.private),
                "n_items": len(rows),
            },
        }
        reserved.write_text("out", json.dumps({
            "summary": summary,
            "groups": groups,
            "config": exec_config,
            "rewrite_profile": {"name": profile[0], "meta": profile[1]} if use_rewrite else None,
            "rows": rows,
        }, ensure_ascii=False, indent=1))
    print(f"\n结果已写入 {runopts.display_rel(out, EVALS_DIR.parent)}（rr 的平均就是 MRR）")


if __name__ == "__main__":
    main()
