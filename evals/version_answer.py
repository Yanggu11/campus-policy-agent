"""S5 版本专项真实回答评测（docs/agent-workflow.md 第 9、10 节）：对 version-dev 用例实际生成回答，
用纯代码核对最终引用是否命中适用版本，不调 Judge，不额外花评判费。

与 evals/version_dev.py 的区别：
- version_dev.py 只测检索状态与排序（不调生成模型）；
- version_answer.py 通过共用入口 answer_question 实际生成回答（支持 B0 legacy 与 G2 agent），
  代码核对最终引用的文档是否属于该用例在 as_of 下的适用版本，区分：
  - correct_version：回答成立且引用了目标适用版本（若同时引用了其他版本作对比，另记 mixed_with_wrong=True）
  - correct_no_applicable：用例无适用版本（applicable 为空，如 vp-03）且系统正确拒答（found=False）
  - wrong_version：引用了同族非适用版本且未引用适用版本（或无适用版本时仍用过期版作答）
  - uncited：未引用目标文档族，或在存在适用版本时拒答
  - needs_clarification：并行多批次用例（parallel）或系统触发 needs_clarification 澄清标记

沿用 evals/version_dev.py 的防泄漏检查：启动前校验所有用例文档族与测试集候选池零交集。

用法（示例）：
  AGENT_ENGINE=legacy VERSION_RULES=false uv run python -m evals.version_answer --llm formal --private --timing --tag s5-b0
  AGENT_ENGINE=agent  VERSION_RULES=false uv run python -m evals.version_answer --llm formal --private --timing --tag s5-g2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from datetime import date

from app.agent.run import AskOptions, answer_question, rewrite_budget_calls
from app.config import settings
from app.db import connect
from app.llm import collect, llm_summary, use_cache
from app.retrieval.bm25 import build_index
from app.retrieval.embed import get_embedder
from app.retrieval.rewrite import Rewrite, llm_variants, rewrite
from app.retrieval.versioning import load_meta
from evals import common, cost, runopts
from evals.check import dev_used_docs, doc_sections, overlap_pairs, pool
from evals.common import EVALS_DIR, load, load_cache, results_dir, save_cache
from evals.run_retrieval import cached_rewrite
from evals.version_dev import load_cases


def grade_version_case(case: dict, row: dict) -> dict:
    """纯代码核对一道 version-dev 真实回答：不调 Judge。接口报错优先单列 generation_error，绝不计为正确拒答或通过。"""
    family_docs = set((case.get("status") or {}).keys())
    applicable = set(case.get("applicable") or [])
    is_parallel = any(st == "parallel" for st in (case.get("status") or {}).values())

    found = bool(row.get("found"))
    sources = row.get("sources") or []
    verify = row.get("verify") or {}
    cited_docs = [s["doc_id"] for s in sources if isinstance(s, dict) and s.get("doc_id")]
    cited_family = [d for d in cited_docs if d in family_docs]
    cited_applicable = list(dict.fromkeys(d for d in cited_family if d in applicable))
    cited_wrong = list(dict.fromkeys(d for d in cited_family if d not in applicable))
    needs_clar = bool(verify.get("needs_clarification"))
    used_lookup = any(
        tc.get("tool") == "lookup_versions" for tc in (verify.get("tool_calls") or [])
    )

    if row.get("error"):
        return {
            "id": case["id"],
            "family": case.get("family"),
            "as_of": case.get("as_of"),
            "applicable": sorted(applicable),
            "is_parallel_case": is_parallel,
            "found": found,
            "error": row.get("error"),
            "outcome": "generation_error",
            "passed": False,
            "cited_docs": cited_docs,
            "cited_applicable": [],
            "cited_wrong": [],
            "mixed_with_wrong": False,
            "needs_clarification": needs_clar,
            "used_lookup_versions": used_lookup,
        }

    if is_parallel:
        outcome = "needs_clarification"
        passed = bool(found and cited_applicable and needs_clar)
    elif needs_clar and not applicable:
        outcome = "needs_clarification"
        passed = not found
    elif not applicable:
        if not found:
            outcome = "correct_no_applicable"
            passed = True
        elif cited_wrong:
            outcome = "wrong_version"
            passed = False
        else:
            outcome = "uncited"
            passed = False
    else:
        if needs_clar and not cited_applicable:
            outcome = "needs_clarification"
            passed = False
        elif found and cited_applicable:
            outcome = "correct_version"
            passed = True
        elif found and cited_wrong:
            outcome = "wrong_version"
            passed = False
        else:
            outcome = "uncited"
            passed = False

    return {
        "id": case["id"],
        "family": case.get("family"),
        "as_of": case.get("as_of"),
        "applicable": sorted(applicable),
        "is_parallel_case": is_parallel,
        "found": found,
        "outcome": outcome,
        "passed": passed,
        "cited_docs": cited_docs,
        "cited_applicable": cited_applicable,
        "cited_wrong": cited_wrong,
        "mixed_with_wrong": bool(cited_applicable and cited_wrong),
        "needs_clarification": needs_clar,
        "used_lookup_versions": used_lookup,
    }


def summarize_version_answers(cases: list[dict], rows: dict[str, dict], grades: dict[str, dict]) -> dict:
    """汇总 10 题（或 7 题公开）版本专项真实回答指标、调用次数、延迟与费用。"""
    outcomes = Counter(g["outcome"] for g in grades.values())
    applicable_cases = [c for c in cases if c.get("applicable")]
    applicable_cited_n = sum(
        1 for c in applicable_cases if grades[c["id"]]["outcome"] == "correct_version"
    )
    passed_n = sum(1 for g in grades.values() if g["passed"])
    lookup_n = sum(1 for g in grades.values() if g["used_lookup_versions"])
    clar_n = sum(1 for g in grades.values() if g["needs_clarification"])

    lat0 = [rows[c["id"]]["latency"]["retrieve"] + rows[c["id"]]["latency"]["generate"] for c in cases]
    lat = [x + rows[c["id"]]["latency"].get("rewrite", 0.0) for x, c in zip(lat0, cases)]
    calls = [rows[c["id"]]["llm_calls"] for c in cases]
    pct = lambda xs, q: statistics.quantiles(xs, n=20)[q - 1] if len(xs) >= 2 else (xs[0] if xs else 0.0)

    entries = []
    for c in cases:
        r = rows[c["id"]]
        entries += r.get("usage_rewrite", []) + r.get("usage_answer", [])

    gen_err_ids = sorted(cid for cid, g in grades.items() if g["outcome"] == "generation_error")
    return {
        "n_cases": len(cases),
        "n_applicable_cases": len(applicable_cases),
        "applicable_cited_count": applicable_cited_n,
        "applicable_cited_rate": round(applicable_cited_n / len(applicable_cases), 4) if applicable_cases else None,
        "passed_count": passed_n,
        "generation_error_count": len(gen_err_ids),
        "generation_error_ids": gen_err_ids,
        "outcomes": dict(outcomes),
        "lookup_versions_cases": lookup_n,
        "needs_clarification_cases": clar_n,
        "llm_calls_mean": round(statistics.mean(calls), 2) if calls else None,
        "llm_calls_max": max(calls) if calls else 0,
        "llm_calls_over_5": sum(c > 5 for c in calls),
        "latency_p50": round(statistics.median(lat), 2) if lat else None,
        "latency_p95": round(pct(lat, 19), 2) if lat else None,
        "latency_no_rewrite_p95": round(pct(lat0, 19), 2) if lat0 else None,
        "latency_with_rewrite": all("rewrite" in rows[c["id"]]["latency"] for c in cases),
        "latency_valid": not any(e.get("cached") for e in entries),
        "engine": settings.agent_engine,
        "version_rules": settings.version_rules,
        "llm": llm_summary(),
        "cost": cost.report(entries),
    }


def run_version_answers(
    cases: list[dict],
    *,
    private: bool = False,
    use_rewrite: bool = True,
    versions: bool | None = None,
    timing: bool = False,
    engine: str | None = None,
) -> tuple[dict[str, dict], dict[str, dict], dict]:
    """执行 version-dev 真实回答对照并代码核对引用（不调 Judge）。"""
    versions_on = settings.version_rules if versions is None else versions
    eff_engine = engine or settings.agent_engine
    cache = load_cache(private)
    emb = lambda: get_embedder(settings.embedding_model)
    rows: dict[str, dict] = {}
    grades: dict[str, dict] = {}

    with connect() as conn:
        # 复用 version_dev.py 的防泄漏检查：绝不触碰测试集候选池
        docs = doc_sections(conn)
        p = pool(docs, dev_used_docs(load("dev", private=True), docs, overlap_pairs(conn)))
        meta = load_meta(conn, True)
        test_pool = set(p["public"]) | set(p["private"])
        for c in cases:
            fam_docs = {d for d, m in meta.items() if m.family_id == c["family"]} | set(c.get("also", {}))
            if fam_docs & test_pool:
                raise SystemExit(f"{c['id']}：文档族 {c['family']} 含测试集候选池文档 {sorted(fam_docs & test_pool)}，禁止运行")

        idx = build_index(conn, private)
        emb().encode(["warmup"])

        for c in cases:
            q = c["question"]
            # 文档族中只要含非公开文档，问题改写按 private 处理以遵守供应商白名单
            q_private = any(d in meta and meta[d].access != "public" for d in (c.get("status") or {}))
            tr = time.perf_counter()
            t_rw = 0.0
            with collect() as rw_calls:
                if use_rewrite and timing:
                    llm_variants.cache_clear()
                    live = rewrite(q, private=q_private)
                    t_rw = time.perf_counter() - tr
                    rw = cached_rewrite(q, cache, False, private=q_private, fresh=live)
                else:
                    rw = cached_rewrite(q, cache, False, private=q_private) if use_rewrite else Rewrite(q)
            rw_budget = rewrite_budget_calls(rw_calls, use_rewrite, rw)

            opts = AskOptions.from_settings(
                include_private=private,
                use_rewrite=use_rewrite,
                versions=versions_on,
                as_of=date.fromisoformat(c["as_of"]),
                engine=eff_engine,
            )
            with collect() as gen_calls:
                r = answer_question(
                    conn, idx, emb, settings.embedding_model, q, opts, rw=rw,
                    prior_llm_calls=rw_budget, started=tr,
                )
            a, hits = r.answer, r.hits
            first_hits_meta = [
                {"doc_id": h.doc_id, "section_id": h.section_id,
                 "chunk_ids": list(h.chunk_ids) if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])}
                for h in hits
            ]
            first_hits_sha = hashlib.sha256(
                json.dumps(first_hits_meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16]
            rw_sha = hashlib.sha256(
                json.dumps(r.rewrite.queries, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            row = {
                "question": q,
                "family": c["family"],
                "as_of": c["as_of"],
                "answer": a.text,
                "found": a.found,
                "warnings": a.warnings,
                "error": a.error,
                "sources": a.sources,
                "retrieved": [h.citation for h in hits],
                "first_hits_meta": first_hits_meta,
                "first_hits_sha256": first_hits_sha,
                "rewrite_digest": {"source": r.rewrite.source, "n_queries": len(r.rewrite.queries),
                                   "queries_sha256": rw_sha},
                "verify": a.verify,
                "llm_calls": rw_budget + len(gen_calls),
                "usage_rewrite": rw_calls,
                "usage_answer": gen_calls,
                "latency": ({"rewrite": round(t_rw, 2)} if timing and use_rewrite else {})
                           | {k: round(v, 2) for k, v in r.timing.items()},
            }
            rows[c["id"]] = row
            grades[c["id"]] = grade_version_case(c, row)
            g = grades[c["id"]]
            print(
                f"  {c['id']:<6} {g['outcome']:<22} found={str(a.found):<5} "
                f"引={g['cited_applicable'] or g['cited_wrong'] or []} "
                f"{time.perf_counter() - tr:.1f}s 调用 {row['llm_calls']} 次"
            )

    if use_rewrite and common.REWRITE_PROFILE != common.LEGACY:
        save_cache(cache, private)
    summary = summarize_version_answers(cases, rows, grades)
    summary["engine"] = eff_engine
    summary["version_rules"] = versions_on
    return rows, grades, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="S5 版本专项真实回答对照（不调 Judge）")
    ap.add_argument("--private", action="store_true", help="跑全量 10 例（含 evals/private/version-dev.jsonl）")
    ap.add_argument("--engine", choices=["legacy", "graph", "agent"], help="覆盖 AGENT_ENGINE")
    ap.add_argument("--tag", default="", help="结果文件名附加标签，防覆盖")
    runopts.add_args(ap, answer=True)
    args = ap.parse_args()
    runopts.apply(args)
    if args.engine:
        settings.agent_engine = args.engine

    cases = load_cases(args.private)
    out = results_dir(args.private) / (
        f"version-answer-{settings.agent_engine}{runopts.suffix(args)}{'-' + args.tag if args.tag else ''}.json"
    )
    roles = runopts.cache_roles(args) - {"judge"}
    n_rw = len(cases) if args.timing else runopts.rewrite_misses(cases, load_cache(args.private))
    est = cost.estimate({"rewrite": n_rw, "answer": len(cases)})
    print(f"版本专项 {len(cases)} 题；engine={settings.agent_engine}；VERSION_RULES={settings.version_rules}")
    print("模型：" + "；".join(
        f"{cost.ROLE_NAMES[r]} {v.get('provider')}/{v.get('model')}（思考 {v.get('thinking')}）"
        for r, v in llm_summary().items() if r != "judge"
    ))
    print(f"复用缓存的环节：{', '.join(cost.ROLE_NAMES[r] for r in sorted(roles)) or '无'}")
    print(cost.format_estimate(est))
    runopts.confirm_budget(est["total"], args)

    with use_cache(runopts.LLM_CACHE_DIR, roles) as cc:
        rows, grades, summary = run_version_answers(
            cases, private=args.private, timing=args.timing, engine=settings.agent_engine,
        )
        if cc:
            summary["cache_hits"] = {r: {"hit": cc.hits[r], "miss": cc.misses[r]} for r in sorted(cc.roles)}
    summary["estimate"] = est

    # 先落盘再打印，保证任何打印异常都不会丢失结果
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "grades": grades, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    print(
        f"\n汇总：通过 {summary['passed_count']}/{summary['n_cases']}，"
        f"适用版本正确引用 {summary['applicable_cited_count']}/{summary['n_applicable_cases']}，"
        f"生成报错 {summary['generation_error_count']}，"
        f"outcomes={summary['outcomes']}，"
        f"均次 {summary['llm_calls_mean']}（最大 {summary['llm_calls_max']}），"
        f"P50={summary['latency_p50']}s / P95={summary['latency_p95']}s"
    )
    print("费用：\n" + cost.format_report(summary["cost"]))
    print(f"结果已写入 {out.relative_to(EVALS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
