"""回答评判：对每道题走一遍 /ask 的流程（检索 → 生成），再统计生成层的指标。只用公开文档。

指标（定义见 docs/eval-design.md 第 5 节）：
- 拒答率：应拒答的题里 found=false 的比例；误拒率：有依据的题里 found=false 的比例
- 证据引用率（代码粗判）：有依据且作答的题里，回答引用的出处覆盖了几个证据组
- 引用正确率（大模型评判）：带引用的事实句里，能从它引用的原文得出的比例
- 无引用事实句：作答里没标出处的事实句占比
- 要点覆盖率（大模型评判）：answer_points 被覆盖的比例；误拒的题算 0
- 延迟：检索 + 生成的 P50 / P95

用法：
  uv run python -m evals.run_answer dev                # 生成 + 评判
  uv run python -m evals.run_answer dev --judge-only   # 不重新生成，只对上次存下的回答重新评判（调评判提示词时用）
  uv run python -m evals.run_answer dev --tag run2     # 结果另存一份，同一配置跑几次看波动

评判模型和生成模型都是 DeepSeek，可能偏向给自己高分：每句的判断和理由都存进结果文件，要人工抽查。
"""
import argparse
import json
import statistics
import time

from app.answer import MAX_SOURCE_CHARS, generate
from app.config import settings
from app.db import connect
from app.llm import LLMError, chat_json
from app.retrieval.bm25 import build_index
from app.retrieval.embed import get_embedder
from app.retrieval.pipeline import retrieve
from app.retrieval.rewrite import Rewrite
from evals.common import EVALS_DIR, item_matches, load
from evals.run_retrieval import CACHE, cached_rewrite

JUDGE_SYSTEM = """你是严格的评审，检查一个校园制度问答系统的回答。只依据给出的原文判断，不用你自己的知识。
任务一：把回答拆成事实陈述句（"资料中没有提到""建议咨询某部门"这类不含具体事实的句子不算）。对每句：
- citations：这句后面标注的引用编号（整数列表，没有就是空列表）
- supported：只看它引用的那几段原文，能否得出这句话？能 = true，不能或与原文不符 = false；没有引用的写 null
- reason：一句话说明理由
任务二：对每条参考要点，判断回答是否覆盖了它的意思（语言不同、措辞不同都算覆盖）。
只输出 JSON：{"claims": [{"text": "...", "citations": [1], "supported": true, "reason": "..."}],
              "points": [{"point": "...", "covered": true}]}"""


def judge_prompt(question: str, answer: str, sources: list[dict], points: list[str]) -> str:
    # 和生成时给模型的资料格式一致（带出处、同样截断）：第一版只给正文，学校名在文档标题里的句子被误判为"不支持"
    def block(s: dict) -> str:
        text = s["text"] if len(s["text"]) <= MAX_SOURCE_CHARS else s["text"][:MAX_SOURCE_CHARS] + "……"
        return f"[{s['n']}] 出处：{s.get('citation', s['doc_id'])}\n{text}"
    src = "\n\n".join(block(s) for s in sources) or "（回答没有引用任何原文）"
    pts = "\n".join(f"- {p}" for p in points) or "（无）"
    return f"【问题】\n{question}\n\n【系统回答】\n{answer}\n\n【引用编号对应的原文】\n{src}\n\n【参考要点】\n{pts}"


def judge(question: str, answer: str, sources: list[dict], points: list[str], tries: int = 2) -> dict:
    # 评判要逐句核对，推理很长：3000 token 时 8/22 题推理用完、正文为空，所以给到 8000，失败再试一次
    for t in range(tries):
        try:
            data = chat_json(judge_prompt(question, answer, sources, points), system=JUDGE_SYSTEM,
                             max_tokens=8000, timeout=180)
            break
        except LLMError:
            if t == tries - 1:
                raise
    claims = [c for c in data.get("claims", []) if isinstance(c, dict)]
    pts = [p for p in data.get("points", []) if isinstance(p, dict)]
    return {"claims": claims, "points": pts}


def evidence_cited(evidence: list[list[dict]], sources: list[dict]) -> float:
    """回答引用的出处覆盖了几成证据组（代码粗判：引用的原文里包含证据片段即算）。"""
    if not evidence:
        return 0.0
    got = sum(any(item_matches(ev, s["doc_id"], s["text"]) for s in sources for ev in group) for group in evidence)
    return got / len(evidence)


def score_item(it: dict, row: dict) -> dict:
    """单题分数。row 里有 found / sources / judge。"""
    out = {"refused": not row["found"]}
    if not it["answerable"]:
        return out
    if not row["found"]:
        return out | {"evidence_cited": 0.0, "points": 0.0, "claims": 0, "supported": 0, "uncited": 0}
    if row.get("judge_error") or row.get("judge") is None:
        # 评判本身失败（推理用完 token 等）：不知道答得怎样，不算 0 分，从句子和要点的平均里拿掉，单独报数量
        return out | {"evidence_cited": evidence_cited(it["evidence"], row["sources"]), "judge_failed": True}
    j = row["judge"]
    cited = [c for c in j["claims"] if c.get("citations")]
    covered = sum(p.get("covered") is True for p in j["points"])
    return out | {
        "evidence_cited": evidence_cited(it["evidence"], row["sources"]),
        "claims": len(cited),
        "supported": sum(c.get("supported") is True for c in cited),
        "uncited": len(j["claims"]) - len(cited),
        "all_claims": len(j["claims"]),
        "points": covered / len(it["answer_points"]) if it["answer_points"] else 0.0,
    }


def summarize(items: list[dict], scores: dict[str, dict], latencies: list[float]) -> dict:
    ans = [scores[i["id"]] for i in items if i["answerable"]]
    unans = [scores[i["id"]] for i in items if not i["answerable"]]
    answered = [s for s in ans if not s["refused"] and not s.get("judge_failed")]
    judged = [s for s in ans if not s.get("judge_failed")]
    claims = sum(s["claims"] for s in answered)
    all_claims = sum(s.get("all_claims", 0) for s in answered)
    pct = lambda xs, q: statistics.quantiles(xs, n=20)[q - 1] if len(xs) >= 2 else (xs[0] if xs else 0.0)
    return {
        "n_answerable": len(ans), "n_unanswerable": len(unans),
        "refusal_rate": sum(s["refused"] for s in unans) / len(unans) if unans else None,
        "false_refusal_rate": sum(s["refused"] for s in ans) / len(ans) if ans else None,
        "n_judge_failed": len(ans) - len(judged),
        "evidence_cited": statistics.mean(s["evidence_cited"] for s in answered) if answered else None,
        "citation_precision": sum(s["supported"] for s in answered) / claims if claims else None,
        "uncited_claim_rate": sum(s["uncited"] for s in answered) / all_claims if all_claims else None,
        "point_coverage": statistics.mean(s["points"] for s in judged) if judged else None,
        "latency_p50": round(statistics.median(latencies), 2) if latencies else None,
        "latency_p95": round(pct(latencies, 19), 2) if latencies else None,
    }


def run_generation(items: list[dict], mode: str = "hybrid", use_rewrite: bool = True,
                   dedupe: bool = True) -> dict[str, dict]:
    """默认就是 /ask 的配置；消融脚本传入别的检索配置。"""
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    emb = lambda: get_embedder(settings.embedding_model)
    rows = {}
    with connect() as conn:
        idx = build_index(conn, False)
        emb().encode(["warmup"])
        for it in items:
            q = it["question"]
            rw = cached_rewrite(q, cache, False) if use_rewrite else Rewrite(q)
            t0 = time.perf_counter()
            hits = retrieve(conn, idx, emb, settings.embedding_model, q, settings.answer_k, mode,
                            use_rewrite, False, True, rw=rw, dedupe=dedupe).hits
            t1 = time.perf_counter()
            a = generate(q, hits)
            t2 = time.perf_counter()
            rows[it["id"]] = {"question": q, "answer": a.text, "found": a.found, "warnings": a.warnings,
                              "error": a.error, "sources": a.sources,
                              "retrieved": [h.citation for h in hits],
                              "latency": {"retrieve": round(t1 - t0, 2), "generate": round(t2 - t1, 2)}}
            print(f"  生成 {it['id']}  found={a.found}  {t2 - t0:.1f}s")
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def judge_and_score(items: list[dict], rows: dict[str, dict]) -> tuple[dict, dict]:
    """给作答了的有依据题请评判，再算每题分数和汇总。会把评判结果写回 rows。"""
    for it in items:
        row = rows[it["id"]]
        row.pop("judge", None)
        row.pop("judge_error", None)
        if it["answerable"] and row["found"]:
            try:
                row["judge"] = judge(it["question"], row["answer"], row["sources"], it["answer_points"])
            except LLMError as e:
                row["judge_error"] = str(e)
            print(f"  评判 {it['id']}")
    scores = {it["id"]: score_item(it, rows[it["id"]]) for it in items}
    lat = [rows[it["id"]]["latency"]["retrieve"] + rows[it["id"]]["latency"]["generate"] for it in items]
    return scores, summarize(items, scores, lat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="dev")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--reviewed-only", action="store_true")
    ap.add_argument("--tag", default="", help="结果另存为 answer-<split>-<tag>.json：同一配置跑几次看生成波动时用")
    args = ap.parse_args()

    items = [i for i in load(args.split) if i["reviewed"] or not args.reviewed_only]
    out = EVALS_DIR / "results" / f"answer-{args.split}{'-' + args.tag if args.tag else ''}.json"
    if args.judge_only:
        rows = json.loads(out.read_text(encoding="utf-8"))["rows"]
    else:
        rows = run_generation(items)

    scores, summary = judge_and_score(items, rows)

    print(f"\n{'题':<9}{'类型':<14}{'作答':>4}{'证据':>6}{'引用对/有引用':>12}{'无引用':>6}{'要点':>6}{'秒':>6}")
    for it in items:
        s, r = scores[it["id"]], rows[it["id"]]
        sec = r["latency"]["retrieve"] + r["latency"]["generate"]
        if not it["answerable"]:
            print(f"{it['id']:<9}{it['type']:<14}{'拒' if s['refused'] else '答!':>4}{'':>6}{'':>12}{'':>6}{'':>6}{sec:>6.1f}")
        elif s["refused"]:
            print(f"{it['id']:<9}{it['type']:<14}{'拒!':>4}{'':>6}{'':>12}{'':>6}{'0':>6}{sec:>6.1f}")
        elif s.get("judge_failed"):
            print(f"{it['id']:<9}{it['type']:<14}{'答':>4}{s['evidence_cited']:>6.2f}  评判失败，不计入{sec:>14.1f}")
        else:
            print(f"{it['id']:<9}{it['type']:<14}{'答':>4}{s['evidence_cited']:>6.2f}"
                  f"{s['supported']:>7}/{s['claims']:<4}{s['uncited']:>6}{s['points']:>6.2f}{sec:>6.1f}")
    print()
    for k, v in summary.items():
        print(f"  {k:<20}{v if not isinstance(v, float) else round(v, 3)}")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "scores": scores, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n结果已写入 {out.relative_to(EVALS_DIR.parent)}（每句的评判理由在 rows.*.judge 里）")


if __name__ == "__main__":
    main()
