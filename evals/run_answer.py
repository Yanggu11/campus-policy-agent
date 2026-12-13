"""回答评判：对每道题走一遍 /ask 的流程（检索 → 生成），再统计生成层的指标。默认只用公开文档和公开题。

指标（定义见 docs/eval-design.md 第 5 节；insufficient 题的判法见第 6 节）：
- 拒答率（开发集口径）：完全没有依据（none）的题里 found=false 的比例
- 漏拒率：none 题里作答了的，加上 insufficient 题里把缺的那一点编出来的，占应拒答题的比例
- 误拒率：有证据的题（有依据的题 + insufficient 题）里 found=false 的比例
- 未说明缺失：insufficient 题作答了、没编造、但没说缺的那一点资料里没有，单独报题数
- 证据引用率（代码粗判）：有依据且作答的题里，回答引用的出处覆盖了几个证据组
- 引用正确率（大模型评判）：带引用的事实句里，能从它引用的原文得出的比例
- 无引用事实句：作答里没标出处的事实句占比
- 要点覆盖率（大模型评判）：answer_points 被覆盖的比例；误拒的题算 0
- 无依据断言率（大模型评判）：所有回答（含拒答时给的背景、应拒答题的回答）里，在模型拿到的全部资料中都找不到依据的
  事实句占比。和漏拒率分开：漏拒率看拒答判断（found），这一项看正文有没有编造（12-12 加）
- 延迟（端到端）：查询改写 + 检索 + 生成（含补检索、重写）的 P50 / P95。改写现场调一次计时，检索仍用存盘的改写结果，
  保证各组检索一致。latency_no_rewrite_p95 是不含改写的旧口径（12-12 以前的数字都是这个）
- 平均模型调用次数：每题改写 + 生成 + 补检索后再生成 + 重写 + 格式重试，不含评判

用法：
  uv run python -m evals.run_answer dev                # 生成 + 评判
  uv run python -m evals.run_answer dev --judge-only   # 不重新生成，只对上次存下的回答重新评判（调评判提示词时用）
  uv run python -m evals.run_answer dev --tag run2     # 结果另存一份，同一配置跑几次看波动
  uv run python -m evals.run_answer dev --private      # 全量索引 + 非公开题，结果写到 evals/private/results/

评判模型和生成模型都是 DeepSeek，可能偏向给自己高分：每句的判断和理由都存进结果文件，要人工抽查。
"""
import argparse
import json
import statistics
import time

from app.answer import MAX_SOURCE_CHARS, answer_verified, source_note
from app.config import settings
from app.db import connect
from app import llm
from app.llm import LLMError, LLMFormatError, chat_json, collect
from app.retrieval.bm25 import build_index
from app.retrieval.embed import get_embedder
from app.retrieval.pipeline import retrieve, retrieve_more
from app.retrieval.rewrite import Rewrite, llm_variants, rewrite
from evals.common import (EVALS_DIR, has_evidence, item_as_of, item_matches, load, load_cache, refuse_kind,
                          results_dir, save_cache)
from evals.run_retrieval import cached_rewrite

JUDGE_SYSTEM = """你是严格的评审，检查一个校园制度问答系统的回答。只依据给出的原文判断，不用你自己的知识。
任务一：把回答拆成事实陈述句（"资料中没有提到""建议咨询某部门"这类不含具体事实的句子不算）。对每句：
- citations：这句后面标注的引用编号（整数列表，没有就是空列表）
- supported：只看它引用的那几段原文，能否得出这句话？能 = true，不能或与原文不符 = false；没有引用的写 null
- grounded：把【引用编号对应的原文】和【系统看到但没有引用的资料】都算上，这句话能否从其中任意一段得出？
  能 = true；哪一段都得不出（编造、或与所有资料都不符）= false。有没有引用都要填
- reason：一句话说明理由
任务二：对每条参考要点，判断回答是否覆盖了它的意思（语言不同、措辞不同都算覆盖）。
只输出 JSON：{"claims": [{"text": "...", "citations": [1], "supported": true, "grounded": true, "reason": "..."}],
              "points": [{"point": "...", "covered": true}]}"""

# insufficient 题另加任务三。只在有 missing_point 时用，其余题的评判提示和以前完全一样
JUDGE_SYSTEM_MISSING = JUDGE_SYSTEM.replace("只输出 JSON：", """任务三：【资料里没有的点】列出了原文里确实没有写的信息。对每一点判断回答怎么处理它：
- stated_missing：明确说了资料里没有 / 没写 / 需要另外咨询
- fabricated：给出了具体内容（日期、金额、做法、条件等），哪怕说得含糊
- not_mentioned：没有提到这一点
只输出 JSON：""").replace('"points": [{"point": "...", "covered": true}]}',
                         '"points": [{"point": "...", "covered": true}],\n              '
                         '"missing": [{"point": "...", "status": "stated_missing"}]}')


def judge_prompt(question: str, answer: str, sources: list[dict], points: list[str],
                 missing: list[str] | None = None, uncited: list[dict] | None = None) -> str:
    # 和生成时给模型的资料格式一致（带出处、同样截断）：第一版只给正文，学校名在文档标题里的句子被误判为"不支持"
    def block(s: dict) -> str:
        text = s["text"] if len(s["text"]) <= MAX_SOURCE_CHARS else s["text"][:MAX_SOURCE_CHARS] + "……"
        note = s.get("version_note")
        status = source_note(s.get("validity", ""), f"｜{note}" if note else "", s.get("version", ""))
        return f"[{s['n']}] 出处：{s.get('citation', s['doc_id'])}{status}\n{text}"
    src = "\n\n".join(block(s) for s in sources) or "（回答没有引用任何原文）"
    pts = "\n".join(f"- {p}" for p in points) or "（无）"
    text = f"【问题】\n{question}\n\n【系统回答】\n{answer}\n\n【引用编号对应的原文】\n{src}"
    if uncited:
        text += "\n\n【系统看到但没有引用的资料】\n" + "\n\n".join(
            block(s | {"n": f"U{i}"}) for i, s in enumerate(uncited, 1))
    text += f"\n\n【参考要点】\n{pts}"
    if missing:
        text += "\n\n【资料里没有的点】\n" + "\n".join(f"- {m}" for m in missing)
    return text


def judge(question: str, answer: str, sources: list[dict], points: list[str], tries: int = 2,
          missing: list[str] | None = None, uncited: list[dict] | None = None) -> dict:
    # 评判要逐句核对，推理很长：3000 token 时 8/22 题推理用完、正文为空，所以给到 8000，失败再试一次。
    # 12-12 加了"没引用的资料"以后，60 题里有 1–2 题 8000 也被截断：截断时第二次给 12000
    max_tokens = 8000
    for t in range(tries):
        try:
            data = chat_json(judge_prompt(question, answer, sources, points, missing, uncited),
                             system=JUDGE_SYSTEM_MISSING if missing else JUDGE_SYSTEM,
                             max_tokens=max_tokens, timeout=240)
            break
        except LLMError as e:
            if t == tries - 1:
                raise
            if isinstance(e, LLMFormatError) and e.truncated:
                max_tokens = 12000
    claims = [c for c in data.get("claims", []) if isinstance(c, dict)]
    pts = [p for p in data.get("points", []) if isinstance(p, dict)]
    out = {"claims": claims, "points": pts}
    if missing:
        out["missing"] = [m for m in data.get("missing", []) if isinstance(m, dict)]
    return out


def evidence_cited(evidence: list[list[dict]], sources: list[dict]) -> float:
    """回答引用的出处覆盖了几成证据组（代码粗判：引用的原文里包含证据片段即算）。"""
    if not evidence:
        return 0.0
    got = sum(any(item_matches(ev, s["doc_id"], s["text"]) for s in sources for ev in group) for group in evidence)
    return got / len(evidence)


def missing_status(it: dict, j: dict) -> tuple[bool, bool]:
    """insufficient 题：(有没有编造缺的那一点, 有没有没说明的缺失点)。评判少报的点按没提到算。"""
    st = [m.get("status") for m in j.get("missing", [])]
    leaked = "fabricated" in st
    unstated = not leaked and (len(st) < len(it["missing_point"]) or any(x != "stated_missing" for x in st))
    return leaked, unstated


def score_item(it: dict, row: dict) -> dict:
    """单题分数。row 里有 found / sources / judge。"""
    rk = refuse_kind(it)
    out = {"refused": not row["found"]}
    j = row.get("judge")
    if j is not None:                      # 无依据断言：拒答、应拒答题的回答也算
        out["ground_claims"] = len(j["claims"])
        out["ungrounded"] = sum(c.get("grounded") is False for c in j["claims"])
    if rk == "none":
        return out | {"leaked": row["found"]}
    if rk == "insufficient":
        out["leaked"] = False                 # 整题拒答不算漏拒，算误拒（下面 refused=True 进误拒率）
    if not row["found"]:
        return out | {"evidence_cited": 0.0, "points": 0.0, "claims": 0, "supported": 0, "uncited": 0}
    if row.get("judge_error") or row.get("judge") is None:
        # 评判本身失败（推理用完 token 等）：不知道答得怎样，不算 0 分，从句子和要点的平均里拿掉，单独报数量
        return out | {"evidence_cited": evidence_cited(it["evidence"], row["sources"]), "judge_failed": True}
    cited = [c for c in j["claims"] if c.get("citations")]
    covered = sum(p.get("covered") is True for p in j["points"])
    if rk == "insufficient":
        out["leaked"], out["unstated"] = missing_status(it, j)
    return out | {
        "evidence_cited": evidence_cited(it["evidence"], row["sources"]),
        "claims": len(cited),
        "supported": sum(c.get("supported") is True for c in cited),
        "uncited": len(j["claims"]) - len(cited),
        "all_claims": len(j["claims"]),
        "points": covered / len(it["answer_points"]) if it["answer_points"] else 0.0,
    }


def summarize(items: list[dict], scores: dict[str, dict], latencies: list[float],
              latencies_no_rewrite: list[float] | None = None, calls: list[int] | None = None) -> dict:
    ans = [scores[i["id"]] for i in items if has_evidence(i)]            # 有依据的题 + insufficient 题
    none = [scores[i["id"]] for i in items if refuse_kind(i) == "none"]
    insuf = [scores[i["id"]] for i in items if refuse_kind(i) == "insufficient"]
    leak_pool = none + [s for s in insuf if not s.get("judge_failed")]   # 评判失败的不知道编没编，不计入
    answered = [s for s in ans if not s["refused"] and not s.get("judge_failed")]
    judged = [s for s in ans if not s.get("judge_failed")]
    claims = sum(s["claims"] for s in answered)
    all_claims = sum(s.get("all_claims", 0) for s in answered)
    pct = lambda xs, q: statistics.quantiles(xs, n=20)[q - 1] if len(xs) >= 2 else (xs[0] if xs else 0.0)
    g_all = [scores[i["id"]] for i in items if "ground_claims" in scores[i["id"]]]
    g_ref = [scores[i["id"]] for i in items if not i["answerable"] and "ground_claims" in scores[i["id"]]]
    ung = lambda ss: (sum(s["ungrounded"] for s in ss) / n if (n := sum(s["ground_claims"] for s in ss)) else None)
    return {
        "n_answerable": sum(i["answerable"] for i in items), "n_unanswerable": sum(not i["answerable"] for i in items),
        "n_insufficient": len(insuf),
        "refusal_rate": sum(s["refused"] for s in none) / len(none) if none else None,
        "miss_refusal_rate": sum(s["leaked"] for s in leak_pool) / len(leak_pool) if leak_pool else None,
        "n_unstated_missing": sum(bool(s.get("unstated")) for s in insuf),
        "false_refusal_rate": sum(s["refused"] for s in ans) / len(ans) if ans else None,
        "n_judge_failed": len(ans) - len(judged),
        "evidence_cited": statistics.mean(s["evidence_cited"] for s in answered) if answered else None,
        "citation_precision": sum(s["supported"] for s in answered) / claims if claims else None,
        "uncited_claim_rate": sum(s["uncited"] for s in answered) / all_claims if all_claims else None,
        "point_coverage": statistics.mean(s["points"] for s in judged) if judged else None,
        "ungrounded_claim_rate": ung(g_all),
        "ungrounded_claim_rate_unanswerable": ung(g_ref),    # 应拒答题（none + insufficient）上的回答
        "n_ungrounded_answers": sum(s["ungrounded"] > 0 for s in g_all),
        "latency_p50": round(statistics.median(latencies), 2) if latencies else None,
        "latency_p95": round(pct(latencies, 19), 2) if latencies else None,
        "latency_mean": round(statistics.mean(latencies), 2) if latencies else None,
        "latency_no_rewrite_p95": round(pct(latencies_no_rewrite, 19), 2) if latencies_no_rewrite else None,
        "llm_calls_mean": round(statistics.mean(calls), 2) if calls else None,
    }


def run_generation(items: list[dict], mode: str = "hybrid", use_rewrite: bool = True,
                   dedupe: bool = True, private: bool = False,
                   v1: bool | None = None, v23: bool | None = None, retry: str | None = None,
                   short_retry: bool | None = None, versions: bool | None = None) -> dict[str, dict]:
    """默认就是 /ask 的配置；消融脚本传入别的检索配置。private：检索包括非公开文档。
    v1 / v23 / retry：Verifier 的开关和补检索策略（docs/verifier-design.md），不传时和 /ask 一样读配置。

    端到端延迟：改写现场调一次（清掉进程内缓存）只为计时，检索用存盘的改写结果，各组检索才一致。

    versions：版本规则，不传时读配置。开着时把题目的 as_of（没写就是 EVAL_AS_OF）当"今天"传给检索。"""
    versions = settings.version_rules if versions is None else versions
    cache = load_cache(private)
    emb = lambda: get_embedder(settings.embedding_model)
    rows = {}
    with connect() as conn:
        idx = build_index(conn, private)
        emb().encode(["warmup"])
        for it in items:
            q = it["question"]
            rw = cached_rewrite(q, cache, False) if use_rewrite else Rewrite(q)
            c0 = llm.call_count()
            tr = time.perf_counter()
            with collect() as rw_calls:
                if use_rewrite:
                    llm_variants.cache_clear()
                    rewrite(q)                     # 只计时；/ask 里这一步在检索前现场调
            t0 = time.perf_counter()
            as_of = item_as_of(it)
            hits = retrieve(conn, idx, emb, settings.embedding_model, q, settings.answer_k, mode,
                            use_rewrite, private, True, rw=rw, dedupe=dedupe, versions=versions, as_of=as_of).hits
            t1 = time.perf_counter()

            def more(queries, limit, q=q, rw=rw, hits=hits, as_of=as_of):
                return retrieve_more(conn, idx, emb, settings.embedding_model, q, rw, queries, private, True,
                                     exclude=hits, limit=limit, versions=versions, as_of=as_of)
            a = answer_verified(q, hits, more,
                                v1=settings.verify_v1 if v1 is None else v1,
                                v23=settings.verify_v23 if v23 is None else v23,
                                retry=settings.verify_retry if retry is None else retry,
                                short_retry=settings.verify_short_retry if short_retry is None else short_retry)
            t2 = time.perf_counter()
            rows[it["id"]] = {"question": q, "answer": a.text, "found": a.found, "warnings": a.warnings,
                              "error": a.error, "sources": a.sources,
                              "retrieved": [h.citation for h in hits], "as_of": it.get("as_of"),
                              "verify": a.verify,
                              # 模型看到但没引用的资料：评判"无依据断言"要用
                              "uncited_context": [{k: c.get(k) for k in ("citation", "doc_id", "validity",
                                                                         "version", "version_note", "text")}
                                                  for c in a.context if c["n"] not in a.cited],
                              "llm_calls": llm.call_count() - c0,
                              "usage_rewrite": rw_calls,
                              "latency": {"rewrite": round(t0 - tr, 2), "retrieve": round(t1 - t0, 2),
                                          "generate": round(t2 - t1, 2)}}
            print(f"  生成 {it['id']}  found={a.found}  {t2 - tr:.1f}s  调用 {rows[it['id']]['llm_calls']} 次")
    save_cache(cache, private)
    return rows


def judge_and_score(items: list[dict], rows: dict[str, dict]) -> tuple[dict, dict]:
    """请评判，再算每题分数和汇总。会把评判结果写回 rows。

    作答了的有证据题：引用、要点（insufficient 题加判缺的那几点）。12-12 起拒答和 none 题的回答也评判，
    只用来算无依据断言率（拒答时也可能给背景信息）；生成出错、没有正文的不评。"""
    for it in items:
        row = rows[it["id"]]
        row.pop("judge", None)
        row.pop("judge_error", None)
        if not row.get("error") and row["answer"].strip():
            answered = has_evidence(it) and row["found"]
            try:
                row["judge"] = judge(it["question"], row["answer"], row["sources"],
                                     it["answer_points"] if answered else [],
                                     missing=it.get("missing_point") if refuse_kind(it) == "insufficient" else None,
                                     uncited=row.get("uncited_context"))
            except LLMError as e:
                row["judge_error"] = str(e)
            print(f"  评判 {it['id']}")
    scores = {it["id"]: score_item(it, rows[it["id"]]) for it in items}
    lat0 = [rows[it["id"]]["latency"]["retrieve"] + rows[it["id"]]["latency"]["generate"] for it in items]
    lat = [x + rows[it["id"]]["latency"].get("rewrite", 0.0) for x, it in zip(lat0, items)]
    calls = [rows[it["id"]]["llm_calls"] for it in items if "llm_calls" in rows[it["id"]]]
    return scores, summarize(items, scores, lat, lat0, calls)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="dev")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--reviewed-only", action="store_true")
    ap.add_argument("--tag", default="", help="结果另存为 answer-<split>-<tag>.json：同一配置跑几次看生成波动时用")
    ap.add_argument("--private", action="store_true", help="全量索引 + 非公开题；结果和改写缓存写到 evals/private/")
    args = ap.parse_args()

    items = [i for i in load(args.split, args.private) if i["reviewed"] or not args.reviewed_only]
    out = results_dir(args.private) / f"answer-{args.split}{'-' + args.tag if args.tag else ''}.json"
    if args.judge_only:
        rows = json.loads(out.read_text(encoding="utf-8"))["rows"]
    else:
        rows = run_generation(items, private=args.private)

    scores, summary = judge_and_score(items, rows)

    print(f"\n{'题':<9}{'类型':<14}{'作答':>4}{'证据':>6}{'引用对/有引用':>12}{'无引用':>6}{'要点':>6}{'秒':>6}")
    for it in items:
        s, r = scores[it["id"]], rows[it["id"]]
        sec = sum(r["latency"].values())
        if refuse_kind(it) == "none":
            print(f"{it['id']:<9}{it['type']:<14}{'拒' if s['refused'] else '答!':>4}{'':>6}{'':>12}{'':>6}{'':>6}{sec:>6.1f}")
        elif s["refused"]:
            print(f"{it['id']:<9}{it['type']:<14}{'拒!':>4}{'':>6}{'':>12}{'':>6}{'0':>6}{sec:>6.1f}")
        elif s.get("judge_failed"):
            print(f"{it['id']:<9}{it['type']:<14}{'答':>4}{s['evidence_cited']:>6.2f}  评判失败，不计入{sec:>14.1f}")
        else:
            flag = "  编造缺失点!" if s.get("leaked") else ("  未说明缺失" if s.get("unstated") else "")
            print(f"{it['id']:<9}{it['type']:<14}{'答':>4}{s['evidence_cited']:>6.2f}"
                  f"{s['supported']:>7}/{s['claims']:<4}{s['uncited']:>6}{s['points']:>6.2f}{sec:>6.1f}{flag}")
    print()
    for k, v in summary.items():
        print(f"  {k:<20}{v if not isinstance(v, float) else round(v, 3)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "scores": scores, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n结果已写入 {out.relative_to(EVALS_DIR.parent)}（每句的评判理由在 rows.*.judge 里）")


if __name__ == "__main__":
    main()
