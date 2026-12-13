"""只重评已有结果里评判失败的题（推理用完 token 等），再重算每题分数和汇总，写回原文件。

用法：
  uv run python -m evals.rejudge_failed evals/private/results/answer-dev-verify.json [更多文件…] [--private]

回答不重新生成；其余题的评判结果不动。延迟、调用次数照原样汇总。
12-13 起保护原记录：
- 补评沿用原文件记录的评判配置（summary.llm.judge 的供应商、模型、思考模式），不跟当前 .env 走；
  12-13 以前的文件没有记录，按当时的 DeepSeek deepseek-v4-flash（默认思考）补评，会提示一句。
- 原汇总里的模型、费用、缓存命中、预估、计时口径等字段原样保留，只更新和评判有关的指标。
- 补评的用量单列：每题 usage_rejudge，汇总 summary.rejudge（日期、题目、评判配置、费用），不混进原来的 summary.cost。
"""
import argparse
import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from app.config import settings
from app.llm import LLMError, collect, role_config
from evals import cost
from evals.common import load, refuse_kind
from evals.run_answer import judge, score_item, summarize

LEGACY_JUDGE = {"provider": "deepseek", "model": "deepseek-v4-flash", "thinking": "default"}


@contextmanager
def judge_config(recorded: dict | None):
    """临时把评判环节设成原文件记录的配置，结束后恢复。"""
    cfg = recorded or LEGACY_JUDGE
    keys = {"judge_provider": cfg["provider"], "judge_model": cfg["model"], "judge_thinking": cfg["thinking"]}
    old = {k: getattr(settings, k) for k in keys}
    for k, v in keys.items():
        setattr(settings, k, v)
    try:
        yield role_config("judge")
    finally:
        for k, v in old.items():
            setattr(settings, k, v)


def rejudge(path: Path, items: dict[str, dict]) -> tuple[list[str], list[str], dict, dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows, fixed, still, usage = d["rows"], [], [], []
    old = dict(d["summary"])
    recorded = (old.get("llm") or {}).get("judge")
    if not recorded:
        print(f"  {path.name} 没有记录评判配置（12-13 以前的结果），按 {LEGACY_JUDGE} 补评")
    with judge_config(recorded) as cfg:
        for q, row in rows.items():
            if not row.get("judge_error"):
                continue
            it = items[q]
            answered = row["found"] and (it["answerable"] or refuse_kind(it) == "insufficient")
            private = it.get("private", False) or any(s.get("access") != "public"
                                                      for s in row["sources"] + (row.get("uncited_context") or []))
            with collect() as calls:
                try:
                    row["judge"] = judge(it["question"], row["answer"], row["sources"],
                                         it["answer_points"] if answered else [],
                                         missing=it.get("missing_point") if refuse_kind(it) == "insufficient" else None,
                                         uncited=row.get("uncited_context"), private=private)
                    row.pop("judge_error")
                    fixed.append(q)
                except LLMError as e:
                    row["judge_error"] = str(e)
                    still.append(q)
            row["usage_rejudge"] = row.get("usage_rejudge", []) + calls      # 原来的 usage_judge 不动
            usage += calls
    its = [items[q] for q in rows]
    scores = {q: score_item(items[q], rows[q]) for q in rows}
    lat0 = [rows[q]["latency"]["retrieve"] + rows[q]["latency"]["generate"] for q in rows]
    lat = [x + rows[q]["latency"].get("rewrite", 0.0) for x, q in zip(lat0, rows)]
    calls = [rows[q]["llm_calls"] for q in rows if "llm_calls" in rows[q]]
    new = summarize(its, scores, lat, lat0, calls)
    summary = dict(old)
    summary |= {k: v for k, v in new.items() if "latency" not in k}      # 延迟和补评无关，保留原值
    if fixed or still:
        summary["rejudge"] = old.get("rejudge", []) + [{
            "date": date.today().isoformat(), "fixed": fixed, "still_failed": still,
            "judge": cfg.public(), "cost": cost.report(usage)}]
    d["scores"], d["summary"] = scores, summary
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return fixed, still, old, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    items = {i["id"]: i for i in load(args.split, args.private)}
    keys = ["false_refusal_rate", "miss_refusal_rate", "citation_precision", "point_coverage",
            "ungrounded_claim_rate", "n_judge_failed"]
    for f in args.files:
        fixed, still, old, new = rejudge(Path(f), items)
        print(f"{f}：补评 {fixed}，仍失败 {still}")
        for k in keys:
            if old.get(k) != new.get(k):
                print(f"  {k}: {old.get(k)} → {new.get(k)}")
        if new.get("rejudge") and (fixed or still):
            print("  补评费用（单列，不计入原 summary.cost）：\n" + cost.format_report(new["rejudge"][-1]["cost"]))


if __name__ == "__main__":
    main()
