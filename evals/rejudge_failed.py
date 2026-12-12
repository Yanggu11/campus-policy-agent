"""只重评已有结果里评判失败的题（推理用完 token 等），再重算每题分数和汇总，写回原文件。

用法：
  uv run python -m evals.rejudge_failed evals/private/results/answer-dev-verify.json [更多文件…] [--private]

回答不重新生成；其余题的评判结果不动。延迟、调用次数照原样汇总。
"""
import argparse
import json
from pathlib import Path

from app.llm import LLMError
from evals.common import load, refuse_kind
from evals.run_answer import judge, score_item, summarize


def rejudge(path: Path, items: dict[str, dict]) -> tuple[list[str], list[str], dict, dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows, fixed, still = d["rows"], [], []
    for q, row in rows.items():
        if not row.get("judge_error"):
            continue
        it = items[q]
        answered = row["found"] and (it["answerable"] or refuse_kind(it) == "insufficient")
        try:
            row["judge"] = judge(it["question"], row["answer"], row["sources"],
                                 it["answer_points"] if answered else [],
                                 missing=it.get("missing_point") if refuse_kind(it) == "insufficient" else None,
                                 uncited=row.get("uncited_context"))
            row.pop("judge_error")
            fixed.append(q)
        except LLMError as e:
            row["judge_error"] = str(e)
            still.append(q)
    its = [items[q] for q in rows]
    scores = {q: score_item(items[q], rows[q]) for q in rows}
    lat0 = [rows[q]["latency"]["retrieve"] + rows[q]["latency"]["generate"] for q in rows]
    lat = [x + rows[q]["latency"].get("rewrite", 0.0) for x, q in zip(lat0, rows)]
    calls = [rows[q]["llm_calls"] for q in rows if "llm_calls" in rows[q]]
    old = d["summary"]
    d["scores"], d["summary"] = scores, summarize(its, scores, lat, lat0 if "rewrite" in rows[next(iter(rows))]["latency"]
                                                  else None, calls)
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return fixed, still, old, d["summary"]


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


if __name__ == "__main__":
    main()
