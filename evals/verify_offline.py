"""在存盘的回答上离线跑 Verifier 规则检查（V2），不调大模型。用来量误报率，再决定接不接进回答链路。

用法：
    uv run python -m evals.verify_offline dev            # evals/results/answer-dev.json
    uv run python -m evals.verify_offline dev --private  # evals/private/results/answer-dev.json

报告写到同一目录的 verify-<split>.json；每条报警要人工标 real / false_alarm。

--mutate：量检出率。每道作答题把回答里第一个要核对的精确值改掉（数字加 1、日期换一天、电话改一位），
看规则能不能报出来。改完的值碰巧也在所引原文里的题跳过。
"""
import argparse
import json
import re
from collections import Counter
from dataclasses import asdict

from app.verify import _present, _source_text, check, extract, split_sentences
from evals.common import results_dir


def mutate(answer: str, sources: list[dict]) -> tuple[str, str] | None:
    """把回答里第一个可改的精确值改掉，返回 (新回答, 改了什么)；没有可改的返回 None。

    改完的值如果在任何一条所引资料里也有（原文里 2025、2026 都有），规则本来就不该报，换下一个值。
    """
    srcs = [(extract(_source_text(s), strict=False), _source_text(s)) for s in sources]
    for sent in split_sentences(answer):
        for kind, raw, _val, _pos in extract(sent.raw, strict=True).checked:
            if kind in ("urls", "emails"):
                continue
            m = list(re.finditer(r"\d+", raw))
            if not m:
                continue
            last = m[-1]                                    # 改最后一组数字：日期改日、电话改末两位、金额改个位
            new_digits = str(int(last.group(0)) + 1).zfill(len(last.group(0)))
            if kind == "dates" and int(new_digits) > 28:
                new_digits = str(int(last.group(0)) - 1)
            new_raw = raw[:last.start()] + new_digits + raw[last.end():]
            if new_raw == raw or raw not in answer:
                continue
            new_vals = extract(new_raw, strict=True).checked
            if not new_vals or any(_present(kind, new_vals[0][2], v, t) for v, t in srcs):
                continue
            return answer.replace(raw, new_raw, 1), f"{raw} → {new_raw}"
    return None


def run_mutation(rows: dict) -> None:
    tried = caught = 0
    missed = []
    for qid, row in rows.items():
        if not row.get("found") or not row.get("answer"):
            continue
        if check(row["answer"], row.get("sources", [])):
            continue                                        # 原回答就有报警的不算
        mut = mutate(row["answer"], row.get("sources", []))
        if not mut:
            continue
        tried += 1
        if check(mut[0], row.get("sources", [])):
            caught += 1
        else:
            missed.append(f"{qid}: {mut[1]}")
    print(f"注入 {tried} 题，报出 {caught} 题（检出率 {caught / tried:.2f}）" if tried else "没有可注入的题")
    for m in missed:
        print("  漏报", m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--mutate", action="store_true", help="注入错误值，量检出率")
    args = ap.parse_args()

    out_dir = results_dir(args.private)
    data = json.loads((out_dir / f"answer-{args.split}.json").read_text())
    if args.mutate:
        run_mutation(data["rows"])
        return
    report, kinds = {}, Counter()
    n_answers = 0
    for qid, row in data["rows"].items():
        if not row.get("found") or not row.get("answer"):
            continue
        n_answers += 1
        issues = check(row["answer"], row.get("sources", []))
        if issues:
            report[qid] = [asdict(i) for i in issues]
            kinds.update(i.kind for i in issues)
    (out_dir / f"verify-{args.split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))

    print(f"作答 {n_answers} 题，有报警 {len(report)} 题，共 {sum(kinds.values())} 条：{dict(kinds)}")
    for qid, issues in report.items():
        for i in issues:
            print(f"- {qid} [{i['kind']}] {i['value']} — {i['detail']}\n    {i['sentence'][:120]}")


if __name__ == "__main__":
    main()
