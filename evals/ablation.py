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
from collections import Counter
from dataclasses import asdict, dataclass

from app.config import settings
from app.db import connect
from app.llm import collect, llm_summary, use_cache
from app.retrieval.bm25 import build_index
from evals.common import EVALS_DIR, current_profile, has_evidence, load, load_cache, refuse_kind, results_dir, save_cache
from evals import common, cost, runopts
from evals.run_answer import LATENCY_MODE_NOTES, judge_and_score, run_generation, usage_entries
from evals.run_retrieval import DIAG_K, K, evaluate, reusable, summarize_groups, summarize_rows


@dataclass(frozen=True)
class Config:
    key: str
    label: str
    mode: str
    rewrite: bool
    dedupe: bool
    kind: str = "chain"          # chain 递进；minus 从当前系统去掉一个；ref 参考行（不算 Δ，不跑回答层）；
                                 # verify 在当前系统上加 Verifier（Δ 相对当前系统，检索和当前系统相同）
    v1: bool = False             # Verifier V1：充分性判断 + 补检索
    v23: bool = False            # Verifier V2+V3：规则检查 + 定向重写
    retry: str = "all"           # 补检索策略（app.answer.RETRY_POLICIES），只在 v1 时有意义
    short: bool = False          # 补检索后第二次生成用短提示（SYSTEM_V1_SHORT）
    versions: bool = False       # 版本规则（docs/version-chain.md 第 8 节），as_of 取题目的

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
    # Verifier（docs/verifier-design.md 第 6 节）：检索第一轮和当前系统完全一样，只在回答层不同
    Config("verify-v1", "当前系统 + V1（充分性判断、补检索）", "hybrid", True, True, kind="verify", v1=True),
    Config("verify-v23", "当前系统 + V2/V3（规则检查、定向重写）", "hybrid", True, True, kind="verify", v23=True),
    Config("verify", "当前系统 + Verifier（V1 + V2/V3）", "hybrid", True, True, kind="verify", v1=True, v23=True),
    # 补检索策略对照（12-12）：三组用同一个 V1 提示，只是什么时候补检索不同
    Config("verify-none", "Verifier，只在 none 时补检索", "hybrid", True, True, kind="verify", v1=True, v23=True,
           retry="none"),
    Config("verify-key", "Verifier，none 补、partial 缺核心事项才补", "hybrid", True, True, kind="verify", v1=True,
           v23=True, retry="key"),
    # 第二次生成用短提示（12-12）：和 verify 只差这一点
    Config("verify-short", "Verifier，第二次生成用短提示", "hybrid", True, True, kind="verify", v1=True, v23=True,
           short=True),
    Config("verify-v1-short", "当前系统 + V1（第二次生成用短提示）", "hybrid", True, True, kind="verify", v1=True,
           short=True),
    # 版本规则（12-12）：和 verify-short 只差这一点；检索层也单独看（rewrite-v 对 rewrite）
    Config("rewrite-v", "当前检索 + 版本规则", "hybrid", True, True, kind="ref", versions=True),
    Config("verify-short-v", "当前系统 + 版本规则", "hybrid", True, True, kind="verify", v1=True, v23=True,
           short=True, versions=True),
]

RETRIEVAL_COLS = [("hit@1", "Hit@1"), ("hit@3", "Hit@3"), ("hit@6", "Hit@6"), ("recall@6", "Recall@6"), ("rr", "MRR")]
ANSWER_COLS = [("false_refusal_rate", "误拒率", True), ("miss_refusal_rate", "漏拒率", True),
               ("citation_precision", "引用正确率", False), ("point_coverage", "要点覆盖", False),
               ("ungrounded_claim_rate", "无依据断言率", True), ("latency_p95", "端到端 P95 秒", True),
               ("llm_calls_mean", "平均调用次数", True)]          # 第三项：越小越好


def answer_key(r: dict) -> tuple:
    """回答层的一组配置。不开 V1 时补检索策略和短提示不起作用，这几组算同一组，只跑一次。"""
    return (r["mode"], r["rewrite"], r["dedupe"], r["v1"], r["v23"], r["retry"] if r["v1"] else None,
            r["short"] and r["v1"], r["versions"])


def group_latency_mode(r: dict) -> str:
    """推断单组回答层的延迟口径（优先读 latency_mode，兼容未带该字段的历史消融结果）。"""
    a = r.get("answer") or {}
    mode = a.get("latency_mode")
    if mode in LATENCY_MODE_NOTES:
        return mode
    if a.get("generation_reused"):
        return "reused_history"
    if a.get("latency_valid") is False:
        return "gen_cache_hit"
    if r.get("rewrite") is False:
        return "no_rewrite_retrieve_generate"
    if a.get("latency_with_rewrite") is True:
        return "live_rewrite_end_to_end"
    return "disk_rewrite_retrieve_generate"


def answer_val(a: dict, k: str):
    """回答层汇总里的一项。命中生成缓存或复用历史回答（latency_valid=false）时延迟无效，表里显示 —。"""
    if "latency" in k and (a.get("latency_valid") is False or a.get("generation_reused")):
        return None
    return a.get(k)


def latency_note(results: list[dict]) -> str:
    """按组准确说明延迟口径：区分现场改写、存盘改写、主动关闭改写、生成缓存命中与复用历史回答。"""
    rows = [r for r in results if r.get("answer")]
    if not rows:
        return ""
    modes = [(r["label"], group_latency_mode(r)) for r in rows]
    unique_modes = list(dict.fromkeys(m for _, m in modes))
    if len(unique_modes) == 1:
        return f"延迟口径：{LATENCY_MODE_NOTES[unique_modes[0]]}。"
    grouped = [f"- {label}：{LATENCY_MODE_NOTES[m]}" for label, m in modes]
    return "延迟口径（混合配置，按组区分）：\n" + "\n".join(grouped) + "\n"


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
        base = prev if r["kind"] == "chain" else (full if r["kind"] in ("minus", "verify") else None)
        cells.append("" if base is None else delta(rs["hit@6"], base["retrieval"]["全部"]["hit@6"]))
        if with_answer:
            a = r.get("answer") or {}
            cells += [fmt(answer_val(a, k), 1 if k in ("latency_p95", "llm_calls_mean") else 2) for k, _, _ in ANSWER_COLS]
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


def extra_table(results: list[dict]) -> str:
    rows = [r for r in results if r.get("answer")]
    if not rows:
        return "（没跑回答层）"
    cols = [("latency_p50", "端到端 P50"), ("latency_mean", "端到端平均"), ("latency_no_rewrite_p95", "P95（不含改写）"),
            ("ungrounded_claim_rate_unanswerable", "应拒答题上的无依据断言率"),
            ("n_ungrounded_answers", "含无依据断言的回答数"), ("n_unstated_missing", "insufficient 未说明缺失")]
    lines = ["| 配置 | " + " | ".join(n for _, n in cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for r in rows:
        a = r["answer"]
        lines.append(f"| {r['label']} | " + " | ".join(
            str(a.get(k)) if k.startswith("n_") else fmt(answer_val(a, k), 1 if "latency" in k else 2) for k, _ in cols) + " |")
    lines.append("\n" + latency_note(results).strip() + "\n\n无依据断言：在模型拿到的全部资料里"
                 "都找不到依据的事实句，拒答时给的背景也算。")
    return "\n".join(lines)


STAGES = ["rewrite", "retrieve", "generate_1", "retrieve_more", "generate_2", "check", "rewrite_gen", "check_final"]


def stage_report(gen: dict[str, dict]) -> dict:
    """每个阶段：走了几题、平均 / 最慢秒数、平均输出 token 和推理 token（来自接口的 usage）。"""
    out = {}
    for name in STAGES:
        secs, comp, reas, prompt = [], [], [], []
        for r in gen.values():
            v = r.get("verify") or {}
            if name == "rewrite":
                t, calls = r["latency"].get("rewrite"), r.get("usage_rewrite") or []
            elif name == "retrieve":
                t, calls = r["latency"]["retrieve"], []
            else:
                key = "rewrite" if name == "rewrite_gen" else name
                t, calls = (v.get("timing") or {}).get(key), (v.get("usage") or {}).get(key) or []
            if t is None or (name != "retrieve" and name not in ("check", "check_final", "retrieve_more")
                             and not calls):
                continue
            secs.append(t)
            comp += [c["completion"] for c in calls if c.get("completion") is not None]
            reas += [c["reasoning"] for c in calls if c.get("reasoning") is not None]
            prompt += [c["prompt"] for c in calls if c.get("prompt") is not None]
        if secs:
            avg = lambda xs: round(sum(xs) / len(xs)) if xs else None
            out[name] = {"n": len(secs), "mean": round(sum(secs) / len(secs), 2), "max": max(secs),
                         "prompt": avg(prompt), "completion": avg(comp), "reasoning": avg(reas)}
    return out


def stage_table(results: list[dict]) -> str:
    rows = [r for r in results if (r.get("answer") or {}).get("stages")]
    if not rows:
        return "（没跑回答层）"
    names = {"rewrite": "改写", "retrieve": "检索", "generate_1": "首次生成", "retrieve_more": "补检索",
             "generate_2": "第二次生成", "check": "规则检查", "rewrite_gen": "定向重写", "check_final": "最终检查"}
    lines = ["| 配置 | 阶段 | 题数 | 平均秒 | 最慢秒 | 输入 token | 输出 token | 其中推理 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for k, v in r["answer"]["stages"].items():
            lines.append(f"| {r['label']} | {names[k]} | {v['n']} | {v['mean']} | {v['max']} | "
                         f"{v['prompt'] or '—'} | {v['completion'] or '—'} | {v['reasoning'] or '—'} |")
    return "\n".join(lines)


def verifier_report(items: list[dict], gen: dict[str, dict], ranks: dict[str, list]) -> dict:
    """Verifier 本身准不准、走了哪些分支（docs/verifier-design.md 第 6 节）。

    充分性的标注口径：证据都在前 6 条的有依据题应判 full；
    缺口题（证据不在前 6 条的有依据题、insufficient 题、none 题）应判 partial 或 none。
    """
    full_ok, full_n, gap_ok, gap_n, none_ok, none_n = 0, 0, 0, 0, 0, 0
    branch = Counter()
    for it in items:
        v = gen[it["id"]].get("verify") or {}
        if v.get("retrieval_retry"):
            branch["补检索"] += 1
        if v.get("used_retry"):
            branch["用了补检索后的回答"] += 1
        if v.get("sufficiency") == "partial" and v.get("missing_core"):
            branch["partial 且缺核心"] += 1
        if v.get("issues_first"):
            branch["规则检查报警"] += 1
        if v.get("rewritten"):
            branch["定向重写"] += 1
        if v.get("issues_left"):
            branch["重写后仍有问题"] += 1
        suff = v.get("sufficiency")
        if suff is None:
            continue
        rk = ranks.get(it["id"])
        if it["answerable"] and rk and all(x is not None for x in rk):
            full_n += 1
            full_ok += suff == "full"
        else:
            gap_n += 1
            gap_ok += suff in ("partial", "none")
        if not it["answerable"] and refuse_kind(it) == "none":
            none_n += 1
            none_ok += suff == "none"
    rate = lambda a, b: round(a / b, 3) if b else None
    return {"n": len(items), "branch": dict(branch),
            "full_rate": rate(full_ok, full_n), "full_n": full_n,
            "gap_detect_rate": rate(gap_ok, gap_n), "gap_n": gap_n,
            "none_rate": rate(none_ok, none_n), "none_n": none_n}


def verifier_table(results: list[dict]) -> str:
    rows = [(r["label"], (r.get("answer") or {}).get("verifier")) for r in results if r["kind"] == "verify"]
    rows = [(l, v) for l, v in rows if v]
    if not rows:
        return "（没跑回答层，或没有 Verifier 行）"
    names = ["补检索", "用了补检索后的回答", "partial 且缺核心", "规则检查报警", "定向重写", "重写后仍有问题"]
    lines = ["| 配置 | 证据在前 6 判 full | 缺口检出率 | none 题判 none | " + " | ".join(names) + " |",
             "|" + "---|" * (len(names) + 4)]
    for label, v in rows:
        lines.append(f"| {label} | {fmt(v['full_rate'])}（{v['full_n']}） | {fmt(v['gap_detect_rate'])}（{v['gap_n']}） | "
                     f"{fmt(v['none_rate'])}（{v['none_n']}） | " + " | ".join(str(v["branch"].get(n, 0)) for n in names) + " |")
    lines.append("\n门槛（设计第 4 节）：证据在前 6 判 full、缺口检出率任一项低于 0.80，就把充分性判断改成单独调用。"
                 "只开 V2/V3 的行没有充分性判断，前三列为空。")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="dev")
    ap.add_argument("--answer", action="store_true", help="对每组配置跑生成 + 评判（调大模型，慢）")
    ap.add_argument("--reviewed-only", action="store_true", help="只算本人核对过的题（对外报告时用）")
    ap.add_argument("--only", help="逗号分隔的配置名，只跑这几组：" + ",".join(c.key for c in CONFIGS))
    ap.add_argument("--engine", choices=["legacy", "graph", "agent"],
                    help="显式指定编排引擎（覆盖 AGENT_ENGINE；需要对照历史 legacy 基线时可传 --engine legacy）")
    ap.add_argument("--private", action="store_true", help="全量索引 + 非公开题；结果和改写缓存写到 evals/private/")
    runopts.add_args(ap, answer=True)
    args = ap.parse_args()
    runopts.apply(args)
    if args.engine:
        settings.agent_engine = args.engine

    if args.only:
        wanted = [k.strip() for k in args.only.split(",") if k.strip()]
        known = {c.key for c in CONFIGS}
        unknown = [k for k in wanted if k not in known]
        if unknown:
            raise SystemExit(f"未知的消融配置名：{unknown}（可选：{','.join(c.key for c in CONFIGS)}）")
        configs = [c for c in CONFIGS if c.key in wanted]
    else:
        configs = list(CONFIGS)
    if not configs:
        raise SystemExit("没有选中的消融配置")

    items = runopts.select([i for i in load(args.split, args.private) if i["reviewed"] or not args.reviewed_only],
                           args, args.split)
    if not items:
        raise SystemExit("没有符合筛选条件的题目")
    runopts.validate_unique_items(items)
    answerable = [i for i in items if has_evidence(i)]          # 有依据的题 + insufficient 题
    if not answerable:
        raise SystemExit("没有含参考证据的题目，无法计算检索消融指标")

    # 规划本次消融整组输出路径；通过预算确认后使用原子独占占位，保证并发交错时整组编号一致且互不覆盖
    out_dir = results_dir(args.private)
    suf = f"{'-reviewed' if args.reviewed_only else ''}{runopts.suffix(args)}"
    stem = f"ablation-{args.split}{'-answer' if args.answer else ''}{suf}"
    planned_paths = {
        "md": out_dir / f"{stem}.md",
        "json": out_dir / f"{stem}.json",
    }
    if args.answer:
        seen_ak: set[tuple] = set()
        for c in configs:
            if c.reference:
                continue
            ak = answer_key(asdict(c))
            if ak not in seen_ak:
                seen_ak.add(ak)
                if c.kind == "verify" or c.key == "rewrite":
                    planned_paths[f"group:{c.key}"] = out_dir / f"answer-{args.split}-{c.key}{suf}.json"

    cache = load_cache(args.private)
    use_rw = any(c.rewrite for c in configs)
    missing = [i["id"] for i in answerable if not reusable(i["question"], cache)] if use_rw else []
    if missing:
        print(f"注意：{len(missing)} 道题还没有存盘的改写结果，这次会调大模型补上（{missing[:5]}…）")

    # 先估算整次运行的费用，超预算先确认；确认之前不发任何请求（检索阶段补改写也要花钱）
    groups = {answer_key(asdict(c)): c.rewrite for c in configs if not c.reference}
    n_ans = len(items) * len(groups) if args.answer else 0
    if not use_rw:
        n_rw = 0
    elif args.answer and args.timing:      # 检索阶段补缺的有依据题，回答层每组每题现场计时一次（缺的题直接用计时那次）
        n_rw = runopts.rewrite_misses(answerable, cache) + len(items) * sum(groups.values())
    else:                                  # 只补缓存里缺的题；回答层还要补应拒答题的改写
        n_rw = runopts.rewrite_misses(items if args.answer else answerable, cache)
    est = cost.estimate({"rewrite": n_rw, "answer": n_ans, "judge": n_ans})
    if est["total"]:
        print((f"回答层 {len(groups)} 组 × {len(items)} 题。" if args.answer else "") + cost.format_estimate(est))
        runopts.confirm_budget(est["total"], args)

    roles = runopts.cache_roles(args)
    prof_name = current_profile()[0]
    rw_disk_mode = "legacy" if prof_name == common.LEGACY else "current"
    subset_meta = {
        "split": args.split,
        "reviewed_only": bool(args.reviewed_only),
        "quick": bool(args.quick),
        "private": bool(args.private),
        "n_items": len(items),
        "n_answerable_items": len(answerable),
        "only": [c.key for c in configs] if args.only else None,
    }

    results = []
    ranks_now: dict[bool, dict[str, list]] = {}   # 当前系统第一轮检索每题各证据组的名次（按版本规则开关分）：量充分性判断准不准要用
    all_rows: list[dict] = []
    with runopts.reserve_outputs(planned_paths) as reserved:
        output_paths = reserved.paths
        with connect() as conn, collect() as retrieval_calls:
            idx = build_index(conn, args.private)
            for c in configs:
                rows = evaluate(conn, idx, answerable, cache, c.mode, c.rewrite, dedupe=c.dedupe, private=args.private,
                                versions=c.versions)
                if (c.mode, c.rewrite, c.dedupe) == ("hybrid", True, True):   # 当前系统的第一轮检索
                    ranks_now[c.versions] = {x["id"]: x["ranks"] for x in rows}
                ret_cfg = runopts.effective_retrieval_config(
                    mode=c.mode, k=K, diag_k=DIAG_K, use_rewrite=c.rewrite,
                    dedupe=c.dedupe, versions=c.versions, include_private=args.private,
                )
                eff_cfg: dict = {
                    "scope": "retrieval_and_answer" if (args.answer and not c.reference) else "retrieval_only",
                    "version_rules": bool(c.versions),
                    "retrieval": ret_cfg,
                    "llm": {"rewrite": llm_summary()["rewrite"] if c.rewrite else None},
                    "cache": {
                        "rewrite_disk_cache": rw_disk_mode if c.rewrite else "disabled",
                        "rewrite_profile": prof_name if c.rewrite else None,
                    },
                    "subset": subset_meta,
                }
                results.append({**asdict(c), "reference": c.reference, "effective_config": eff_cfg,
                                "retrieval": summarize_rows(rows),
                                "groups": summarize_groups(rows),
                                "misses": [r["id"] for r in rows if r["hit@6"] < 1]})
                print(f"  检索 {c.key:<8} Hit@6 {results[-1]['retrieval']['全部']['hit@6']:.2f}")
        if use_rw and common.REWRITE_PROFILE != common.LEGACY:
            save_cache(cache, args.private)

        if args.answer:
            done: dict[tuple, dict] = {}       # 「当前系统 − 改写」和递进链的「+ 去重」是同一组配置，不重复跑
            judge_cfg = runopts.effective_judge_config(cache_roles_used=roles, include_private=args.private)
            with use_cache(runopts.LLM_CACHE_DIR, roles):
                for r in results:
                    if r["reference"]:
                        continue
                    key = answer_key(r)
                    gen_cfg = runopts.effective_generation_config(
                        engine=settings.agent_engine,
                        mode=key[0],
                        k=settings.answer_k,
                        use_rewrite=key[1],
                        dedupe=key[2],
                        versions=r["versions"],
                        v1=key[3],
                        v23=key[4],
                        retry=r["retry"],
                        short_retry=r["short"],
                        condition_align=settings.verify_condition_align,
                        function_calling=settings.agent_function_calling,
                        include_private=args.private,
                        cache_roles_used=roles,
                        rewrite_cache_mode=args.rewrite_cache,
                        timing=args.timing,
                    )
                    r["effective_config"] = {
                        "scope": "retrieval_and_answer",
                        "retrieval_stage": r["effective_config"]["retrieval"],
                        "generation": gen_cfg,
                        "judge": judge_cfg,
                        "subset": subset_meta,
                    }
                    if key not in done:
                        print(f"\n回答层：{r['label']}")
                        gen = run_generation(items, *key[:3], private=args.private, v1=key[3], v23=key[4],
                                             retry=r["retry"], short_retry=r["short"], versions=r["versions"],
                                             timing=args.timing, engine=settings.agent_engine)
                        scores, summary = judge_and_score(items, gen, use_rewrite=bool(key[1]))
                        summary["engine"] = gen_cfg["engine"]
                        summary["version_rules"] = gen_cfg["version_rules"]
                        summary["condition_align"] = gen_cfg["condition_align"]
                        summary["function_calling"] = gen_cfg["function_calling"]
                        summary["generation_config"] = gen_cfg
                        summary["judge_config"] = judge_cfg
                        summary["subset"] = subset_meta
                        all_rows += gen.values()
                        done[key] = summary | {"verifier": verifier_report(items, gen, ranks_now.get(key[-1], {})) if (key[3] or key[4]) else None,
                                               "stages": stage_report(gen)}
                        group_key = f"group:{r['key']}"
                        if group_key in output_paths:
                            reserved.write_text(
                                group_key,
                                json.dumps({"summary": summary, "scores": scores, "rows": gen}, ensure_ascii=False, indent=1),
                            )
                    r["answer"] = done[key]
        if retrieval_calls or all_rows:
            total = cost.report(list(retrieval_calls) + usage_entries(all_rows))
            print("\n整次消融的费用（含检索阶段补的改写）：\n" + cost.format_report(total))
            print("  " + cost.format_estimate(est))

        n_ans, n_unans = sum(i["answerable"] for i in items), sum(not i["answerable"] for i in items)
        n_ins = sum(i.get("refuse_kind") == "insufficient" for i in items)
        llm_line = "模型：" + "；".join(f"{cost.ROLE_NAMES[k]} {v.get('provider')}/{v.get('model')}（思考 {v.get('thinking')}）"
                                        for k, v in llm_summary().items())
        title = (f"# 消融实验（{args.split}，{len(items)} 题：有依据 {n_ans}、应拒答 {n_unans}"
                 f"{f'（其中只有部分依据 {n_ins}）' if n_ins else ''}"
                 f"{'，全量索引' if args.private else '，只用公开文档'}"
                 f"{'，只含本人核对过的题' if args.reviewed_only else ''}）")
        md = "\n\n".join([
            title,
            llm_line,
            "递进行：每行比上一行多一个模块，Δ 相对上一行。「当前系统 − X」行：Δ 相对当前系统。检索取前 6 条（和 /ask 一致）。"
            + (("\n\n" + latency_note(results).strip()) if args.answer else ""),
            markdown_table(results, args.answer),
            "## 各题型 Hit@6",
            by_type_table(results),
            "## 分组 Hit@6（exact 标签、公开 / 非公开）",
            group_table(results),
            "## 延迟和编造（回答层补充）",
            extra_table(results),
            "## 各阶段耗时和 token（每题平均，只算走了这一阶段的题）",
            stage_table(results),
            "## Verifier 分支和充分性判断",
            verifier_table(results),
            "## 每组没进前 6 的题",
            "\n".join(f"- {r['label']}：{', '.join(r['misses']) or '无'}" for r in results),
        ]) + "\n"
        print("\n" + md)
        md_out = reserved.write_text("md", md)
        json_out = reserved.write_text("json", json.dumps(results, ensure_ascii=False, indent=1))
    print(f"结果已写入 {runopts.display_rel(md_out, EVALS_DIR.parent)} 和 {runopts.display_rel(json_out, EVALS_DIR.parent)}")


if __name__ == "__main__":
    main()
