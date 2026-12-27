"""费用统计：按 evals/pricing.json（两家官方价格，带来源和核对日期）把每次调用的用量折成钱。

- entry_cost：一次调用的费用。命中本地调用缓存的（cached）没有真的调用，费用记 0，另算"省下的钱"。
- report：按环节（改写 / 生成 / 评判）汇总真实调用、本地缓存命中、已知用量、真实零用量、未知用量与费用完整性。
- estimate：运行前按 baseline_per_item（历史每题平均用量）估算，不算本地缓存命中，仅为历史均值预估、不构成费用上限。
12-13 以前的用量记录没有 provider 字段，一律按 DeepSeek deepseek-v4-flash 算。
"""
import json
from pathlib import Path

from app.llm import ROLES, is_peak, role_config

PRICING = json.loads((Path(__file__).parent / "pricing.json").read_text(encoding="utf-8"))
ROLE_NAMES = {"rewrite": "查询改写", "answer": "回答生成", "judge": "评判"}


def unit_price(provider: str, model: str | None, prompt: int, peak: bool) -> dict:
    """每百万 token 的价格 {miss, hit, output}。模型不在表里时用该供应商表里的第一个模型（会在报告里提示）。"""
    models = PRICING[provider]["models"]
    m = models.get(model) or next(iter(models.values()))
    if "same_as" in m:
        m = models[m["same_as"]]
    if "tiers" in m:
        return next((t for t in m["tiers"] if prompt <= t["max_prompt"]), m["tiers"][-1])
    return m["peak" if peak else "offpeak"]


def has_known_usage(e: dict) -> bool:
    """该调用记录是否包含可用于计费的明确 token 用量（区分显式 0 用量与缺失/None 的未知用量）。"""
    p, c = e.get("prompt"), e.get("completion")
    return (
        isinstance(p, (int, float)) and not isinstance(p, bool) and p >= 0
        and isinstance(c, (int, float)) and not isinstance(c, bool) and c >= 0
        and e.get("provider", "deepseek") in PRICING
    )


def raw_cost(e: dict) -> float:
    """按用量算的费用，不管是不是命中本地缓存。用量未知（如超时未返回 usage）的返回 0.0，由 report 另标未知次数。"""
    if not has_known_usage(e):
        return 0.0
    prompt, hit, out = e["prompt"], e.get("cache_hit") or 0, e["completion"]
    p = unit_price(e.get("provider", "deepseek"), e.get("request_model", "deepseek-v4-flash"), prompt, bool(e.get("peak")))
    return (hit * p["hit"] + (prompt - hit) * p["miss"] + out * p["output"]) / 1e6


def entry_cost(e: dict) -> float:
    return 0.0 if e.get("cached") else raw_cost(e)


def report(entries: list[dict]) -> dict:
    """按环节汇总。
    - calls：真实发出请求次数；cached：命中本地缓存未发出请求次数；
    - known_usage_calls：返回明确用量的真实请求（含截断/格式错误/重试中已返回用量的调用与真实零用量）；
    - zero_usage_calls：明确返回 prompt=0 且 completion=0 的真实请求；
    - unknown_usage_calls：未返回有效用量或未知定价的真实请求（如 ReadTimeout）；
    - known_cost / cost：已知用量的费用小计；cost_complete：是否无未知用量请求。"""
    out = {}
    for role in ROLES:
        es = [e for e in entries if e.get("role", "answer") == role]
        if not es:
            continue
        real = [e for e in es if not e.get("cached")]
        known = [e for e in real if has_known_usage(e)]
        unknown = [e for e in real if not has_known_usage(e)]
        zero = [e for e in known if e["prompt"] == 0 and e["completion"] == 0]
        s = lambda k, xs=known: sum(e.get(k) or 0 for e in xs)
        known_cost = round(sum(entry_cost(e) for e in known), 4)
        out[role] = {
            "calls": len(real),
            "cached": len(es) - len(real),
            "failed": sum("error" in e for e in real),
            "known_usage_calls": len(known),
            "zero_usage_calls": len(zero),
            "unknown_usage_calls": len(unknown),
            "prompt": s("prompt"),
            "cache_hit": s("cache_hit"),
            "completion": s("completion"),
            "reasoning": s("reasoning"),
            "peak_calls": sum(bool(e.get("peak")) for e in real),
            "cost": known_cost,
            "known_cost": known_cost,
            "cost_complete": len(unknown) == 0,
            "saved": round(sum(raw_cost(e) for e in es if e.get("cached") and has_known_usage(e)), 4),
            "providers": sorted({f"{e.get('provider', 'deepseek')}/{e.get('request_model', '?')}" for e in es}),
            "served_models": sorted({e["model"] for e in es if e.get("model")}),
        }
    tot_calls = sum(v["calls"] for v in out.values())
    tot_cached = sum(v["cached"] for v in out.values())
    tot_known = sum(v["known_usage_calls"] for v in out.values())
    tot_zero = sum(v["zero_usage_calls"] for v in out.values())
    tot_unknown = sum(v["unknown_usage_calls"] for v in out.values())
    tot_cost = round(sum(v["known_cost"] for v in out.values()), 4)
    tot_saved = round(sum(v["saved"] for v in out.values()), 4)
    out["total"] = {
        "calls": tot_calls,
        "cached": tot_cached,
        "known_usage_calls": tot_known,
        "zero_usage_calls": tot_zero,
        "unknown_usage_calls": tot_unknown,
        "cost": tot_cost,
        "known_cost": tot_cost,
        "cost_complete": tot_unknown == 0,
        "saved": tot_saved,
    }
    return out


def estimate(items: dict[str, float], *, calls_per_item: dict[str, float] | None = None) -> dict:
    """运行前按历史平均用量估算（非费用上限）：items = {环节: 这个环节要走几题}。
    改写传真正会调用的题数（--timing 或正式单轮 C 时每题一次，否则只有缓存里缺的题），生成、评判传题数 × 组数。
    calls_per_item：可选覆盖某环节每题平均调用次数（如单轮 A 纯向量直答固定为 1.0）。
    用当前配置的供应商和此刻是不是高峰时段定价。"""
    base = PRICING["baseline_per_item"]
    out = {}
    for role, n in items.items():
        if not n:
            continue
        cfg, b = role_config(role), base[role]
        per_item = calls_per_item[role] if (calls_per_item and role in calls_per_item) else b["calls"]
        calls = n * per_item
        # 按单次调用定价再乘次数：千问按单次请求的输入长度分档，不能把所有调用的输入加在一起去套档位
        one = {"provider": cfg.provider, "request_model": cfg.model, "peak": is_peak(cfg.provider),
               "prompt": b["prompt"], "cache_hit": b["prompt"] * b["cache_ratio"], "completion": b["completion"]}
        out[role] = {"calls": round(calls, 1), "cost": round(raw_cost(one) * calls, 4),
                     "provider": f"{cfg.provider}/{cfg.model}", "peak": one["peak"]}
    out["total"] = round(sum(v["cost"] for v in out.values()), 4)
    return out


def format_estimate(est: dict) -> str:
    parts = [f"{ROLE_NAMES[r]} {v['provider']} 约 {v['calls']:g} 次 ≈ {v['cost']:.3f} 元"
             + ("（DeepSeek 高峰时段，价格翻倍）" if v["peak"] else "")
             for r, v in est.items() if r != "total"]
    return "按历史平均用量预计费用（非费用上限，不算本地缓存命中）：" + "；".join(parts) + f"。合计 ≈ {est['total']:.3f} 元"


def format_total_line(rep: dict) -> str:
    """总计费用一行摘要（供终端报告与多轮评测报告共用，保持口径一致并兼容历史结构）。"""
    tot = rep.get("total") or {}
    unknown = int(tot.get("unknown_usage_calls") or 0)
    complete = tot.get("cost_complete", unknown == 0)
    known_cost = float(tot.get("known_cost", tot.get("cost", 0.0)) or 0.0)
    saved = float(tot.get("saved", 0.0) or 0.0)
    zero = int(tot.get("zero_usage_calls") or 0)
    zero_note = f"（含真实零用量 {zero} 次）" if zero else ""
    if not complete or unknown > 0:
        return (f"已知费用小计 {known_cost:.4f} 元{zero_note}"
                f"（总费用不完整：另有 {unknown} 次真实请求用量未知）；本地缓存省下 {saved:.4f} 元")
    return f"合计 {known_cost:.4f} 元{zero_note}；本地缓存省下 {saved:.4f} 元"


def format_report(rep: dict) -> str:
    lines = [f"  {'环节':<8}{'调用':>6}{'缓存命中':>8}{'输入':>9}{'其中命中':>9}{'输出':>9}{'其中推理':>9}{'费用(元)':>10}{'省下(元)':>10}  模型"]
    for r in ROLES:
        if r in rep:
            v = rep[r]
            unknown = int(v.get("unknown_usage_calls") or 0)
            zero = int(v.get("zero_usage_calls") or 0)
            known_cost = float(v.get("known_cost", v.get("cost", 0.0)) or 0.0)
            cost_cell = f"{known_cost:.4f}*" if unknown else f"{known_cost:.4f}"
            lines.append(
                f"  {ROLE_NAMES[r]:<8}{v['calls']:>6}{v['cached']:>8}{v['prompt']:>9}{v['cache_hit']:>9}"
                f"{v['completion']:>9}{v['reasoning']:>9}{cost_cell:>10}{v['saved']:>10.4f}  "
                f"{', '.join(v['providers'])}；接口返回 {', '.join(v['served_models']) or '—'}"
                + (f"；高峰时段 {v['peak_calls']} 次" if v["peak_calls"] else "")
                + (f"；失败 {v['failed']} 次" if v["failed"] else "")
                + (f"；真实零用量 {zero} 次" if zero else "")
                + (f"；用量未知 {unknown} 次（小计不完整）" if unknown else "")
            )
    lines.append("  " + format_total_line(rep))
    return "\n".join(lines)


def audit_usage_entries(entries_by_item: dict[str, list[dict]]) -> tuple[dict[str, dict], dict]:
    """按题和按批次机械核查真实模型调用的返回模型名与用量完整性。

    检查项（仅针对真实发出的调用，跳过本地缓存命中；不擅自判答案错误，也不擅自认可异名别名）：
    - model_mismatch：接口返回 model 非空且与 request_model 不完全一致；
    - missing_served_model：接口未返回 model（None 或空串，常见于超时/异常或非标准返回）；
    - unknown_usage：缺少可用于计费的明确 prompt/completion 用量或供应商不在定价表中。
    """
    per_item: dict[str, dict] = {}
    all_issues: list[dict] = []
    affected_items: list[str] = []
    tot_real = 0
    tot_mm = 0
    tot_ms = 0
    tot_uu = 0

    for item_id, entries in entries_by_item.items():
        real = [e for e in entries if not e.get("cached")]
        item_issues: list[dict] = []
        n_mm = 0
        n_ms = 0
        n_uu = 0
        for idx, e in enumerate(real, 1):
            role = e.get("role", "answer")
            req_model = e.get("request_model")
            raw_served = e.get("model")
            served_model = raw_served.strip() if isinstance(raw_served, str) and raw_served.strip() else None
            err = e.get("error")
            if served_model is None:
                n_ms += 1
                item_issues.append({
                    "item_id": item_id,
                    "role": role,
                    "call_index": idx,
                    "kind": "missing_served_model",
                    "request_model": req_model,
                    "served_model": None,
                    "error": err,
                })
            elif isinstance(req_model, str) and req_model and served_model != req_model:
                n_mm += 1
                item_issues.append({
                    "item_id": item_id,
                    "role": role,
                    "call_index": idx,
                    "kind": "model_mismatch",
                    "request_model": req_model,
                    "served_model": served_model,
                    "error": err,
                })
            if not has_known_usage(e):
                n_uu += 1
                item_issues.append({
                    "item_id": item_id,
                    "role": role,
                    "call_index": idx,
                    "kind": "unknown_usage",
                    "request_model": req_model,
                    "served_model": served_model,
                    "error": err,
                })
        tot_real += len(real)
        tot_mm += n_mm
        tot_ms += n_ms
        tot_uu += n_uu
        if item_issues:
            affected_items.append(item_id)
            all_issues.extend(item_issues)
        per_item[item_id] = {
            "status": "needs_review" if item_issues else "ok",
            "needs_review": bool(item_issues),
            "real_calls": len(real),
            "model_mismatch_calls": n_mm,
            "missing_served_model_calls": n_ms,
            "unknown_usage_calls": n_uu,
            "issues": item_issues,
        }

    batch = {
        "status": "needs_review" if all_issues else "ok",
        "needs_review": bool(all_issues),
        "total_real_calls": tot_real,
        "model_mismatch_calls": tot_mm,
        "missing_served_model_calls": tot_ms,
        "unknown_usage_calls": tot_uu,
        "affected_item_ids": affected_items,
        "issues": all_issues,
    }
    return per_item, batch


def format_audit(audit: dict) -> str:
    """格式化模型返回名与用量核查摘要（供终端输出与报告使用）。"""
    if not audit.get("needs_review"):
        return f"模型与用量复核：通过（共核对 {audit.get('total_real_calls', 0)} 次真实调用，请求与返回模型一致且用量完整）"
    parts = []
    if audit.get("model_mismatch_calls"):
        parts.append(f"返回模型不一致 {audit['model_mismatch_calls']} 次")
    if audit.get("missing_served_model_calls"):
        parts.append(f"返回模型名缺失 {audit['missing_served_model_calls']} 次")
    if audit.get("unknown_usage_calls"):
        parts.append(f"用量未知 {audit['unknown_usage_calls']} 次")
    affected = ", ".join(audit.get("affected_item_ids") or [])
    lines = [f"模型与用量复核：待核（{'；'.join(parts)}；涉及题目：{affected or '—'}）"]
    for issue in (audit.get("issues") or [])[:20]:
        iid = issue.get("item_id", "?")
        role_name = ROLE_NAMES.get(issue.get("role", ""), issue.get("role", "?"))
        cidx = issue.get("call_index", "?")
        kind = issue.get("kind")
        req = issue.get("request_model") or "—"
        srv = issue.get("served_model") or "—"
        err = f"（错误：{issue['error']}）" if issue.get("error") else ""
        if kind == "model_mismatch":
            lines.append(f"  - {iid} [{role_name}#{cidx}] 返回模型不一致：请求 {req}，接口返回 {srv}{err}")
        elif kind == "missing_served_model":
            lines.append(f"  - {iid} [{role_name}#{cidx}] 接口未返回模型名（请求 {req}）{err}")
        elif kind == "unknown_usage":
            lines.append(f"  - {iid} [{role_name}#{cidx}] 用量未知（请求 {req}，接口返回 {srv}）{err}")
    extra = len(audit.get("issues") or []) - 20
    if extra > 0:
        lines.append(f"  - 其余 {extra} 条待核项见结果 JSON 的 summary.model_usage_audit.issues")
    return "\n".join(lines)
