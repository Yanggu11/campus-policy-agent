"""费用统计：按 evals/pricing.json（两家官方价格，带来源和核对日期）把每次调用的用量折成钱。

- entry_cost：一次调用的费用。命中本地调用缓存的（cached）没有真的调用，费用记 0，另算"省下的钱"。
- report：按环节（改写 / 生成 / 评判）汇总调用次数、本地缓存命中、token、费用。
- estimate：运行前按 baseline_per_item（历史每题平均用量）估算，不算本地缓存命中，是上限。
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


def raw_cost(e: dict) -> float:
    """按用量算的费用，不管是不是命中本地缓存。用量缺失（调用失败）的记 0。"""
    if e.get("prompt") is None:
        return 0.0
    prompt, hit, out = e["prompt"], e.get("cache_hit") or 0, e.get("completion") or 0
    p = unit_price(e.get("provider", "deepseek"), e.get("request_model", "deepseek-v4-flash"), prompt, bool(e.get("peak")))
    return (hit * p["hit"] + (prompt - hit) * p["miss"] + out * p["output"]) / 1e6


def entry_cost(e: dict) -> float:
    return 0.0 if e.get("cached") else raw_cost(e)


def report(entries: list[dict]) -> dict:
    """按环节汇总。calls 是真实调用次数，cached 是命中本地缓存、没有调用的次数。"""
    out = {}
    for role in ROLES:
        es = [e for e in entries if e.get("role", "answer") == role]
        if not es:
            continue
        real = [e for e in es if not e.get("cached")]
        s = lambda k, xs=real: sum(e.get(k) or 0 for e in xs)
        out[role] = {"calls": len(real), "cached": len(es) - len(real), "failed": sum("error" in e for e in real),
                     "prompt": s("prompt"), "cache_hit": s("cache_hit"), "completion": s("completion"),
                     "reasoning": s("reasoning"), "peak_calls": sum(bool(e.get("peak")) for e in real),
                     "cost": round(sum(entry_cost(e) for e in es), 4),
                     "saved": round(sum(raw_cost(e) for e in es if e.get("cached")), 4),
                     "providers": sorted({f"{e.get('provider', 'deepseek')}/{e.get('request_model', '?')}" for e in es}),
                     "served_models": sorted({e["model"] for e in es if e.get("model")})}
    out["total"] = {"cost": round(sum(v["cost"] for v in out.values()), 4),
                    "saved": round(sum(v["saved"] for v in out.values()), 4)}
    return out


def estimate(items: dict[str, float]) -> dict:
    """运行前估算（上限，历史均值，只用来预估）：items = {环节: 这个环节要走几题}。
    改写传真正会调用的题数（--timing 时每题一次，否则只有缓存里缺的题），生成、评判传题数 × 组数。
    用当前配置的供应商和此刻是不是高峰时段定价。"""
    base = PRICING["baseline_per_item"]
    out = {}
    for role, n in items.items():
        if not n:
            continue
        cfg, b = role_config(role), base[role]
        calls = n * b["calls"]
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
    return "预计费用（上限，不算本地缓存命中）：" + "；".join(parts) + f"。合计 ≈ {est['total']:.3f} 元"


def format_report(rep: dict) -> str:
    lines = [f"  {'环节':<8}{'调用':>6}{'缓存命中':>8}{'输入':>9}{'其中命中':>9}{'输出':>9}{'其中推理':>9}{'费用(元)':>10}{'省下(元)':>10}  模型"]
    for r in ROLES:
        if r in rep:
            v = rep[r]
            lines.append(f"  {ROLE_NAMES[r]:<8}{v['calls']:>6}{v['cached']:>8}{v['prompt']:>9}{v['cache_hit']:>9}"
                         f"{v['completion']:>9}{v['reasoning']:>9}{v['cost']:>10.4f}{v['saved']:>10.4f}  "
                         f"{', '.join(v['providers'])}；接口返回 {', '.join(v['served_models']) or '—'}"
                         + (f"；高峰时段 {v['peak_calls']} 次" if v["peak_calls"] else "")
                         + (f"；失败 {v['failed']} 次" if v["failed"] else ""))
    lines.append(f"  合计 {rep['total']['cost']:.4f} 元；本地缓存省下 {rep['total']['saved']:.4f} 元")
    return "\n".join(lines)
