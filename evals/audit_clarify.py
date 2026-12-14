"""T08-E2 追问误触发离线审计入口（docs/multiturn-design.md 第 9 节，0 元，不调模型，不碰测试集）。

使用当前索引和已有改写缓存，对普通开发集与版本专项用例通过真实 ChatService（enable_clarify=True、
跳过生成阶段）运行 gate，统计暂停题数、触发规则、槽位、首轮前 6 条命中及缓存缺失情况。

用法：
  uv run python -m evals.audit_clarify                                         # 公开开发集 + 公开版本专项（公开索引）
  uv run python -m evals.audit_clarify --private --tag run2                    # 全量开发集 60 题 + 版本专项 10 例（全量索引）
  uv run python -m evals.audit_clarify --private --e2-suite --tag after-fix    # 一键复跑 E2 标准 5 组对照（DeepSeek + 千问缓存 + 版本专项 3 组）
  uv run python -m evals.audit_clarify --private --profile <name> --tag t1     # 指定单一改写缓存 profile

约束：
- 强制挂载 httpx.post 网络闸门与 HF_HUB_OFFLINE=1，绝不发起付费或外网请求，不修改历史缓存；
- 缓存缺失单列，不拿无改写原句冒充缓存改写；
- 公开结果写 evals/results/，含非公开数据结果写 evals/private/results/；绝不覆盖已有结果文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

from app.agent.chat import ChatService
from app.agent.run import AskOptions
from app.config import settings
from app.retrieval.rewrite import Rewrite
from evals import common, multiturn_offline as offline, run_multiturn as rm, version_dev
from evals.common import EVALS_DIR, item_as_of, load, results_dir

REPO = EVALS_DIR.parent
E2_DEEPSEEK_PROFILE = "deepseek-deepseek-flash-default-08bf12fe3c94"
E2_QWEN_PROFILE = "qwen-qwen3.7-flash-off-cc4a93ca5478"
DEV60_EXPECTED_TOTAL = 60
DEV60_MAX_PAUSED = 3


def evaluate_dev_gate(run: dict) -> dict:
    """按设计稿第 9 节预设门槛判定开发集数量门槛：仅完整 60 题且 0 缓存缺失时给出正式通过/超标结论，其余一律未判定。"""
    n_total = int(run.get("n_total", 0))
    n_eval = int(run.get("n_evaluated", 0))
    n_miss = int(run.get("n_cache_missing", 0))
    n_paused = int(run.get("n_paused", 0))
    base = {"threshold": DEV60_MAX_PAUSED, "expected_total": DEV60_EXPECTED_TOTAL}
    if n_total != DEV60_EXPECTED_TOTAL or n_miss > 0 or n_eval != DEV60_EXPECTED_TOTAL:
        parts = []
        if n_total != DEV60_EXPECTED_TOTAL:
            parts.append(f"题数 {n_total} ≠ 全量 {DEV60_EXPECTED_TOTAL}")
        if n_miss > 0 or n_eval != n_total:
            parts.append(f"实际审计 {n_eval}/{n_total} 题、缓存缺失 {n_miss} 题")
        return base | {"status": "undecided", "pass": None,
                       "reason": f"样本不完整（{'；'.join(parts)}），需完整 {DEV60_EXPECTED_TOTAL} 题且 0 缺失才可判定"}
    if n_paused <= DEV60_MAX_PAUSED:
        return base | {"status": "pass", "pass": True, "reason": "需逐题人工判断合理性"}
    return base | {"status": "fail", "pass": False, "reason": f"暂停 {n_paused} 题超过上限 {DEV60_MAX_PAUSED}"}


def cached_rw_from(cache: dict, question: str) -> Rewrite | None:
    entry = cache.get(question)
    if not isinstance(entry, dict):
        return None
    variants = entry.get("variants")
    if not isinstance(variants, list) or not variants:
        return None
    return Rewrite(original=question, variants=list(variants), source=entry.get("source", "llm"))


def audit_dataset(
    svc: ChatService,
    conn: Any,
    idx: Any,
    emb: Callable[[], Any],
    items: list[dict],
    *,
    dataset_name: str,
    profile_name: str,
    cache: dict | None,
    include_private: bool,
    version_rules: bool = False,
    has_vectors: bool = True,
) -> dict:
    """对一组题目（dev 或 version-dev）跑真实 ChatService.send_message(enable_clarify=True) 并跳过生成。

    cache 为 None 表示显式不改写（Rewrite(original=q)）；cache 为 dict 时严格查缓存，未命中单列 cache_missing。
    """
    rows: list[dict] = []
    missing_cache: list[dict] = []
    paused: list[dict] = []
    boundary_noted: list[dict] = []

    with rm.capture_retrieval() as cap, rm.generation("rewrite"):
        for it in items:
            q = it["question"]
            as_of = item_as_of(it) if not it.get("as_of") else date.fromisoformat(it["as_of"])
            if cache is None:
                rw = Rewrite(original=q, variants=[], source="none")
                cache_hit = False
            else:
                rw = cached_rw_from(cache, q)
                cache_hit = rw is not None

            if cache is not None and not cache_hit:
                missing_cache.append({"id": it["id"], "type": it.get("type"), "private": bool(it.get("private"))})
                rows.append({
                    "id": it["id"],
                    "dataset": dataset_name,
                    "type": it.get("type"),
                    "lang": it.get("lang"),
                    "private": bool(it.get("private")),
                    "as_of": as_of.isoformat(),
                    "cache_hit": False,
                    "status": "cache_missing",
                    "triggered_rule": None,
                    "clarify": None,
                    "boundary_note": None,
                })
                continue

            opts = AskOptions.from_settings(
                include_private=include_private,
                has_vectors=has_vectors,
                use_rewrite=(cache is not None),
                versions=version_rules,
                as_of=as_of,
                engine="graph",
            )
            cap.prepared.clear()
            out = svc.send_message(
                conn,
                idx,
                emb,
                settings.embedding_model,
                q,
                opts,
                session_id=None,
                index_epoch=0,
                enable_clarify=True,
                rw=rw,
            )
            hits = cap.prepared[-1].hits if cap.prepared else []
            top6 = [
                {
                    "rank": i,
                    "doc_id": h.doc_id,
                    "section_id": h.section_id,
                    "chunk_id": h.chunk_id,
                    "version": h.version,
                    "version_code": h.version_code,
                    "access": h.access,
                    "citation": h.citation,
                    "text_head": h.text[:160],
                }
                for i, h in enumerate(hits[:6], 1)
            ]
            row = {
                "id": it["id"],
                "dataset": dataset_name,
                "type": it.get("type"),
                "lang": it.get("lang"),
                "private": bool(it.get("private")),
                "as_of": as_of.isoformat(),
                "question": q if not it.get("private") else "[PRIVATE_QUESTION_REDACTED_IN_PUBLIC_LOG]",
                "cache_hit": cache_hit,
                "rewrite_source": rw.source,
                "status": out.status,
                "slots_used": out.slots_used,
                "triggered_rule": out.triggered_rule,
                "clarify": out.clarify,
                "boundary_note": out.boundary_note,
                "calls": dict(out.calls),
                "top6": top6,
            }
            if include_private:
                # 仅在落盘到 evals/private/results/ 时保留非公开问题原文，便于人工审阅
                row["question_full"] = q
            rows.append(row)
            if out.status == "clarify":
                paused.append(row)
            if out.boundary_note:
                boundary_noted.append(row)
            svc.delete_session(include_private=include_private, session_id=out.session_id)

    res = {
        "dataset": dataset_name,
        "profile": profile_name,
        "version_rules": version_rules,
        "n_total": len(items),
        "n_evaluated": len(items) - len(missing_cache),
        "n_cache_missing": len(missing_cache),
        "cache_missing": missing_cache,
        "n_paused": len(paused),
        "paused_ids": [r["id"] for r in paused],
        "paused_by_rule": dict(Counter(r["triggered_rule"] for r in paused)),
        "n_boundary_note": len(boundary_noted),
        "boundary_note_ids": [r["id"] for r in boundary_noted],
        "leftover_threads": svc.checkpoint_stats(),
        "rows": rows,
    }
    if dataset_name.startswith("dev"):
        res["gate_verdict"] = evaluate_dev_gate(res)
    return res


def result_path(private: bool, tag: str = "") -> Path:
    name = "e2-clarify-audit" + (f"-{tag}" if tag else "")
    return results_dir(private) / f"{name}.json"


def _display_path(p: Path) -> str:
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def format_audit_report(report: dict) -> str:
    lines = [
        f"== E2 追问误触发离线审计（{report['index_scope']}，chunks={report['index_chunks']}）==",
        f"网络拦截请求：{report['network_blocked_requests'] or '无（0 次模型调用）'}",
    ]
    for name, r in report["runs"].items():
        lines.append(f"\n[{name}] profile={r['profile']} version_rules={r['version_rules']}")
        lines.append(
            f"  total={r['n_total']} evaluated={r['n_evaluated']} cache_missing={r['n_cache_missing']} "
            f"paused={r['n_paused']} {r['paused_ids']} (rules={r['paused_by_rule']}) "
            f"leftover_threads={r['leftover_threads']['threads']}"
        )
        if r["dataset"].startswith("dev"):
            v = r.get("gate_verdict") or evaluate_dev_gate(r)
            label = {"pass": "通过", "fail": "超标", "undecided": "未判定"}[v["status"]]
            lines.append(f"  数量门槛（≤ {DEV60_MAX_PAUSED} 题）：{label}（{v['reason']}）")
        if r["cache_missing"]:
            lines.append(f"  缓存缺失单列：{[m['id'] for m in r['cache_missing']]}")
        for row in r["rows"]:
            if row["status"] == "clarify":
                c = row["clarify"] or {}
                opts = [o["value"] for o in c.get("options", [])]
                lines.append(
                    f"  [PAUSE] {row['id']} (private={row['private']}, type={row['type']}, as_of={row['as_of']}) "
                    f"rule={row['triggered_rule']} slot={c.get('slot')} options={opts}"
                )
                lines.append(f"          Q: {row['question']}")
                lines.append(f"          top6: {[(h['doc_id'], h['version']) for h in row['top6']]}")
    return "\n".join(lines)


def build_specs(args) -> list[tuple[str, str, str | None, bool]]:
    """返回 [(run_name, dataset_kind, profile_name_or_None, version_rules)]。"""
    if args.e2_suite:
        return [
            ("dev60_deepseek_cache", "dev", E2_DEEPSEEK_PROFILE, False),
            ("dev60_qwen_cache", "dev", E2_QWEN_PROFILE, False),
            ("version_dev10_deepseek_cache_vrules_off", "version_dev", E2_DEEPSEEK_PROFILE, False),
            ("version_dev10_no_rewrite_vrules_off", "version_dev", None, False),
            ("version_dev10_deepseek_cache_vrules_on", "version_dev", E2_DEEPSEEK_PROFILE, True),
        ]
    prof = args.profile or common.current_profile()[0]
    specs: list[tuple[str, str, str | None, bool]] = []
    if args.dataset in ("all", "dev"):
        specs.append((f"dev_{prof}", "dev", prof, args.version_rules))
    if args.dataset in ("all", "version-dev"):
        specs.append((f"version_dev_{prof}", "version_dev", prof, args.version_rules))
        specs.append(("version_dev_no_rewrite", "version_dev", None, args.version_rules))
    return specs


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="E2 追问误触发离线审计（0 元，不调模型，不碰测试集）")
    ap.add_argument("--private", action="store_true", help="使用全量索引与非公开开发题；结果写到 evals/private/results/")
    ap.add_argument("--e2-suite", action="store_true", help="一键复跑 E2 标准 5 组对照（DeepSeek/千问缓存 + 版本专项 3 组）")
    ap.add_argument("--profile", default="", help="指定改写缓存 profile 名；默认使用当前配置对应 profile")
    ap.add_argument("--dataset", choices=("all", "dev", "version-dev"), default="all", help="只跑普通开发集、版本专项或全部")
    ap.add_argument("--version-rules", action="store_true", help="开启检索层 VERSION_RULES（默认关闭）")
    ap.add_argument("--tag", default="", help="结果文件标记；已有文件绝不覆盖")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = result_path(args.private, args.tag)
    if out.exists():
        raise SystemExit(f"结果文件已存在：{_display_path(out)}。换一个 --tag，不覆盖已有结果")

    os.environ["HF_HUB_OFFLINE"] = "1"
    dev_items = load("dev", private=args.private)
    vdev_items = version_dev.load_cases(args.private)
    specs = build_specs(args)

    from app.db import connect
    from app.retrieval.bm25 import build_index
    from app.retrieval.embed import get_embedder

    svc = ChatService()
    caches: dict[str, dict] = {}
    with offline.offline("replay", None, set()) as (guard, _), connect() as conn:
        idx = build_index(conn, include_private=args.private)
        emb = lambda: get_embedder(settings.embedding_model)
        emb().encode(["warmup"])
        has_vec = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM embedding WHERE model = %s)",
            (settings.embedding_model,),
        ).fetchone()[0]

        runs: dict[str, dict] = {}
        for run_name, kind, prof, vrules in specs:
            if prof is not None and prof not in caches:
                caches[prof] = common.load_cache(args.private, profile=prof)
            items = dev_items if kind == "dev" else vdev_items
            runs[run_name] = audit_dataset(
                svc,
                conn,
                idx,
                emb,
                items,
                dataset_name=f"{kind}{len(items)}",
                profile_name=prof or "no_rewrite",
                cache=None if prof is None else caches[prof],
                include_private=args.private,
                version_rules=vrules,
                has_vectors=bool(has_vec),
            )
        blocked = guard.blocked_by_role()

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "index_scope": "全量（include_private=True）" if args.private else "公开（include_private=False）",
        "include_private": args.private,
        "index_chunks": len(idx.chunk_ids),
        "embedding_model": settings.embedding_model,
        "network_blocked_requests": blocked,
        "code": rm.code_fingerprint(),
        "git": rm.git_info(),
        "runs": runs,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(format_audit_report(report))
    print(f"\n结果已写入 {_display_path(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
