"""T16 正式单轮 A/C 配对评测入口（默认只做不外发的预检；显式执行与续跑均受全链路硬保护）。

用法（默认 preflight 零外发）：
  python -m evals.formal_eval preflight --auth <auth.json> --items <frozen.jsonl> --run-dir <isolated_dir>
  python -m evals.formal_eval run --auth <auth.json> --items <frozen.jsonl> --run-dir <isolated_dir> --execute
  python -m evals.formal_eval status --run-dir <isolated_dir>
  python -m evals.formal_eval resume --auth <auth.json> --items <frozen.jsonl> --run-dir <isolated_dir> \\
      --resume-confirm <resume_auth_id> --execute

安全与隔离边界：
- 仅接受明确标为 split='test'、公开权限严格合法（private=False、access='public'）、全部已审核（reviewed=True）、
  无重复 ID、非空的冻结题集，拒绝任何子集裁剪与非公开内容；
- 核对完整 40 位 Git 提交 SHA 与代码工作区洁净度（及代码树 SHA256），防止只认 HEAD 却执行本地未提交代码；
- 同一授权通过本机授权注册锁（AuthRegistryLock）绑定唯一运行目录，复制授权、换目录、双进程并发均不能重置预算；
  每次续跑须使用独立未消耗过的 resume_authorization_id 并沿用累计账本；
- 复用 evals/run_answer.py 的单题正式 A/C 执行函数，绝不另写算法或暗改正常 A/C 请求体、检索与重试逻辑；
  正式保护态下拦截 C 改写失败回退及 A/C 最终生成错误，错误题位单列 slots_failed.jsonl，绝不写入 slots_completed.jsonl；
- 常规终端返回值与 run_status_latest.json 严格匿名化（仅含进度、支出、停止原因、前后索引摘要与完成封签，
  不暴露题号或路径）；详细诊断隔离写入 run_dir/owner_diagnostics/run_diagnostics_owner_only.json。
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time
from typing import Any, Callable

from app.agent.single_turn import (
    INDEX_DIGEST_FORMAT,
    SINGLE_TURN_DEFAULT_AS_OF,
    DirectConfigError,
    DirectUnavailableError,
    compute_index_digest,
    direct_single_turn_config,
    graph_single_turn_config,
    has_direct_vectors,
    validate_formal_profile,
    verify_index_digest,
)
from app.config import settings
from app.db import connect
from app.llm import LLMGuardStop, bypass_cache, use_request_guard
from app.retrieval.bm25 import build_index
from app.retrieval.embed import get_embedder
from app.retrieval.rewrite import REWRITE_MAX_TOKENS, bypass_rewrite_cache
from evals.common import EVALS_DIR, LANGS, PRIVATE_DIR, REFUSE_KINDS, TYPES, item_as_of
from evals.formal_guard import (
    AuthRegistryLock,
    FormalAuthorization,
    FormalConfigError,
    FormalLedger,
    FormalLockError,
    FormalRecoveryError,
    FormalRequestGuard,
    RunDirLock,
    canonical_json_sha256,
    check_auth_registry_conflict,
    compute_completion_seal_sha256,
    compute_reservation_rmb,
    compute_slot_record_sha256,
    current_prompt_sha256s,
    file_sha256_bytes,
    fmt_decimal,
    inspect_run_dir,
    is_within_beijing_window,
)
from evals.run_answer import execute_formal_a_item, execute_formal_c_item


def current_git_commit(repo_root: Path | None = None) -> str:
    root = repo_root or EVALS_DIR.parent
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip().lower()
        return out
    except (OSError, subprocess.SubprocessError):
        return ""


def current_code_tree_sha256(repo_root: Path | None = None) -> str:
    """对当前运行的关键代码目录（app/、evals/ 的 .py 文件）计算确定性 SHA256，防止 run 与 resume 之间悄悄改代码。"""
    root = (repo_root or EVALS_DIR.parent).resolve()
    h = hashlib.sha256()
    files: list[Path] = []
    for sub in ("app", "evals"):
        d = root / sub
        if not d.exists():
            continue
        for p in d.rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            files.append(p)
    for p in sorted(files, key=lambda x: str(x.relative_to(root))):
        rel = str(p.relative_to(root)).encode("utf-8")
        h.update(rel + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def verify_code_workspace(
    *,
    repo_root: Path | None = None,
    current_commit: str | None = None,
    workspace_clean: bool | None = None,
) -> bool:
    """核验关键代码工作区是否洁净，防止只核对 HEAD 提交却运行了未提交的本地修改。"""
    if workspace_clean is False:
        raise FormalConfigError("代码工作区存在未提交改动，拒绝执行正式评测（须保证工作区与 expected_commit 完全一致）")
    if workspace_clean is True:
        return True
    if current_commit is not None:
        # 离线单测显式注入 current_commit 替身时，不强求宿主仓库 git status 为空（除非测试显式传 workspace_clean=False）
        return True
    root = repo_root or EVALS_DIR.parent
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "app", "evals", "metadata", "pyproject.toml"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise FormalConfigError("无法检查 Git 代码工作区状态，拒绝执行正式评测") from exc
    if out:
        first_line = out.splitlines()[0]
        raise FormalConfigError(
            f"代码工作区存在未提交改动（如 {first_line!r}），无法保证运行代码与 expected_commit 一致，拒绝执行"
        )
    return True


def _validate_run_dir_isolated(run_dir: Path) -> None:
    resolved = run_dir.resolve()
    tracked_results = (EVALS_DIR / "results").resolve()
    if resolved == tracked_results or resolved.is_relative_to(tracked_results):
        raise FormalConfigError(f"运行目录禁止位于可提交的公开结果目录内：{run_dir}")


def load_and_validate_dataset(items_path: Path, auth: FormalAuthorization) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """严格校验冻结公开正式题集，返回 (仅含执行字段的 exec_items, 完整元数据 full_items, 文件 SHA256)。

    exec_items 仅保留 id / question / as_of / private=False，确保评分标准、证据、标签绝不进入生成函数。
    """
    if not items_path.exists():
        raise FormalConfigError(f"找不到冻结题集文件：{items_path}")
    try:
        if items_path.resolve().is_relative_to(PRIVATE_DIR.resolve()):
            raise FormalConfigError("正式公开评测禁止读取 evals/private/ 下的非公开题集")
    except OSError:
        pass

    raw_bytes = items_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != auth.dataset_sha256:
        raise FormalConfigError(
            f"题集 SHA256 与授权不符：授权 {auth.dataset_sha256[:12]}，实际 {actual_sha[:12]}"
        )

    full_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        try:
            it = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise FormalConfigError(f"题集第 {line_no} 行不是合法 JSON：{exc}") from exc
        if not isinstance(it, dict):
            raise FormalConfigError(f"题集第 {line_no} 行不是 JSON 对象")

        iid = it.get("id")
        if not isinstance(iid, str) or not iid.strip():
            raise FormalConfigError(f"题集第 {line_no} 行缺少合法 id")
        if iid in seen_ids:
            raise FormalConfigError(f"题集存在重复题号：{iid}")
        seen_ids.add(iid)

        split_val = it.get("split")
        if type(split_val) is not str or split_val != "test":
            raise FormalConfigError(
                f"题目 {iid} 的 split 必须明确为 'test'（正式独立测试集），当前为 {split_val!r}"
            )

        q = it.get("question")
        if not isinstance(q, str) or not q.strip():
            raise FormalConfigError(f"题目 {iid} 缺少非空 question")
        if it.get("type") not in TYPES:
            raise FormalConfigError(f"题目 {iid} 的 type 不合法：{it.get('type')!r}")
        if it.get("lang") not in LANGS:
            raise FormalConfigError(f"题目 {iid} 的 lang 不合法：{it.get('lang')!r}")
        if type(it.get("answerable")) is not bool:
            raise FormalConfigError(f"题目 {iid} 缺少布尔类型 answerable")
        if not it["answerable"] and it.get("refuse_kind") is not None and it.get("refuse_kind") not in REFUSE_KINDS:
            raise FormalConfigError(f"题目 {iid} 的 refuse_kind 非法：{it.get('refuse_kind')!r}")
        if type(it.get("reviewed")) is not bool or it.get("reviewed") is not True:
            raise FormalConfigError(f"题目 {iid} 未审核（reviewed 必须为布尔 True），正式评测拒绝运行")

        # 严格校验公开权限字段类型与取值，禁止 "true" / 1 / "internal" / "private" 等绕过
        if "private" in it:
            if type(it["private"]) is not bool or it["private"] is not False:
                raise FormalConfigError(
                    f"题目 {iid} 的 private 字段非法或非公开（必须为布尔 False），当前为 {it['private']!r}"
                )
        if "access" in it:
            if type(it["access"]) is not str or it["access"] != "public":
                raise FormalConfigError(
                    f"题目 {iid} 的 access 字段非公开（仅允许 'public'），当前为 {it['access']!r}"
                )

        ev = it.get("evidence")
        if ev is not None:
            if not isinstance(ev, list):
                raise FormalConfigError(f"题目 {iid} 的 evidence 必须是列表")
            for grp in ev:
                if not isinstance(grp, list):
                    raise FormalConfigError(f"题目 {iid} 的 evidence 分组必须是列表")
                for ev_item in grp:
                    if not isinstance(ev_item, dict):
                        raise FormalConfigError(f"题目 {iid} 的 evidence 项必须是对象")
                    if ev_item.get("_extra"):
                        raise FormalConfigError(f"题目 {iid} 含非公开补充证据标记 _extra，拒绝公开正式评测")
                    if "private" in ev_item and (type(ev_item["private"]) is not bool or ev_item["private"] is not False):
                        raise FormalConfigError(f"题目 {iid} 的 evidence 含非公开 private 字段：{ev_item['private']!r}")
                    if "access" in ev_item and (type(ev_item["access"]) is not str or ev_item["access"] != "public"):
                        raise FormalConfigError(f"题目 {iid} 的 evidence 含非公开 access 字段：{ev_item['access']!r}")

        raw_as_of = it.get("as_of")
        if raw_as_of is not None:
            if not isinstance(raw_as_of, str) or not raw_as_of.strip():
                raise FormalConfigError(f"题目 {iid} 的 as_of 格式非法：{raw_as_of!r}")
            try:
                date.fromisoformat(raw_as_of.strip())
            except ValueError as exc:
                raise FormalConfigError(f"题目 {iid} 的 as_of 不是合法 ISO 日期：{raw_as_of!r}") from exc

        full_items.append(it)

    if not full_items:
        raise FormalConfigError("题集为空（N=0），拒绝运行")
    if len(full_items) != auth.expected_n_items:
        raise FormalConfigError(
            f"题集数量与授权不符：授权 {auth.expected_n_items} 题，实际 {len(full_items)} 题"
        )

    exec_items = [
        {
            "id": it["id"],
            "question": it["question"],
            "as_of": it.get("as_of"),
            "private": False,
        }
        for it in full_items
    ]
    return exec_items, full_items, actual_sha


def build_paired_schedule(exec_items: list[dict[str, Any]], execution_seed: int) -> list[dict[str, Any]]:
    """按固定随机种子生成 2N 个串行配对题位：打乱题序并使 A 先与 C 先的题数相差至多 1。"""
    n = len(exec_items)
    rng = random.Random(execution_seed)
    ordered = list(exec_items)
    rng.shuffle(ordered)

    half = n // 2
    first_paths = ["A"] * half + ["C"] * half
    if n % 2 == 1:
        first_paths.append(rng.choice(["A", "C"]))
    rng.shuffle(first_paths)

    schedule: list[dict[str, Any]] = []
    idx = 0
    for it, first_p in zip(ordered, first_paths):
        second_p = "C" if first_p == "A" else "A"
        eff_date = item_as_of(it).isoformat()
        as_of_src = "explicit" if it.get("as_of") else "default"
        for p in (first_p, second_p):
            schedule.append({
                "order_index": idx,
                "slot_id": f"{it['id']}::{p}",
                "item_id": it["id"],
                "path": p,
                "as_of": eff_date,
                "as_of_source": as_of_src,
            })
            idx += 1

    a_first = sum(1 for p in first_paths if p == "A")
    c_first = sum(1 for p in first_paths if p == "C")
    assert abs(a_first - c_first) <= 1 and len(schedule) == 2 * n
    return schedule


def _verify_commit(auth: FormalAuthorization, *, current_commit: str | None = None) -> str:
    actual = (current_commit if current_commit is not None else current_git_commit()).strip().lower()
    if len(actual) != 40:
        raise FormalConfigError(f"当前代码提交 SHA 无效（须为完整 40 位提交哈希）：{actual!r}")
    if actual != auth.expected_commit:
        raise FormalConfigError(
            f"当前代码提交与授权不符（要求完整 40 位精确匹配）：授权 {auth.expected_commit}，当前 {actual}"
        )
    return actual


def _verify_runtime_configs(auth: FormalAuthorization, *, check_keys: bool) -> tuple[Any, Any]:
    if settings.include_private:
        raise FormalConfigError("当前进程 INCLUDE_PRIVATE=true，正式公开评测必须保持 INCLUDE_PRIVATE=false")
    try:
        cfg_a = direct_single_turn_config(
            k=settings.answer_k,
            include_private=False,
            expected_index_digest=auth.index_digest_v2,
            strict_profile=True,
        )
        validate_formal_profile(cfg_a, require_index_digest=True, check_keys=check_keys)
        cfg_c = graph_single_turn_config(
            k=settings.answer_k,
            include_private=False,
            expected_index_digest=auth.index_digest_v2,
            strict_profile=True,
            require_k6=True,
        )
        validate_formal_profile(cfg_c, require_index_digest=True, check_keys=check_keys)
    except DirectConfigError as exc:
        raise FormalConfigError(str(exc)) from exc
    return cfg_a, cfg_c


def preflight_formal_run(
    *,
    auth_path: Path,
    items_path: Path,
    run_dir: Path,
    check_db: bool = True,
    check_keys: bool = False,
    current_commit: str | None = None,
    workspace_clean: bool | None = None,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """零外发预检：核验授权、本机绑定、提交与工作区、题集、提示词、配置、索引 v2、时间窗、预留额与目录状态。"""
    auth = FormalAuthorization.load(auth_path)
    _validate_run_dir_isolated(run_dir)
    reg_conflict = check_auth_registry_conflict(auth, run_dir)
    if reg_conflict:
        raise FormalConfigError(reg_conflict)
    commit_sha = _verify_commit(auth, current_commit=current_commit)
    verify_code_workspace(current_commit=current_commit, workspace_clean=workspace_clean)
    code_tree_sha = current_code_tree_sha256()
    exec_items, _, dataset_sha = load_and_validate_dataset(items_path, auth)
    _verify_runtime_configs(auth, check_keys=check_keys)
    schedule = build_paired_schedule(exec_items, auth.execution_seed)

    verified_index = None
    embedder_name = None
    if check_db:
        with connect() as conn:
            if not has_direct_vectors(conn, settings.embedding_model, include_private=False):
                raise DirectUnavailableError("缺少可用公开向量索引，禁止回退 BM25")
            verified_index = verify_index_digest(conn, settings.embedding_model, False, auth.index_digest_v2)
            if verified_index != auth.index_digest_v2:
                raise DirectUnavailableError(
                    f"索引 v2 完整 64 位摘要不符：期望 {auth.index_digest_v2}，实际 {verified_index}"
                )
        emb_obj = get_embedder(settings.embedding_model)
        embedder_name = getattr(emb_obj, "name", None)
        if embedder_name and embedder_name != auth.embedding_model:
            raise DirectUnavailableError(
                f"已加载向量模型不符：期望 {auth.embedding_model}，实际 {embedder_name}"
            )

    now_utc = (clock or (lambda: datetime.now(timezone.utc)))()
    in_window = is_within_beijing_window(now_utc, auth.window_start_hour, auth.window_end_hour)
    reserves = {
        "rewrite_600_rmb": fmt_decimal(compute_reservation_rmb(
            approved_input_upper_bound=auth.approved_input_upper_bound,
            max_tokens=REWRITE_MAX_TOKENS,
            miss_rate_per_million=auth.miss_rate_per_million,
            output_rate_per_million=auth.output_rate_per_million,
        )),
        "answer_3000_rmb": fmt_decimal(compute_reservation_rmb(
            approved_input_upper_bound=auth.approved_input_upper_bound,
            max_tokens=settings.answer_max_tokens,
            miss_rate_per_million=auth.miss_rate_per_million,
            output_rate_per_million=auth.output_rate_per_million,
        )),
        "answer_retry_4500_rmb": fmt_decimal(compute_reservation_rmb(
            approved_input_upper_bound=auth.approved_input_upper_bound,
            max_tokens=int(settings.answer_max_tokens * 1.5),
            miss_rate_per_million=auth.miss_rate_per_million,
            output_rate_per_million=auth.output_rate_per_million,
        )),
    }
    inspection = inspect_run_dir(run_dir, expected_auth=auth)
    a_first = sum(1 for i in range(0, len(schedule), 2) if schedule[i]["path"] == "A")
    c_first = sum(1 for i in range(0, len(schedule), 2) if schedule[i]["path"] == "C")
    return {
        "mode": "preflight_no_send",
        "authorization_id": auth.authorization_id,
        "commit": commit_sha,
        "code_tree_sha256": code_tree_sha,
        "dataset_sha256": dataset_sha,
        "n_items": len(exec_items),
        "n_slots": len(schedule),
        "balance": {"a_first": a_first, "c_first": c_first},
        "prompts_verified": current_prompt_sha256s(),
        "index_digest_format": INDEX_DIGEST_FORMAT,
        "verified_index_digest": verified_index,
        "embedder_name": embedder_name or auth.embedding_model,
        "within_beijing_window": in_window,
        "per_call_reserves": reserves,
        "run_dir_state": inspection.summary_dict(),
        "llm_requests_sent": 0,
    }


def execute_formal_run(
    *,
    auth_path: Path,
    items_path: Path,
    run_dir: Path,
    resume: bool = False,
    resume_confirm: str = "",
    execute: bool = False,
    current_commit: str | None = None,
    workspace_clean: bool | None = None,
    clock: Callable[[], datetime] | None = None,
    write_hook: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """受保护的正式 A/C 配对执行与显式续跑核心入口。

    返回值严格为匿名进度/支出/停止原因/封签摘要（不含 item_id / slot_id / path）；
    详细故障题位诊断隔离写入 run_dir/owner_diagnostics/run_diagnostics_owner_only.json。
    """
    if not execute:
        return preflight_formal_run(
            auth_path=auth_path,
            items_path=items_path,
            run_dir=run_dir,
            check_db=True,
            check_keys=False,
            current_commit=current_commit,
            workspace_clean=workspace_clean,
            clock=clock,
        )

    now_fn = clock or (lambda: datetime.now(timezone.utc))
    auth = FormalAuthorization.load(auth_path)
    _validate_run_dir_isolated(run_dir)
    commit_sha = _verify_commit(auth, current_commit=current_commit)
    verify_code_workspace(current_commit=current_commit, workspace_clean=workspace_clean)
    code_tree_sha = current_code_tree_sha256()
    exec_items, _, dataset_sha = load_and_validate_dataset(items_path, auth)
    cfg_a, cfg_c = _verify_runtime_configs(auth, check_keys=True)
    schedule = build_paired_schedule(exec_items, auth.execution_seed)
    items_by_id = {it["id"]: it for it in exec_items}

    if resume:
        if not resume_confirm or not resume_confirm.strip():
            raise FormalRecoveryError("续跑必须提供显式 --resume-confirm 授权标识，禁止隐式续跑")
        if not auth.resume_authorization_id:
            raise FormalRecoveryError("授权文件未签署独立的 resume_authorization_id，禁止续跑")
        if resume_confirm.strip() != auth.resume_authorization_id:
            raise FormalRecoveryError(
                f"续跑确认标识不匹配：期望 {auth.resume_authorization_id}，实际 {resume_confirm.strip()}"
            )

    with AuthRegistryLock(auth, run_dir, resume=resume, resume_confirm=resume_confirm) as auth_lock, RunDirLock(run_dir):
        inspection = inspect_run_dir(run_dir, expected_auth=auth)
        ledger = FormalLedger(run_dir, write_hook=write_hook)

        if not resume:
            if inspection.status != "empty":
                raise FormalRecoveryError(
                    f"运行目录非空（状态={inspection.status}），禁止覆盖或重复启动；"
                    "请先运行 status 核账，若允许续跑请显式使用 resume --resume-confirm"
                )
            initial_calls = 0
            initial_known_cost = inspection.known_cost_rmb
            initial_retained = inspection.retained_reserve_rmb
            completed_ids: set[str] = set()
            prior_sessions: list[dict[str, Any]] = []
        else:
            if inspection.status == "empty":
                raise FormalRecoveryError("运行目录为空，无法续跑；首次运行请使用 run --execute")
            if inspection.status == "completed":
                raise FormalRecoveryError("该运行目录 2N 个题位已全部完成，拒绝重复执行")
            if not inspection.recoverable:
                raise FormalRecoveryError(
                    f"运行目录不可自动恢复（状态={inspection.status}）：" + "；".join(inspection.issues)
                )
            if inspection.manifest.get("schedule") != schedule:
                raise FormalRecoveryError("当前题集与种子生成的配对顺序与 manifest.json 不一致，拒绝续跑")
            if inspection.manifest.get("code_tree_sha256") and inspection.manifest.get("code_tree_sha256") != code_tree_sha:
                raise FormalRecoveryError("续跑时检测到本地代码树发生变化（code_tree_sha256 不一致），拒绝续跑")
            used_in_run = {str(r.get("resume_authorization_id") or "") for r in inspection.resumes}
            if resume_confirm.strip() in used_in_run:
                raise FormalRecoveryError(
                    f"续跑确认标识 {resume_confirm.strip()} 已在本运行目录使用过，禁止反复套用"
                )
            initial_calls = inspection.calls_used
            initial_known_cost = inspection.known_cost_rmb
            initial_retained = inspection.retained_reserve_rmb
            completed_ids = set(inspection.completed_slots.keys())
            prior_sessions = list(inspection.sessions)

        # 在建立账本与发送首条请求前校验 DB 向量、64 位索引摘要与向量模型，并执行统一预热（排除在逐题耗时外）
        emb_fn = lambda: get_embedder(settings.embedding_model)
        session_started_utc = now_fn().astimezone(timezone.utc).isoformat(timespec="seconds")
        t_wall_start = time.perf_counter()
        with connect() as conn:
            if not has_direct_vectors(conn, settings.embedding_model, include_private=False):
                raise DirectUnavailableError("缺少可用公开向量索引，禁止回退 BM25")
            pre_index_digest = verify_index_digest(conn, settings.embedding_model, False, auth.index_digest_v2)
            if pre_index_digest != auth.index_digest_v2:
                raise DirectUnavailableError(
                    f"索引 v2 完整摘要不符：期望 {auth.index_digest_v2}，实际 {pre_index_digest}"
                )
            emb_obj = emb_fn()
            emb_name = getattr(emb_obj, "name", None)
            if emb_name and emb_name != auth.embedding_model:
                raise DirectUnavailableError(
                    f"已加载向量模型不符：期望 {auth.embedding_model}，实际 {emb_name}"
                )

            if not resume:
                auth_lock.claim_initial(ts_utc=session_started_utc)
                manifest = {
                    "format": "formal_single_turn_run_v2",
                    "created_at_utc": session_started_utc,
                    "commit": commit_sha,
                    "code_tree_sha256": code_tree_sha,
                    "auth": auth.public_dict(),
                    "auth_fingerprint": auth.identity_fingerprint(),
                    "dataset_sha256": dataset_sha,
                    "n_items": len(exec_items),
                    "n_slots": len(schedule),
                    "default_as_of": SINGLE_TURN_DEFAULT_AS_OF.isoformat(),
                    "pre_index_digest": pre_index_digest,
                    "schedule_sha256": canonical_json_sha256(schedule),
                    "schedule": schedule,
                }
                ledger.write_manifest(manifest)
            else:
                auth_lock.consume_resume(ts_utc=session_started_utc)
                ledger.append_resume({
                    "resume_authorization_id": resume_confirm.strip(),
                    "ts_utc": session_started_utc,
                    "prior_calls_used": initial_calls,
                    "prior_completed_slots": len(completed_ids),
                    "pre_index_digest": pre_index_digest,
                })

            # 统一预热（建 BM25 索引 + 向量编码预热），不计入逐题延迟
            idx = build_index(conn, include_private=False)
            emb_obj.encode(["warmup"])

            guard = FormalRequestGuard(
                auth,
                ledger,
                initial_calls_used=initial_calls,
                initial_known_cost_rmb=initial_known_cost,
                initial_retained_reserve_rmb=initial_retained,
                clock=now_fn,
            )

            stopped_reason: str | None = None
            stopped_slot_order_index: int | None = None
            stopped_slot_owner_info: dict[str, Any] | None = None
            newly_completed = 0

            with bypass_cache(), bypass_rewrite_cache(), use_request_guard(guard):
                for slot in schedule:
                    slot_id = slot["slot_id"]
                    if slot_id in completed_ids:
                        continue
                    item_id = slot["item_id"]
                    path = slot["path"]
                    order_idx = int(slot["order_index"])
                    clean_it = items_by_id[item_id]
                    guard.set_current_slot(slot_id=slot_id, item_id=item_id, path=path, order_index=order_idx)
                    try:
                        if path == "A":
                            row = execute_formal_a_item(conn, emb_fn, clean_it, cfg_a, path_id="A")
                        else:
                            row = execute_formal_c_item(
                                conn, idx, emb_fn, clean_it, cfg_c, path_id="C", strict_formal_stop=True,
                            )
                    except LLMGuardStop as stop_exc:
                        stopped_reason = stop_exc.reason
                        stopped_slot_order_index = order_idx
                        stopped_slot_owner_info = {"slot_id": slot_id, "item_id": item_id, "path": path, "order_index": order_idx}
                        # 若由 formal_rewrite_failed 等非 guard._stop 路径抛出，补记 stops.jsonl 与 slots_failed.jsonl
                        if guard._stopped_reason != stop_exc.reason:
                            req_digests_fail = guard.pop_current_slot_digests()
                            guard._record_stop_best_effort(
                                stop_exc.reason, req_seq=None, recoverable=False, detail=stop_exc.detail
                            )
                            try:
                                ledger.append_failed({
                                    "slot_id": slot_id,
                                    "order_index": order_idx,
                                    "item_id": item_id,
                                    "path": path,
                                    "reason": stop_exc.reason,
                                    "detail": stop_exc.detail,
                                    "request_digests": req_digests_fail,
                                    "failed_ts_utc": now_fn().astimezone(timezone.utc).isoformat(timespec="seconds"),
                                })
                            except OSError:
                                pass
                        break

                    req_digests = guard.pop_current_slot_digests()
                    empty_found = (row.get("found") is True and not str(row.get("answer") or "").strip())
                    if row.get("error") or empty_found:
                        stopped_reason = "formal_generation_failed"
                        stopped_slot_order_index = order_idx
                        stopped_slot_owner_info = {"slot_id": slot_id, "item_id": item_id, "path": path, "order_index": order_idx}
                        err_summary = str(row.get("error") or "empty_found_answer")
                        guard._record_stop_best_effort(
                            stopped_reason, req_seq=None, recoverable=False,
                            detail={"error": err_summary, "calls_in_slot": len(req_digests)},
                        )
                        try:
                            ledger.append_failed({
                                "slot_id": slot_id,
                                "order_index": order_idx,
                                "item_id": item_id,
                                "path": path,
                                "reason": stopped_reason,
                                "error": err_summary,
                                "request_digests": req_digests,
                                "llm_calls": row["llm_calls"],
                                "timing": row["latency"],
                                "failed_ts_utc": now_fn().astimezone(timezone.utc).isoformat(timespec="seconds"),
                            })
                        except OSError:
                            pass
                        break

                    slot_record: dict[str, Any] = {
                        "slot_id": slot_id,
                        "order_index": order_idx,
                        "item_id": item_id,
                        "path": path,
                        "question": clean_it["question"],
                        "engine": row["engine"],
                        "retrieval_mode": row["retrieval_mode"],
                        "as_of": row["as_of"],
                        "as_of_source": row["as_of_source"],
                        "found": row["found"],
                        "answer": row["answer"],
                        "sources": row["sources"],
                        "warnings": row["warnings"],
                        "error": None,
                        "first_hits_meta": row["first_hits_meta"],
                        "first_hits_sha256": row["first_hits_sha256"],
                        "rewrite_digest": row["rewrite_digest"],
                        "live_rewrite_used": row.get("live_rewrite_used"),
                        "live_rewrite_status": row.get("live_rewrite_status"),
                        "request_digests": req_digests,
                        "timing": row["latency"],
                        "llm_calls": row["llm_calls"],
                        "usage_rewrite": row["usage_rewrite"],
                        "usage_answer": row["usage_answer"],
                        "completed_ts_utc": now_fn().astimezone(timezone.utc).isoformat(timespec="seconds"),
                    }
                    slot_record["slot_record_sha256"] = compute_slot_record_sha256(slot_record)
                    try:
                        ledger.append_completed(slot_record)
                    except OSError as wexc:
                        stopped_reason = f"ledger_completed_write_failed:{type(wexc).__name__}"
                        stopped_slot_order_index = order_idx
                        stopped_slot_owner_info = {"slot_id": slot_id, "item_id": item_id, "path": path, "order_index": order_idx}
                        guard._record_stop_best_effort(
                            stopped_reason, req_seq=None, recoverable=False, detail={"error": str(wexc)}
                        )
                        break
                    completed_ids.add(slot_id)
                    newly_completed += 1

            post_index_digest = compute_index_digest(conn, settings.embedding_model, False)
            index_unchanged = (post_index_digest == pre_index_digest == auth.index_digest_v2)
            if not index_unchanged:
                if stopped_reason is None:
                    stopped_reason = "post_index_digest_mismatch"
                guard._record_stop_best_effort(
                    "post_index_digest_mismatch",
                    req_seq=None,
                    recoverable=False,
                    detail={"pre_index_digest": pre_index_digest, "post_index_digest": post_index_digest},
                )

        session_wall_seconds = round(time.perf_counter() - t_wall_start, 3)
        session_finished_utc = now_fn().astimezone(timezone.utc).isoformat(timespec="seconds")
        session_rec = {
            "session_index": len(prior_sessions) + 1,
            "kind": "resume" if resume else "run",
            "started_utc": session_started_utc,
            "finished_utc": session_finished_utc,
            "active_wall_seconds": session_wall_seconds,
            "newly_completed_slots": newly_completed,
        }
        try:
            ledger.append_session(session_rec)
        except OSError:
            pass
        all_sessions = prior_sessions + [session_rec]
        resumed_flag = len(all_sessions) > 1
        total_active_wall_s = round(sum(float(s.get("active_wall_seconds", 0.0)) for s in all_sessions), 3)
        # 单次运行完整墙钟记在 wall_clock_seconds；跨会话续跑时置 None，明确区分活动执行累计时长与单轮墙钟
        whole_run_wall_s = total_active_wall_s if not resumed_flag else None

        # 先做本次会话追加后的核算（verify_sealed_snapshot=False），再落盘新封签终态并做静态全量复验
        pre_seal = inspect_run_dir(run_dir, expected_auth=auth, verify_sealed_snapshot=False)
        can_complete = (
            stopped_reason is None
            and index_unchanged
            and len(pre_seal.completed_slots) == len(schedule)
            and not pre_seal.unsettled_seqs
            and not pre_seal.half_completed_slots
            and not pre_seal.failed_slots
            and not pre_seal.anomaly_seqs
        )
        final_status = "completed" if can_complete else "stopped"
        if not can_complete and stopped_reason is None:
            stopped_reason = f"incomplete_or_unverified:{pre_seal.status}"

        status_core: dict[str, Any] = {
            "format": "formal_run_status_v2",
            "status": final_status,
            "stopped_reason": stopped_reason,
            "stopped_slot_order_index": stopped_slot_order_index,
            "auth_fingerprint": auth.identity_fingerprint(),
            "newly_completed_slots": newly_completed,
            "resumed": resumed_flag,
            "sessions_count": len(all_sessions),
            "wall_clock_seconds": whole_run_wall_s,
            "total_active_wall_seconds": total_active_wall_s,
            "last_session_wall_seconds": session_wall_seconds,
            "pre_index_digest": pre_index_digest,
            "post_index_digest": post_index_digest,
            "index_unchanged": index_unchanged,
            "file_sha256": {
                "manifest.json": file_sha256_bytes(run_dir / "manifest.json"),
                "ledger_pending.jsonl": file_sha256_bytes(run_dir / "ledger_pending.jsonl"),
                "ledger_settled.jsonl": file_sha256_bytes(run_dir / "ledger_settled.jsonl"),
                "slots_completed.jsonl": file_sha256_bytes(run_dir / "slots_completed.jsonl"),
            },
            "sealed_counts": {
                "n_pending": len(pre_seal.pending_by_seq),
                "n_settled": len(pre_seal.settled_by_seq),
                "n_completed_slots": len(pre_seal.completed_slots),
                "n_failed_slots": len(pre_seal.failed_slots),
                "known_cost_rmb": fmt_decimal(pre_seal.known_cost_rmb),
                "retained_reserve_rmb": fmt_decimal(pre_seal.retained_reserve_rmb),
            },
        }
        status_doc = status_core | {"completion_seal_sha256": compute_completion_seal_sha256(status_core)}
        ledger.write_status_atomic(status_doc)

        # 用同一套 inspect_run_dir 复验落盘后的最终状态
        final_inspection = inspect_run_dir(run_dir, expected_auth=auth)
        effective_status = "completed" if (final_status == "completed" and final_inspection.status == "completed") else "stopped"

        # 详细诊断隔离写入负责人专用目录（含 slot_id / item_id / path），常规返回绝不暴露
        owner_diag = {
            "format": "formal_owner_diagnostics_v1",
            "updated_at_utc": session_finished_utc,
            "status": effective_status,
            "stopped_reason": stopped_reason,
            "stopped_slot": stopped_slot_owner_info,
            "half_completed_slots": list(final_inspection.half_completed_slots),
            "failed_slots": list(final_inspection.failed_slots.keys()),
            "unsettled_seqs": list(final_inspection.unsettled_seqs),
            "anomaly_seqs": list(final_inspection.anomaly_seqs),
            "sessions": all_sessions,
        }
        try:
            ledger.write_owner_diagnostics(owner_diag)
        except OSError:
            pass

        # 常规返回值严格匿名：仅含进度、支出、停止原因、索引核验和必要状态（不含 item_id / slot_id / path）
        return {
            "status": effective_status,
            "stopped_reason": stopped_reason,
            "stopped_slot_order_index": stopped_slot_order_index,
            "newly_completed_slots": newly_completed,
            "resumed": resumed_flag,
            "sessions_count": len(all_sessions),
            "wall_clock_seconds": whole_run_wall_s,
            "total_active_wall_seconds": total_active_wall_s,
            "last_session_wall_seconds": session_wall_seconds,
            "pre_index_digest": pre_index_digest,
            "post_index_digest": post_index_digest,
            "index_unchanged": index_unchanged,
            "completion_seal_sha256": status_doc["completion_seal_sha256"],
            "inspection": final_inspection.summary_dict(),
            "owner_diagnostics_file": "owner_diagnostics/run_diagnostics_owner_only.json",
        }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="T16 正式单轮 A/C 配对评测受保护执行入口（默认只做不外发的预检）")
    sub = ap.add_subparsers(dest="cmd", required=False)

    def _add_common(p):
        p.add_argument("--auth", required=True, type=Path, help="负责人签署的授权 JSON 文件路径")
        p.add_argument("--items", required=True, type=Path, help="冻结公开题集 JSONL 路径")
        p.add_argument("--run-dir", required=True, type=Path, help="隔离运行目录（禁止指向 evals/results/）")

    p_pre = sub.add_parser("preflight", help="零外发预检（默认）")
    _add_common(p_pre)
    p_pre.add_argument("--skip-db", action="store_true", help="仅做离线授权与题集静态预检，不连数据库")
    p_pre.add_argument("--check-keys", action="store_true", help="同时检查模型密钥是否就绪")

    p_run = sub.add_parser("run", help="首次受保护配对执行（必须显式传 --execute 才会外发）")
    _add_common(p_run)
    p_run.add_argument("--execute", action="store_true", help="显式确认启动受保护执行；不传则仅做零外发预检")

    p_res = sub.add_parser("resume", help="经负责人另行确认后显式续跑未开始题位")
    _add_common(p_res)
    p_res.add_argument("--resume-confirm", required=True, help="独立的续跑授权标识（须匹配授权文件 resume_authorization_id 且未曾使用）")
    p_res.add_argument("--execute", action="store_true", help="显式确认启动受保护续跑；不传则仅做零外发预检")

    p_st = sub.add_parser("status", help="只读核查运行目录账本与可恢复状态（严格匿名输出）")
    p_st.add_argument("--run-dir", required=True, type=Path)
    p_st.add_argument("--auth", type=Path, default=None)

    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        raise SystemExit(2)

    try:
        if args.cmd == "status":
            auth = FormalAuthorization.load(args.auth) if args.auth else None
            insp = inspect_run_dir(args.run_dir, expected_auth=auth)
            print(json.dumps(insp.summary_dict(), ensure_ascii=False, indent=2))
            return
        if args.cmd == "preflight":
            out = preflight_formal_run(
                auth_path=args.auth,
                items_path=args.items,
                run_dir=args.run_dir,
                check_db=not args.skip_db,
                check_keys=args.check_keys,
            )
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return
        if args.cmd == "run":
            out = execute_formal_run(
                auth_path=args.auth,
                items_path=args.items,
                run_dir=args.run_dir,
                resume=False,
                execute=bool(args.execute),
            )
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return
        if args.cmd == "resume":
            out = execute_formal_run(
                auth_path=args.auth,
                items_path=args.items,
                run_dir=args.run_dir,
                resume=True,
                resume_confirm=args.resume_confirm,
                execute=bool(args.execute),
            )
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return
    except (FormalConfigError, FormalLockError, FormalRecoveryError, DirectConfigError, DirectUnavailableError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
