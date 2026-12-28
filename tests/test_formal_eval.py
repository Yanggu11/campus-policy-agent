"""T16 正式评测执行保护与盲评工具离线验收测试。

全部使用合成数据、模拟 HTTP 响应与一次性临时 PostgreSQL，零真实模型调用、零外部联网、费用 0 元。
所有金额、配对四格、抽样数量、中位数与最近秩 P95 期望值均独立手算，不调用被测函数生成。
每项反例均先构造满足全部合法前置条件的正常对照，再单独改变目标条件验证拦截，不借其他前置拒绝冒充修复。
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import uuid

import httpx
import pytest

import app.llm as llm
from app.config import settings
from evals import blind_eval as be
from evals import formal_eval as fe
from evals import formal_guard as fg
from evals import run_answer as ra
from tests.test_single_turn import _FakeEmbedder, _install_http_capture, _seed_synthetic_public_db
from tests.test_versions import test_db  # noqa: F401

FAKE_COMMIT = "02bdc89abcdef0123456789abcdef0123456789a"
# 北京时间 22:00（UTC 14:00），位于 19:00–次日 08:00 允许窗口内
BJ_IN_WINDOW_UTC = datetime(2026, 12, 28, 14, 0, 0, tzinfo=timezone.utc)
# 北京时间 08:00（UTC 00:00），恰好触及窗口右边界（不允许）
BJ_AT_0800_UTC = datetime(2026, 12, 28, 0, 0, 0, tzinfo=timezone.utc)
# 北京时间 18:59（UTC 10:59），未到窗口起点（不允许）
BJ_AT_1859_UTC = datetime(2026, 12, 28, 10, 59, 0, tzinfo=timezone.utc)


def _write_items_jsonl(path: Path, items: list[dict]) -> str:
    raw = "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n"
    path.write_text(raw, encoding="utf-8")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _make_auth_file(
    path: Path,
    *,
    dataset_sha256: str,
    n_items: int,
    index_digest_v2: str,
    run_dir: Path | str | None = None,
    max_calls: int = 30,
    max_cost_rmb: str = "1.00",
    approved_input_upper_bound: int = 32768,
    execution_seed: int = 20261228,
    authorization_id: str | None = None,
    resume_authorization_id: str = "",
    overrides: dict | None = None,
) -> Path:
    eff_auth_id = authorization_id if authorization_id is not None else f"FORMAL-SYN-{uuid.uuid4().hex[:12]}"
    eff_run_dir = str(Path(run_dir).resolve()) if run_dir is not None else str((path.parent / "run").resolve())
    data: dict = {
        "authorization_id": eff_auth_id,
        "approved_by": "project-owner-synthetic",
        "approved_at": "2026-12-28T15:00:00+08:00",
        "scope": "formal_single_turn_public_only",
        "include_private": False,
        "expected_commit": FAKE_COMMIT,
        "dataset_sha256": dataset_sha256,
        "expected_n_items": n_items,
        "index_digest_v2": index_digest_v2,
        "embedding_model": "BAAI/bge-m3",
        "provider": "deepseek",
        "host": "api.deepseek.com",
        "model": "deepseek-flash",
        "thinking": "default",
        "prompt_sha256": fg.current_prompt_sha256s(),
        "pricing_per_million": {"miss": "1.0", "hit": "0.02", "output": "4.0"},
        "approved_input_upper_bound": approved_input_upper_bound,
        "time_window_beijing": {"start_hour": 19, "end_hour": 8},
        "max_calls": max_calls,
        "max_cost_rmb": max_cost_rmb,
        "execution_seed": execution_seed,
        "run_dir": eff_run_dir,
    }
    if resume_authorization_id:
        data["resume_authorization_id"] = resume_authorization_id
    if overrides:
        for k, v in overrides.items():
            if v is None and k == "run_dir":
                data.pop("run_dir", None)
            else:
                data[k] = v
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _synthetic_items(n: int = 2) -> list[dict]:
    """生成明确标为 split='test' 的合成公开题（包含同问异日与隔离金丝雀字段，严禁评分标准进入生成请求）。"""
    templates = [
        ("syn-01", "What is the CVEC fee?", "fact", "en", True, None, "ANSWER_POINT_CANARY_01"),
        ("syn-02", "What is the CVEC fee?", "version", "en", True, "2025-10-01", "ANSWER_POINT_CANARY_02"),
        ("syn-03", "What is the dormitory rent?", "fact", "fr", True, None, "ANSWER_POINT_CANARY_03"),
        ("syn-04", "How to replace a student card?", "semantic", "zh", True, None, "ANSWER_POINT_CANARY_04"),
        ("syn-05", "Is there a moon shuttle bus?", "unanswerable", "zh", False, None, "ANSWER_POINT_CANARY_05"),
        ("syn-06", "When do autumn classes start?", "cross_lingual", "fr", True, "2026-09-15", "ANSWER_POINT_CANARY_06"),
    ]
    out = []
    for iid, q, tp, lang, ans, as_of, canary in templates[:n]:
        it = {
            "id": iid,
            "split": "test",
            "type": tp,
            "lang": lang,
            "question": q,
            "answerable": ans,
            "evidence": [[{"doc_id": "pub-01", "quote": "GOLD_QUOTE_CANARY_" + iid}]] if ans else [],
            "answer_points": [canary] if ans else [],
            "author": "synthetic",
            "reviewed": True,
            "private": False,
            "access": "public",
        }
        if as_of is not None:
            it["as_of"] = as_of
        if not ans:
            it["refuse_kind"] = "none"
        out.append(it)
    return out


def _resp(content: str, *, model: str | None = "deepseek-flash", prompt: int = 1000,
          hit: int | None = 0, completion: int = 100, include_usage: bool = True,
          finish_reason: str = "stop", total_tokens: int | None = None) -> dict:
    body: dict = {
        "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
    }
    if model is not None:
        body["model"] = model
    if include_usage:
        u: dict = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": (prompt + completion) if total_tokens is None else total_tokens,
        }
        if hit is not None:
            u["prompt_cache_hit_tokens"] = hit
        body["usage"] = u
    return body


def _install_counting_http(monkeypatch, responses: list):
    """独立于被测账本的模拟 HTTP 传输计数器，记录真实发出次数与完整请求体。"""
    cap = _install_http_capture(monkeypatch, responses)
    raw = llm.httpx.post
    counter = {"sent": 0, "bodies": []}

    def counted_post(url, headers=None, json=None, timeout=None):  # noqa: A002
        counter["sent"] += 1
        counter["bodies"].append({"url": url, "body": json})
        return raw(url, headers=headers, json=json, timeout=timeout)

    monkeypatch.setattr(llm.httpx, "post", counted_post)
    return counter, cap


def _complete_blind_audit(blind_dir: Path, *, overrides: dict[str, tuple[str, bool, str]] | None = None) -> list[str]:
    """按抽查样本真实逐条录入盲态复核结论（默认与初评一致，可选对指定 blind_id 注入分歧）。"""
    meta = json.loads((blind_dir / "audit_pack" / "audit_sample_meta.json").read_text(encoding="utf-8"))
    initial = json.loads((blind_dir / "scores_initial_locked.json").read_text(encoding="utf-8"))
    init_by_id = {r["blind_id"]: r for r in initial["scores"]}
    sampled = list(meta["blind_ids"])
    ov = overrides or {}
    for bid in sampled:
        if bid in ov:
            lab, cr, reason = ov[bid]
        else:
            lab = init_by_id[bid]["label"]
            cr = bool(init_by_id[bid]["is_correct_refusal"])
            reason = f"independent audit confirms {bid}"
        be.record_audit_score(
            blind_dir=blind_dir,
            blind_id=bid,
            label=lab,
            reason=reason,
            doc_location="p.1",
            is_correct_refusal=cr,
        )
    return sampled


@pytest.fixture
def formal_db_env(test_db, monkeypatch, tmp_path):  # noqa: F811
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(fg, "_AUTH_REGISTRY_DIR", tmp_path / "_auth_registry")
    monkeypatch.setattr(settings, "deepseek_api_key", "synthetic-offline-key")
    monkeypatch.setattr(settings, "qwen_api_key", "synthetic-qwen-key")
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "answer_k", 6)
    monkeypatch.setattr(settings, "answer_max_tokens", 3000)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "verify_condition_align", False)
    monkeypatch.setattr(settings, "agent_function_calling", False)
    monkeypatch.setattr(fe, "connect", fake_connect)
    monkeypatch.setattr(fe, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    return SimpleNamespace(conn=test_db, meta=meta, emb=fake_emb)


# ---------- 1. 手算定点数预留、结算、时间窗与纯统计口径 ----------

def test_hand_calculated_decimal_reserves_settlement_window_and_latency():
    """纯数学与边界核对：期望值全部独立手算，不调用被测函数生成。"""
    # 1) 草案第 5 节示例：输入上界 32768，未命中 1.0/1e6，输出 4.0/1e6
    r_rw = fg.compute_reservation_rmb(
        approved_input_upper_bound=32768, max_tokens=600,
        miss_rate_per_million=Decimal("1.0"), output_rate_per_million=Decimal("4.0"),
    )
    r_ans = fg.compute_reservation_rmb(
        approved_input_upper_bound=32768, max_tokens=3000,
        miss_rate_per_million=Decimal("1.0"), output_rate_per_million=Decimal("4.0"),
    )
    r_trunc = fg.compute_reservation_rmb(
        approved_input_upper_bound=32768, max_tokens=4500,
        miss_rate_per_million=Decimal("1.0"), output_rate_per_million=Decimal("4.0"),
    )
    assert r_rw == Decimal("0.035168")
    assert r_ans == Decimal("0.044768")
    assert r_trunc == Decimal("0.050768")

    # 2) 结算：带合法缓存命中 vs 缓存命中不明按未命中价算
    c_hit, priced_miss_1 = fg.settle_call_cost_rmb(
        prompt_tokens=1000, cache_hit_tokens=400, completion_tokens=100,
        miss_rate_per_million=Decimal("1.0"), hit_rate_per_million=Decimal("0.02"),
        output_rate_per_million=Decimal("4.0"),
    )
    assert c_hit == Decimal("0.001008") and priced_miss_1 is False

    for bad_hit in (None, -1, 1001):
        c_miss, priced_miss = fg.settle_call_cost_rmb(
            prompt_tokens=1000, cache_hit_tokens=bad_hit, completion_tokens=100,
            miss_rate_per_million=Decimal("1.0"), hit_rate_per_million=Decimal("0.02"),
            output_rate_per_million=Decimal("4.0"),
        )
        assert c_miss == Decimal("0.0014") and priced_miss is True

    # 3) 北京时间窗口 19:00 至次日 08:00 前
    assert fg.is_within_beijing_window(datetime(2026, 12, 28, 11, 0, 0, tzinfo=timezone.utc), 19, 8) is True
    assert fg.is_within_beijing_window(datetime(2026, 12, 27, 23, 59, 59, tzinfo=timezone.utc), 19, 8) is True
    assert fg.is_within_beijing_window(BJ_AT_0800_UTC, 19, 8) is False
    assert fg.is_within_beijing_window(BJ_AT_1859_UTC, 19, 8) is False

    # 4) TASKS.md 指定手算延迟：[1, 2, 3, 4, 5, 20] -> 中位数 3.5，最近秩 P95 = 20.0
    sample = [20.0, 1.0, 5.0, 2.0, 4.0, 3.0]
    assert be.median_latency(sample) == 3.5
    assert be.nearest_rank_p95(sample) == 20.0
    assert be.nearest_rank_p95([float(i) for i in range(1, 21)]) == 19.0
    assert be.nearest_rank_p95([float(i) for i in range(1, 22)]) == 20.0


# ---------- 2. 组一：授权唯一性、执行身份、旧入口等价路径与输入范围严格校验 ----------

def test_preflight_default_zero_calls_auth_validation_and_legacy_test_split_blocked(formal_db_env, monkeypatch, tmp_path):
    """组一：默认预检 0 外发；授权唯一绑定（换目录/复制授权/双进程/重复续跑确认全拦截）；
    完整 40 位提交与工作区洁净度核验；split='test' 与公开字段类型严格校验；旧入口 ./test 等价路径读题前拦截。"""
    items = _synthetic_items(2)
    items_path = tmp_path / "frozen.jsonl"
    ds_sha = _write_items_jsonl(items_path, items)
    run_dir = tmp_path / "run1"
    auth_path = _make_auth_file(
        tmp_path / "auth.json",
        dataset_sha256=ds_sha,
        n_items=2,
        index_digest_v2=formal_db_env.meta["digest"],
        run_dir=run_dir,
    )
    counter, _ = _install_counting_http(monkeypatch, [_resp('{"found":true,"answer":"should not send"}')])

    # 1) 不传 execute=True 默认只做预检，0 次外发
    pre = fe.execute_formal_run(
        auth_path=auth_path, items_path=items_path, run_dir=run_dir,
        execute=False, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert pre["mode"] == "preflight_no_send" and pre["llm_requests_sent"] == 0
    assert pre["n_items"] == 2 and pre["n_slots"] == 4
    assert abs(pre["balance"]["a_first"] - pre["balance"]["c_first"]) <= 1
    assert pre["per_call_reserves"] == {
        "rewrite_600_rmb": "0.035168",
        "answer_3000_rmb": "0.044768",
        "answer_retry_4500_rmb": "0.050768",
    }
    assert counter["sent"] == 0

    # 2) 非法授权（含历史 E48、占位符、短前缀提交、放宽时段、缺失 run_dir、非公开、浮点金额等）全部在首次外发前拦截
    bad_auth_cases = [
        {"authorization_id": "E48-history"},
        {"authorization_id": "TBD"},
        {"include_private": True},
        {"index_digest_v2": formal_db_env.meta["digest"][:12]},
        {"model": "qwen3.7-flash"},
        {"max_cost_rmb": 0.6},
        {"dataset_sha256": "0" * 64},
        {"expected_n_items": 3},
        {"expected_commit": "02bdc89"},             # 短前缀拒绝，必须完整 40 位
        {"expected_commit": "1" * 40},              # 40 位提交不匹配
        {"run_dir": None},                          # 缺失 run_dir 强制拒绝
        {"run_dir": str(tmp_path / "other_bound")}, # 绑定目录不匹配
        {"time_window_beijing": {"start_hour": 8, "end_hour": 19}},  # 禁止放宽北京时间窗
        {"time_window_beijing": {"start_hour": 18, "end_hour": 8}},
        {"time_window_beijing": {"start_hour": 19, "end_hour": 9}},
    ]
    for idx_case, ov in enumerate(bad_auth_cases):
        r_bad = tmp_path / f"r_bad_{idx_case}"
        bad_auth = _make_auth_file(
            tmp_path / f"bad_auth_{idx_case}.json",
            dataset_sha256=ds_sha, n_items=2, index_digest_v2=formal_db_env.meta["digest"],
            run_dir=r_bad, overrides=ov,
        )
        with pytest.raises(fg.FormalConfigError):
            fe.execute_formal_run(
                auth_path=bad_auth, items_path=items_path, run_dir=r_bad,
                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
            )

    # 脏代码工作区（HEAD 一致但本地工作区有未提交代码改动）-> 0 次发送拦截
    r_dirty = tmp_path / "r_dirty"
    auth_dirty = _make_auth_file(
        tmp_path / "auth_dirty.json",
        dataset_sha256=ds_sha, n_items=2, index_digest_v2=formal_db_env.meta["digest"], run_dir=r_dirty,
    )
    with pytest.raises(fg.FormalConfigError, match="未提交改动"):
        fe.execute_formal_run(
            auth_path=auth_dirty, items_path=items_path, run_dir=r_dirty,
            execute=True, current_commit=FAKE_COMMIT, workspace_clean=False, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    assert counter["sent"] == 0

    # 3) 非法题集：空集、split='dev'、未审核、重复 ID、private=True、private='true'、access='internal'、非公开证据
    bad_datasets = [
        [],
        [dict(items[0], split="dev")],
        [dict(items[0], reviewed=False)],
        [items[0], dict(items[0])],
        [dict(items[0], private=True)],
        [dict(items[0], private="true", access="internal")],
        [dict(items[0], private="false")],
        [dict(items[0], access="internal")],
        [dict(items[0], evidence=[[{"doc_id": "pub-01", "quote": "q", "access": "private"}]])],
    ]
    for idx_ds, ds in enumerate(bad_datasets):
        p = tmp_path / f"bad_ds_{idx_ds}.jsonl"
        sha = _write_items_jsonl(p, ds)
        r_ds = tmp_path / f"r_ds_{idx_ds}"
        a = _make_auth_file(
            tmp_path / f"auth_ds_{idx_ds}.json",
            dataset_sha256=sha, n_items=max(1, len(ds)), index_digest_v2=formal_db_env.meta["digest"], run_dir=r_ds,
        )
        with pytest.raises(fg.FormalConfigError):
            fe.execute_formal_run(
                auth_path=a, items_path=p, run_dir=r_ds,
                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
            )
    assert counter["sent"] == 0

    # 4) 同一授权只能开一轮：先走合法对照完成（3 次），再测换空目录、复制授权文件、双进程持同授权锁 -> 全部拦截且累计 <= 3
    items_1 = _synthetic_items(1)
    p1 = tmp_path / "one_g1.jsonl"
    sha1 = _write_items_jsonl(p1, items_1)
    seed_a = next(
        s for s in range(1, 50)
        if fe.build_paired_schedule(
            [{"id": "syn-01", "question": items_1[0]["question"], "as_of": None, "private": False}], s
        )[0]["path"] == "A"
    )
    ok_a = _resp('{"found": true, "answer": "CVEC is 105 euros [1]."}')
    rw_c = _resp('{"queries": [{"en": "CVEC fee"}]}')
    ok_c = _resp('{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [1]."}')

    once_dir_1 = tmp_path / "once_dir_1"
    auth_once = _make_auth_file(
        tmp_path / "auth_once.json",
        dataset_sha256=sha1, n_items=1, index_digest_v2=formal_db_env.meta["digest"],
        run_dir=once_dir_1, max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a,
    )
    cnt1, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    r1 = fe.execute_formal_run(
        auth_path=auth_once, items_path=p1, run_dir=once_dir_1,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert r1["status"] == "completed" and cnt1["sent"] == 3

    # 4a) 同一授权换空目录 -> 0 次发送拦截
    cnt2, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    with pytest.raises(fg.FormalConfigError, match="run_dir|已绑定其他运行目录"):
        fe.execute_formal_run(
            auth_path=auth_once, items_path=p1, run_dir=tmp_path / "once_dir_2",
            execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    # 4b) 复制授权文件到新路径再换空目录 -> 0 次发送拦截
    copied_auth = tmp_path / "auth_once_copy.json"
    shutil.copy2(auth_once, copied_auth)
    with pytest.raises(fg.FormalConfigError, match="run_dir|已绑定其他运行目录"):
        fe.execute_formal_run(
            auth_path=copied_auth, items_path=p1, run_dir=tmp_path / "once_dir_3",
            execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    assert cnt2["sent"] == 0 and (cnt1["sent"] + cnt2["sent"]) == 3

    # 4c) 双进程并发争用同一 authorization_id -> FormalLockError 且 0 次发送
    race_dir = tmp_path / "race_dir_b"
    auth_race = _make_auth_file(
        tmp_path / "auth_race.json",
        dataset_sha256=sha1, n_items=1, index_digest_v2=formal_db_env.meta["digest"],
        run_dir=race_dir, max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a,
    )
    race_auth_id = json.loads(auth_race.read_text(encoding="utf-8"))["authorization_id"]
    race_lock_file = fg.auth_registry_dir() / f"{hashlib.sha256(race_auth_id.encode('utf-8')).hexdigest()}.lock"
    race_lock_file.parent.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(
        [
            sys.executable, "-c",
            "import fcntl,os,sys,time; "
            "fd=os.open(sys.argv[1], os.O_CREAT|os.O_RDWR, 0o600); "
            "fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB); "
            "print('LOCKED', flush=True); time.sleep(10)",
            str(race_lock_file),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "LOCKED"
        cnt_race, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
        with pytest.raises(fg.FormalLockError):
            fe.execute_formal_run(
                auth_path=auth_race, items_path=p1, run_dir=race_dir,
                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
            )
        assert cnt_race["sent"] == 0
    finally:
        holder.terminate()
        holder.wait(timeout=5)

    # 5) 旧入口 evals.run_answer 拦截 test 及所有等价路径别名（读题前拦截，load 绝不被调用）
    visited: list[str] = []
    monkeypatch.setattr(ra, "load", lambda *a, **kw: (visited.append(a[0]) or []))
    for alias in ("test", "./test", "../evals/test", "private/test", "TEST", "test.jsonl"):
        monkeypatch.setattr(sys, "argv", ["run_answer", alias, "--single-turn", "A", "--index-digest", "a" * 64])
        with pytest.raises(SystemExit):
            ra.main()
    assert visited == []


# ---------- 3. 组二：逐次预留、协议与用量异常即停、改写/生成失败拦截及合法空变体保留 ----------

def test_per_request_budget_retries_shared_ac_cap_exact_boundary_and_truncation(formal_db_env, monkeypatch, tmp_path):
    """项 3–4 与组二：逐次预留、A/C 共用预算、1e-8 边界、截断提额、
    超上界用量/total_tokens 不符/异常 finish_reason/C 改写坏 JSON/A 两次格式失败即停，以及合法空变体保留。"""
    items_1 = _synthetic_items(1)
    p1 = tmp_path / "one.jsonl"
    sha1 = _write_items_jsonl(p1, items_1)

    seed_a_first = next(
        s for s in range(1, 50)
        if fe.build_paired_schedule(
            [{"id": "syn-01", "question": items_1[0]["question"], "as_of": None, "private": False}], s
        )[0]["path"] == "A"
    )
    seed_c_first = next(
        s for s in range(1, 50)
        if fe.build_paired_schedule(
            [{"id": "syn-01", "question": items_1[0]["question"], "as_of": None, "private": False}], s
        )[0]["path"] == "C"
    )

    ok_a = _resp('{"found": true, "answer": "CVEC is 105 euros [1]."}')
    broken_a = _resp("not valid json")
    broken_no_usage = _resp("not valid json", include_usage=False)
    rw_c = _resp('{"queries": [{"en": "CVEC student contribution fee"}]}')
    rw_c_nousage = _resp('{"queries": [{"en": "CVEC student contribution fee"}]}', include_usage=False)
    ok_c = _resp('{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [1]."}')

    # (0) 合法正常对照：3 次发送、status=completed、费用 0.0042
    a_ctrl = _make_auth_file(tmp_path / "a_ctrl.json", dataset_sha256=sha1, n_items=1,
                             index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_ctrl",
                             max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    res_ctrl = fe.execute_formal_run(auth_path=a_ctrl, items_path=p1, run_dir=tmp_path / "r_ctrl",
                                     execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 3 and res_ctrl["status"] == "completed" and res_ctrl["inspection"]["known_cost_rmb"] == "0.0042"

    # (a) A 首答坏 JSON 后重试：仅限 1 次 -> 只发 1 次，重试被发送前阻断
    r_a_cnt1 = tmp_path / "r_a_cnt1"
    a_retry1 = _make_auth_file(tmp_path / "a1.json", dataset_sha256=sha1, n_items=1,
                               index_digest_v2=formal_db_env.meta["digest"], run_dir=r_a_cnt1,
                               max_calls=1, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [broken_a, ok_a])
    res = fe.execute_formal_run(auth_path=a_retry1, items_path=p1, run_dir=r_a_cnt1,
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1
    assert res["status"] == "stopped" and res["stopped_reason"] == "max_calls_reached:1/1"
    assert res["inspection"]["completed_slots"] == 0 and res["inspection"]["half_completed_slot_count"] == 1
    assert fg.inspect_run_dir(r_a_cnt1).half_completed_slots == ["syn-01::A"]

    # (b) A 首答坏 JSON 且无 usage -> 立即停发，不发第 2 次重试，保留预留 0.044768
    a_unk = _make_auth_file(tmp_path / "a_unk.json", dataset_sha256=sha1, n_items=1,
                            index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_a_unk",
                            max_calls=5, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [broken_no_usage, ok_a])
    res = fe.execute_formal_run(auth_path=a_unk, items_path=p1, run_dir=tmp_path / "r_a_unk",
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1
    assert res["status"] == "stopped" and res["stopped_reason"] == "unknown_or_invalid_usage"
    assert res["inspection"]["retained_reserve_rmb"] == "0.044768"

    # (c) C 改写后生成：仅限 1 次 -> 只发改写 1 次，生成前阻断
    r_c_cnt1 = tmp_path / "r_c_cnt1"
    c_cnt1 = _make_auth_file(tmp_path / "c1.json", dataset_sha256=sha1, n_items=1,
                             index_digest_v2=formal_db_env.meta["digest"], run_dir=r_c_cnt1,
                             max_calls=1, max_cost_rmb="1.0", execution_seed=seed_c_first)
    cnt, _ = _install_counting_http(monkeypatch, [rw_c, ok_c])
    res = fe.execute_formal_run(auth_path=c_cnt1, items_path=p1, run_dir=r_c_cnt1,
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1 and res["status"] == "stopped" and res["stopped_reason"] == "max_calls_reached:1/1"
    assert fg.inspect_run_dir(r_c_cnt1).half_completed_slots == ["syn-01::C"]

    # (d) C 改写无 usage -> 立即停发，绝不走术语表回退继续发生成请求
    c_unk = _make_auth_file(tmp_path / "c_unk.json", dataset_sha256=sha1, n_items=1,
                            index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_c_unk",
                            max_calls=5, max_cost_rmb="1.0", execution_seed=seed_c_first)
    cnt, _ = _install_counting_http(monkeypatch, [rw_c_nousage, ok_c])
    res = fe.execute_formal_run(auth_path=c_unk, items_path=p1, run_dir=tmp_path / "r_c_unk",
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1 and res["status"] == "stopped" and res["stopped_reason"] == "unknown_or_invalid_usage"
    assert res["inspection"]["retained_reserve_rmb"] == "0.035168"

    # (e) C 改写超时 -> LLMGuardStop 穿透 rewrite_uncached 的 except LLMError，0 次生成调用
    c_to = _make_auth_file(tmp_path / "c_to.json", dataset_sha256=sha1, n_items=1,
                           index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_c_to",
                           max_calls=5, max_cost_rmb="1.0", execution_seed=seed_c_first)
    cnt, _ = _install_counting_http(monkeypatch, [httpx.ReadTimeout("rw timeout"), ok_c])
    res = fe.execute_formal_run(auth_path=c_to, items_path=p1, run_dir=tmp_path / "r_c_to",
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1 and res["stopped_reason"] == "request_error:ReadTimeout"

    # (f) A、C 共用上限 max_calls=2（A 先、C 后）：A 完成落盘，C 改写后在生成前停发，且返回值严禁泄露 syn-01
    r_shared = tmp_path / "r_ac_shared"
    ac_shared = _make_auth_file(tmp_path / "ac2.json", dataset_sha256=sha1, n_items=1,
                                index_digest_v2=formal_db_env.meta["digest"], run_dir=r_shared,
                                max_calls=2, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    res = fe.execute_formal_run(auth_path=ac_shared, items_path=p1, run_dir=r_shared,
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 2 and res["stopped_reason"] == "max_calls_reached:2/2"
    assert "syn-01" not in json.dumps(res, ensure_ascii=False)
    assert "::C" not in json.dumps(res, ensure_ascii=False)
    # 详细诊断隔离在 owner_diagnostics/ 中
    diag = json.loads((r_shared / "owner_diagnostics" / "run_diagnostics_owner_only.json").read_text(encoding="utf-8"))
    assert diag["stopped_slot"]["slot_id"] == "syn-01::C"
    insp = fg.inspect_run_dir(r_shared)
    assert list(insp.completed_slots.keys()) == ["syn-01::A"] and insp.half_completed_slots == ["syn-01::C"]

    # (g) 差 1e-8 元（0.04476799）-> 0 次发送；刚好够（0.044768）-> 2 次后在 C 生成前停发
    a_short1 = _make_auth_file(tmp_path / "a_short.json", dataset_sha256=sha1, n_items=1,
                               index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_short1",
                               max_calls=5, max_cost_rmb="0.04476799", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [ok_a])
    res = fe.execute_formal_run(auth_path=a_short1, items_path=p1, run_dir=tmp_path / "r_short1",
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 0 and res["stopped_reason"].startswith("max_cost_reserve_exceeded")

    a_exact1 = _make_auth_file(tmp_path / "a_exact.json", dataset_sha256=sha1, n_items=1,
                               index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_exact1",
                               max_calls=5, max_cost_rmb="0.044768", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    res = fe.execute_formal_run(auth_path=a_exact1, items_path=p1, run_dir=tmp_path / "r_exact1",
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 2 and res["inspection"]["completed_slots"] == 1
    assert res["inspection"]["known_cost_rmb"] == "0.0028"
    assert res["stopped_reason"].startswith("max_cost_reserve_exceeded")

    # (h) 截断重试提高输出上限（3000 -> 4500）：差 1e-8 元阻断，恰好够放行并计入 call_breakdown.format_retry=1
    trunc_resp = _resp('{"found": true', prompt=1000, hit=0, completion=3000, finish_reason="length")
    a_tr_short = _make_auth_file(tmp_path / "a_tr_short.json", dataset_sha256=sha1, n_items=1,
                                 index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_tr_short",
                                 max_calls=2, max_cost_rmb="0.06376799", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [trunc_resp, ok_a])
    res = fe.execute_formal_run(auth_path=a_tr_short, items_path=p1, run_dir=tmp_path / "r_tr_short",
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1 and res["stopped_reason"].startswith("max_cost_reserve_exceeded")

    r_tr_ok = tmp_path / "r_tr_exact"
    a_tr_exact = _make_auth_file(tmp_path / "a_tr_exact.json", dataset_sha256=sha1, n_items=1,
                                 index_digest_v2=formal_db_env.meta["digest"], run_dir=r_tr_ok,
                                 max_calls=2, max_cost_rmb="0.063768", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [trunc_resp, ok_a])
    res = fe.execute_formal_run(auth_path=a_tr_exact, items_path=p1, run_dir=r_tr_ok,
                                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 2
    assert cnt["bodies"][0]["body"]["max_tokens"] == 3000 and cnt["bodies"][0]["body"]["temperature"] == 0.0
    assert cnt["bodies"][1]["body"]["max_tokens"] == 4500 and cnt["bodies"][1]["body"]["temperature"] == 0.2
    insp_tr = fg.inspect_run_dir(r_tr_ok)
    assert "syn-01::A" in insp_tr.completed_slots and insp_tr.known_cost_rmb == Decimal("0.0144")
    assert insp_tr.call_breakdown == {
        "query_rewrite": 0, "answer_initial": 1, "format_retry": 1, "supplement_answer": 0, "targeted_rewrite": 0,
    }

    # (i) 组二全部异常响应与失败停止反例（逐一仅改目标条件，均不得继续发下一请求）
    r_tok = tmp_path / "r_tok"
    a_tok = _make_auth_file(tmp_path / "a_tok.json", dataset_sha256=sha1, n_items=1,
                            index_digest_v2=formal_db_env.meta["digest"], run_dir=r_tok,
                            max_calls=5, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [_resp('{"found":true,"answer":"ok [1]."}', prompt=40000, completion=3200), rw_c, ok_c])
    res_tok = fe.execute_formal_run(auth_path=a_tok, items_path=p1, run_dir=r_tok,
                                    execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1 and res_tok["status"] == "stopped"
    assert res_tok["stopped_reason"].startswith("prompt_tokens_exceeded_upper_bound")
    assert res_tok["inspection"]["known_cost_rmb"] == "0" and res_tok["inspection"]["retained_reserve_rmb"] == "0.044768"
    s_rec_tok = fg.inspect_run_dir(r_tok).settled_by_seq[1]
    assert s_rec_tok["raw_usage"]["prompt_tokens"] == 40000 and s_rec_tok["raw_usage"]["completion_tokens"] == 3200
    assert s_rec_tok["usage_trusted"] is False

    r_tot = tmp_path / "r_tot"
    a_tot = _make_auth_file(tmp_path / "a_tot.json", dataset_sha256=sha1, n_items=1,
                            index_digest_v2=formal_db_env.meta["digest"], run_dir=r_tot,
                            max_calls=5, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [_resp('{"found":true,"answer":"ok [1]."}', total_tokens=12), rw_c, ok_c])
    res_tot = fe.execute_formal_run(auth_path=a_tot, items_path=p1, run_dir=r_tot,
                                    execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1 and res_tot["status"] == "stopped" and res_tot["stopped_reason"].startswith("total_tokens_mismatch")
    assert res_tot["inspection"]["retained_reserve_rmb"] == "0.044768"
    assert fg.inspect_run_dir(r_tot).settled_by_seq[1]["raw_usage"]["total_tokens"] == 12

    a_fin = _make_auth_file(tmp_path / "a_fin.json", dataset_sha256=sha1, n_items=1,
                            index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_fin",
                            max_calls=5, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [_resp('{"found":true,"answer":"ok [1]."}', finish_reason="content_filter"), rw_c, ok_c])
    res_fin = fe.execute_formal_run(auth_path=a_fin, items_path=p1, run_dir=tmp_path / "r_fin",
                                    execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1 and res_fin["status"] == "stopped" and "content_filter" in res_fin["stopped_reason"]
    assert res_fin["inspection"]["known_cost_rmb"] == "0.0014" and res_fin["inspection"]["retained_reserve_rmb"] == "0"

    r_rwbad = tmp_path / "r_rwbad"
    a_rwbad = _make_auth_file(tmp_path / "a_rwbad.json", dataset_sha256=sha1, n_items=1,
                              index_digest_v2=formal_db_env.meta["digest"], run_dir=r_rwbad,
                              max_calls=5, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [ok_a, broken_a, ok_c])
    res_rwbad = fe.execute_formal_run(auth_path=a_rwbad, items_path=p1, run_dir=r_rwbad,
                                      execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 2 and res_rwbad["status"] == "stopped"
    assert res_rwbad["stopped_reason"].startswith("formal_rewrite_failed")
    insp_rwb = fg.inspect_run_dir(r_rwbad)
    assert insp_rwb.status == "failed_slot" and "syn-01::C" in insp_rwb.failed_slots and "syn-01::C" not in insp_rwb.completed_slots

    r_genbad = tmp_path / "r_genbad"
    a_genbad = _make_auth_file(tmp_path / "a_genbad.json", dataset_sha256=sha1, n_items=1,
                               index_digest_v2=formal_db_env.meta["digest"], run_dir=r_genbad,
                               max_calls=6, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [broken_a, broken_a, rw_c, ok_c])
    res_genbad = fe.execute_formal_run(auth_path=a_genbad, items_path=p1, run_dir=r_genbad,
                                       execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 2 and res_genbad["status"] == "stopped" and res_genbad["stopped_reason"] == "formal_generation_failed"
    insp_gb = fg.inspect_run_dir(r_genbad)
    assert insp_gb.status == "failed_slot" and "syn-01::A" in insp_gb.failed_slots and "syn-01::A" not in insp_gb.completed_slots
    with pytest.raises(be.BlindEvalError):
        be.export_blind_pack(run_dir=r_genbad, blind_dir=tmp_path / "b_genbad", items_path=p1, blind_seed=777)

    rw_same_as_q = _resp(json.dumps({"queries": [{"en": items_1[0]["question"]}]}))
    ok_c_plain = _resp('{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "According to the document, the rule applies [1]."}')
    r_ev = tmp_path / "r_empty_var"
    a_empty_var = _make_auth_file(tmp_path / "a_empty_var.json", dataset_sha256=sha1, n_items=1,
                                  index_digest_v2=formal_db_env.meta["digest"], run_dir=r_ev,
                                  max_calls=5, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [ok_a, rw_same_as_q, ok_c_plain])
    res_ev = fe.execute_formal_run(auth_path=a_empty_var, items_path=p1, run_dir=r_ev,
                                   execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 3 and res_ev["status"] == "completed"
    slot_c_ev = fg.inspect_run_dir(r_ev).completed_slots["syn-01::C"]
    assert slot_c_ev["live_rewrite_used"] is True and slot_c_ev["live_rewrite_status"] == "succeeded_empty_variants"

    # (j) 时间窗外（北京时间 08:00）与返回异名模型均拦截停发（异名模型计未知预留，不入可信结算）
    a_tw = _make_auth_file(tmp_path / "a_tw.json", dataset_sha256=sha1, n_items=1,
                           index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_tw",
                           max_calls=5, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [ok_a])
    res_tw = fe.execute_formal_run(auth_path=a_tw, items_path=p1, run_dir=tmp_path / "r_tw",
                                   execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_AT_0800_UTC)
    assert cnt["sent"] == 0 and res_tw["stopped_reason"] == "outside_beijing_time_window"

    a_mm = _make_auth_file(tmp_path / "a_mm.json", dataset_sha256=sha1, n_items=1,
                           index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_mm",
                           max_calls=5, max_cost_rmb="1.0", execution_seed=seed_a_first)
    cnt, _ = _install_counting_http(monkeypatch, [_resp('{"found":true,"answer":"ok [1]."}', model="unexpected-model"), ok_c])
    res_mm = fe.execute_formal_run(auth_path=a_mm, items_path=p1, run_dir=tmp_path / "r_mm",
                                   execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC)
    assert cnt["sent"] == 1 and res_mm["stopped_reason"] == "served_model_mismatch:unexpected-model"
    assert res_mm["inspection"]["known_cost_rmb"] == "0" and res_mm["inspection"]["retained_reserve_rmb"] == "0.044768"


# ---------- 4. 写盘失败、三种中断恢复场景、续跑防复套、跨会话墙钟与双进程锁争用 ----------

def test_fault_injection_recovery_states_and_dual_process_lock(formal_db_env, monkeypatch, tmp_path):
    """项 5 与组一/三：待结写盘失败发 0 次；未结中断、半完成题位均禁止自动重放；
    干净恢复需独立续跑确认且不可反复套用，恢复时不拿最后会话冒充整轮墙钟；双进程锁争用零发送。"""
    items = _synthetic_items(1)
    p1 = tmp_path / "one.jsonl"
    sha1 = _write_items_jsonl(p1, items)
    seed_a_first = next(
        s for s in range(1, 50)
        if fe.build_paired_schedule(
            [{"id": "syn-01", "question": items[0]["question"], "as_of": None, "private": False}], s
        )[0]["path"] == "A"
    )
    ok_a = _resp('{"found": true, "answer": "CVEC is 105 euros [1]."}')
    rw_c = _resp('{"queries": [{"en": "CVEC student contribution fee"}]}')
    ok_c = _resp('{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [1]."}')

    # 1) 待结流水写盘失败 -> 发送 0 次
    auth_df = _make_auth_file(tmp_path / "auth_df.json", dataset_sha256=sha1, n_items=1,
                              index_digest_v2=formal_db_env.meta["digest"], run_dir=tmp_path / "r_diskfail",
                              max_calls=10, max_cost_rmb="1.0", execution_seed=seed_a_first)

    def fail_pending(kind: str, rec: dict):
        if kind == "pending":
            raise OSError("simulated disk full on pending")

    cnt, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    res_fail = fe.execute_formal_run(
        auth_path=auth_df, items_path=p1, run_dir=tmp_path / "r_diskfail",
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC, write_hook=fail_pending,
    )
    assert cnt["sent"] == 0 and res_fail["stopped_reason"] == "ledger_pending_write_failed"

    # 2) 发出后未结即中断（pending 有 req_seq=1，settled 为空）-> 拒绝自动重放，0 次发送
    r_unsettled = tmp_path / "r_unsettled"
    auth_un = _make_auth_file(tmp_path / "auth_un.json", dataset_sha256=sha1, n_items=1,
                              index_digest_v2=formal_db_env.meta["digest"], run_dir=r_unsettled,
                              max_calls=10, max_cost_rmb="1.0", execution_seed=seed_a_first,
                              resume_authorization_id="RESUME-UN-01")
    cnt, _ = _install_counting_http(monkeypatch, [ok_a])

    def kill_on_settled(kind: str, rec: dict):
        if kind == "settled":
            raise OSError("simulated crash before settled")

    fe.execute_formal_run(
        auth_path=auth_un, items_path=p1, run_dir=r_unsettled,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC, write_hook=kill_on_settled,
    )
    assert cnt["sent"] == 1
    insp_un = fg.inspect_run_dir(r_unsettled, expected_auth=fg.FormalAuthorization.load(auth_un))
    assert insp_un.status == "unsettled_pending_requests" and insp_un.recoverable is False
    assert insp_un.unsettled_seqs == [1] and insp_un.retained_reserve_rmb == Decimal("0.044768")

    cnt_re, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    with pytest.raises(fg.FormalRecoveryError, match="不可自动恢复"):
        fe.execute_formal_run(
            auth_path=auth_un, items_path=p1, run_dir=r_unsettled,
            resume=True, resume_confirm="RESUME-UN-01", execute=True,
            current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    assert cnt_re["sent"] == 0

    # 3) 结算后题位未完成（半完成题位）-> 拒绝自动重放，0 次发送
    r_half = tmp_path / "r_half"
    auth_half = _make_auth_file(tmp_path / "auth_half.json", dataset_sha256=sha1, n_items=1,
                                index_digest_v2=formal_db_env.meta["digest"], run_dir=r_half,
                                max_calls=10, max_cost_rmb="1.0", execution_seed=seed_a_first,
                                resume_authorization_id="RESUME-HALF-01")
    cnt, _ = _install_counting_http(monkeypatch, [ok_a])

    def crash_on_completed(kind: str, rec: dict):
        if kind == "completed":
            raise OSError("simulated crash before completed")

    fe.execute_formal_run(
        auth_path=auth_half, items_path=p1, run_dir=r_half,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC, write_hook=crash_on_completed,
    )
    insp_half = fg.inspect_run_dir(r_half, expected_auth=fg.FormalAuthorization.load(auth_half))
    assert insp_half.status == "half_completed_slot" and insp_half.recoverable is False
    assert insp_half.half_completed_slots == ["syn-01::A"]

    cnt_re2, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    with pytest.raises(fg.FormalRecoveryError, match="不可自动恢复"):
        fe.execute_formal_run(
            auth_path=auth_half, items_path=p1, run_dir=r_half,
            resume=True, resume_confirm="RESUME-HALF-01", execute=True,
            current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    assert cnt_re2["sent"] == 0

    # 4) 题位完成后在下一题位开始前因时间窗干净停止 -> 续跑不可反复套用同一 resume_confirm，且不拿最后会话冒充整轮墙钟
    items_2 = _synthetic_items(2)
    p2 = tmp_path / "two_res.jsonl"
    sha2 = _write_items_jsonl(p2, items_2)
    seed_2 = next(
        s for s in range(1, 50)
        if fe.build_paired_schedule(
            [{"id": it["id"], "question": it["question"], "as_of": it.get("as_of"), "private": False} for it in items_2], s
        )[0]["path"] == "A"
    )
    sched_2 = fe.build_paired_schedule(
        [{"id": it["id"], "question": it["question"], "as_of": it.get("as_of"), "private": False} for it in items_2], seed_2
    )
    r_clean = tmp_path / "r_clean"
    auth_clean = _make_auth_file(tmp_path / "auth_clean.json", dataset_sha256=sha2, n_items=2,
                                 index_digest_v2=formal_db_env.meta["digest"], run_dir=r_clean,
                                 max_calls=10, max_cost_rmb="1.0", execution_seed=seed_2,
                                 resume_authorization_id="RESUME-SYN-01")
    # 第 1 个题位（A，1 次调用）在窗内，第 2 个题位开始前即遇 08:00
    clock_ticks = iter([BJ_IN_WINDOW_UTC] * 5 + [BJ_AT_0800_UTC] * 5)
    cnt1, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    res_part = fe.execute_formal_run(
        auth_path=auth_clean, items_path=p2, run_dir=r_clean,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: next(clock_ticks, BJ_AT_0800_UTC),
    )
    assert cnt1["sent"] == 1 and res_part["stopped_reason"] == "outside_beijing_time_window"
    insp_clean = fg.inspect_run_dir(r_clean, expected_auth=fg.FormalAuthorization.load(auth_clean))
    assert insp_clean.status == "clean_resumable" and insp_clean.recoverable is True

    # 4a) 重复 run --execute 被拒；缺少续跑确认被拒；均 0 次发送
    cnt_dup, _ = _install_counting_http(monkeypatch, [ok_a])
    with pytest.raises(fg.FormalRecoveryError):
        fe.execute_formal_run(
            auth_path=auth_clean, items_path=p2, run_dir=r_clean,
            resume=False, execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    with pytest.raises(fg.FormalRecoveryError, match="resume-confirm|确认"):
        fe.execute_formal_run(
            auth_path=auth_clean, items_path=p2, run_dir=r_clean,
            resume=True, resume_confirm="", execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    assert cnt_dup["sent"] == 0

    # 4b) 第一次续跑（用 RESUME-SYN-01）完成第 2 个题位后再次遇 08:00 干净停下
    slot2_resps = [ok_a] if sched_2[1]["path"] == "A" else [rw_c, ok_c]
    cnt_r1, _ = _install_counting_http(monkeypatch, slot2_resps + [ok_a, rw_c, ok_c])
    res_mid = fe.execute_formal_run(
        auth_path=auth_clean, items_path=p2, run_dir=r_clean,
        resume=True, resume_confirm="RESUME-SYN-01", execute=True,
        current_commit=FAKE_COMMIT,
        clock=lambda: BJ_IN_WINDOW_UTC if len(fg._read_jsonl_strict(r_clean / "slots_completed.jsonl")) < 2 else BJ_AT_0800_UTC,
    )
    assert cnt_r1["sent"] == len(slot2_resps) and res_mid["stopped_reason"] == "outside_beijing_time_window"
    assert fg.inspect_run_dir(r_clean).status == "clean_resumable"

    # 4c) 再次套用同一个 RESUME-SYN-01 -> 立即被拒且 0 次发送！
    cnt_reuse, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    with pytest.raises(fg.FormalRecoveryError, match="已使用过|禁止反复套用"):
        fe.execute_formal_run(
            auth_path=auth_clean, items_path=p2, run_dir=r_clean,
            resume=True, resume_confirm="RESUME-SYN-01", execute=True,
            current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    assert cnt_reuse["sent"] == 0

    # 4d) 负责人另行签署新续跑确认 RESUME-SYN-02 后完成剩余 2 个题位
    auth_doc = json.loads(auth_clean.read_text(encoding="utf-8"))
    auth_doc["resume_authorization_id"] = "RESUME-SYN-02"
    auth_clean.write_text(json.dumps(auth_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    rem_resps = []
    for sl in sched_2[2:]:
        rem_resps.extend([ok_a] if sl["path"] == "A" else [rw_c, ok_c])
    cnt_r2, _ = _install_counting_http(monkeypatch, rem_resps)
    res_done = fe.execute_formal_run(
        auth_path=auth_clean, items_path=p2, run_dir=r_clean,
        resume=True, resume_confirm="RESUME-SYN-02", execute=True,
        current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert cnt_r2["sent"] == len(rem_resps) and res_done["status"] == "completed"
    assert res_done["resumed"] is True and res_done["sessions_count"] == 3
    # 恢复后不拿最后会话耗时冒充整轮墙钟
    assert res_done["wall_clock_seconds"] is None
    assert res_done["total_active_wall_seconds"] >= res_done["last_session_wall_seconds"]
    assert res_done["inspection"]["calls_used"] == 6
    assert res_done["inspection"]["known_cost_rmb"] == "0.0084"  # 6 * 0.0014

    # 5) 真实双进程锁争用：子进程持有 run.lock 时父进程启动立即抛 FormalLockError 且 0 次发送
    r_lock = tmp_path / "r_lock"
    r_lock.mkdir()
    auth_lk = _make_auth_file(tmp_path / "auth_lk.json", dataset_sha256=sha1, n_items=1,
                              index_digest_v2=formal_db_env.meta["digest"], run_dir=r_lock,
                              max_calls=10, max_cost_rmb="1.0", execution_seed=seed_a_first)
    holder = subprocess.Popen(
        [
            sys.executable, "-c",
            "import fcntl,os,sys,time; "
            "fd=os.open(sys.argv[1], os.O_CREAT|os.O_RDWR, 0o600); "
            "fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB); "
            "print('LOCKED', flush=True); time.sleep(10)",
            str(r_lock / "run.lock"),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "LOCKED"
        cnt_lk, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
        with pytest.raises(fg.FormalLockError):
            fe.execute_formal_run(
                auth_path=auth_lk, items_path=p1, run_dir=r_lock,
                execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
            )
        assert cnt_lk["sent"] == 0
    finally:
        holder.terminate()
        holder.wait(timeout=5)


# ---------- 5. 组三：完成封签、末次索引变化、账本/计时篡改、删终态与合法零请求拒答 ----------

def test_group3_completion_seal_index_change_ledger_tampering_and_zero_call_refusal(formal_db_env, monkeypatch, tmp_path):
    """组三：末次索引变化不得返回 completed 或导出；删终态/删流水/改结算额/改计时全部拦截；合法零请求拒答正常通过。"""
    items = _synthetic_items(1)
    p1 = tmp_path / "one_g3.jsonl"
    sha1 = _write_items_jsonl(p1, items)
    seed_a = next(
        s for s in range(1, 50)
        if fe.build_paired_schedule(
            [{"id": "syn-01", "question": items[0]["question"], "as_of": None, "private": False}], s
        )[0]["path"] == "A"
    )
    ok_a = _resp('{"found": true, "answer": "CVEC is 105 euros [1]."}')
    rw_c = _resp('{"queries": [{"en": "CVEC fee"}]}')
    ok_c = _resp('{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [1]."}')

    # 1) 末次索引不符 -> status='stopped', index_unchanged=False, export/reveal 均拒绝
    r_idx = tmp_path / "r_idx"
    auth_idx = _make_auth_file(tmp_path / "auth_idx.json", dataset_sha256=sha1, n_items=1,
                               index_digest_v2=formal_db_env.meta["digest"], run_dir=r_idx,
                               max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a)
    monkeypatch.setattr(fe, "compute_index_digest", lambda *a, **kw: "b" * 64)
    cnt_i, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    res_idx = fe.execute_formal_run(
        auth_path=auth_idx, items_path=p1, run_dir=r_idx,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert cnt_i["sent"] == 3 and res_idx["index_unchanged"] is False
    assert res_idx["status"] == "stopped" and res_idx["stopped_reason"] == "post_index_digest_mismatch"
    assert fg.inspect_run_dir(r_idx).status == "completion_unverified"
    with pytest.raises(be.BlindEvalError):
        be.export_blind_pack(run_dir=r_idx, blind_dir=tmp_path / "b_idx", items_path=p1, blind_seed=321)

    # 恢复真实 compute_index_digest，建立一份合法完成基准目录，随后逐一注入组三篡改反例
    monkeypatch.undo()
    @contextmanager
    def fake_connect():
        yield formal_db_env.conn

    monkeypatch.setattr(fg, "_AUTH_REGISTRY_DIR", tmp_path / "_auth_registry_g3")
    monkeypatch.setattr(settings, "deepseek_api_key", "synthetic-offline-key")
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "answer_k", 6)
    monkeypatch.setattr(settings, "answer_max_tokens", 3000)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "verify_condition_align", False)
    monkeypatch.setattr(settings, "agent_function_calling", False)
    monkeypatch.setattr(fe, "connect", fake_connect)
    monkeypatch.setattr(fe, "get_embedder", lambda m: formal_db_env.emb)

    r_base = tmp_path / "r_base"
    auth_ok = _make_auth_file(tmp_path / "auth_ok.json", dataset_sha256=sha1, n_items=1,
                              index_digest_v2=formal_db_env.meta["digest"], run_dir=r_base,
                              max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a)
    cnt_ok, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    res_ok = fe.execute_formal_run(
        auth_path=auth_ok, items_path=p1, run_dir=r_base,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert cnt_ok["sent"] == 3 and res_ok["status"] == "completed" and fg.inspect_run_dir(r_base).status == "completed"

    # 2) 删除 run_status_latest.json -> inspect_run_dir 返回 completion_unverified，export 拒绝
    r_nostat = tmp_path / "r_nostat"
    shutil.copytree(r_base, r_nostat)
    (r_nostat / "run_status_latest.json").unlink()
    assert fg.inspect_run_dir(r_nostat).status == "completion_unverified"
    with pytest.raises(be.BlindEvalError):
        be.export_blind_pack(run_dir=r_nostat, blind_dir=tmp_path / "b_nostat", items_path=p1, blind_seed=322)

    # 3) 删除两份请求流水（ledger_pending.jsonl + ledger_settled.jsonl）-> FormalRecoveryError，拒绝发布
    r_nolog = tmp_path / "r_nolog"
    shutil.copytree(r_base, r_nolog)
    (r_nolog / "ledger_pending.jsonl").unlink()
    (r_nolog / "ledger_settled.jsonl").unlink()
    with pytest.raises(fg.FormalRecoveryError):
        fg.inspect_run_dir(r_nolog)
    with pytest.raises(fg.FormalRecoveryError):
        be.export_blind_pack(run_dir=r_nolog, blind_dir=tmp_path / "b_nolog", items_path=p1, blind_seed=323)

    # 4) 篡改一笔结算金额（0.0014 -> 0.00000000）-> 独立复算直接报错，拒绝导出/揭晓
    r_badbill = tmp_path / "r_badbill"
    shutil.copytree(r_base, r_badbill)
    sf = r_badbill / "ledger_settled.jsonl"
    srows = [json.loads(l) for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()]
    srows[0]["cost_rmb"] = "0.00000000"
    _write_items_jsonl(sf, srows)
    with pytest.raises(fg.FormalRecoveryError, match="结算金额与原始用量复算不符"):
        fg.inspect_run_dir(r_badbill)

    # 5) 篡改已完成题位 timing（改为 99 秒）-> 既在完成前先导出/锁分/真实抽查/终锁，再改 timing -> reveal 拒绝
    r_badtime = tmp_path / "r_badtime"
    shutil.copytree(r_base, r_badtime)
    b_time = tmp_path / "b_time"
    be.export_blind_pack(run_dir=r_badtime, blind_dir=b_time, items_path=p1, blind_seed=324)
    for bid in ("B-001", "B-002"):
        be.record_score(blind_dir=b_time, blind_id=bid, label="strict", reason="ok", doc_location="p.1")
    be.lock_initial_scores(b_time)
    be.sample_audit_items(b_time, audit_seed=55)
    _complete_blind_audit(b_time)
    be.lock_final_scores(b_time, owner_confirm=True)
    # 单独篡改 slots_completed.jsonl 的 timing
    cf = r_badtime / "slots_completed.jsonl"
    crows = [json.loads(l) for l in cf.read_text(encoding="utf-8").splitlines() if l.strip()]
    crows[0]["timing"] = {"retrieve": 90, "generate": 9}
    _write_items_jsonl(cf, crows)
    with pytest.raises(fg.FormalRecoveryError):
        be.reveal_and_summarize(run_dir=r_badtime, blind_dir=b_time, owner_confirm=True, items_path=p1)

    # 6) 合法零请求拒答单测（Path A 检索零命中 -> 0 次 LLM 调用，found=False, error=None，正常完成并通过核账与揭晓）
    import app.agent.single_turn as st_mod
    monkeypatch.setattr(st_mod, "vector_search", lambda *a, **kw: [])
    r_zero = tmp_path / "r_zero"
    auth_zero = _make_auth_file(tmp_path / "auth_zero.json", dataset_sha256=sha1, n_items=1,
                                index_digest_v2=formal_db_env.meta["digest"], run_dir=r_zero,
                                max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a)
    cnt_z, _ = _install_counting_http(monkeypatch, [rw_c, ok_c])
    res_z = fe.execute_formal_run(
        auth_path=auth_zero, items_path=p1, run_dir=r_zero,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert cnt_z["sent"] == 2 and res_z["status"] == "completed"
    insp_z = fg.inspect_run_dir(r_zero)
    assert insp_z.status == "completed"
    assert insp_z.completed_slots["syn-01::A"]["llm_calls"] == 0
    assert insp_z.completed_slots["syn-01::A"]["found"] is False and insp_z.completed_slots["syn-01::A"]["first_hits_meta"] == []


# ---------- 6. 正式配对入口与原 A/C 路径完全一致 + 评分标准隔离 + 无全局污染 ----------

def test_paired_formal_eval_matches_original_a_and_c_and_leaves_unprotected_paths_untouched(formal_db_env, monkeypatch, tmp_path):
    """项 2 与回归检查：固定模拟返回下，正式入口与原 run_direct_generation/run_formal_c_generation 的完整请求体、
    首轮证据、来源及调用次数完全一致；评分标准绝不进生成请求；未启用保护的普通调用无全局污染。"""
    items = _synthetic_items(2)
    p2 = tmp_path / "two.jsonl"
    sha2 = _write_items_jsonl(p2, items)
    run_dir = tmp_path / "r_parity"
    auth_path = _make_auth_file(
        tmp_path / "auth2.json",
        dataset_sha256=sha2, n_items=2, index_digest_v2=formal_db_env.meta["digest"],
        run_dir=run_dir, max_calls=20, max_cost_rmb="1.0", execution_seed=777,
    )
    ok_a = _resp('{"found": true, "answer": "CVEC is 105 euros [1]."}')
    rw_c = _resp('{"queries": [{"en": "CVEC student contribution fee"}]}')
    ok_c = _resp('{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [1]."}')

    cap_orig_a = _install_http_capture(monkeypatch, [ok_a, ok_a])
    orig_a = ra.run_direct_generation(
        items, private=False, expected_index_digest=formal_db_env.meta["digest"], strict_profile=True
    )
    cap_orig_c = _install_http_capture(monkeypatch, [rw_c, ok_c, rw_c, ok_c])
    orig_c = ra.run_formal_c_generation(
        items, private=False, expected_index_digest=formal_db_env.meta["digest"], strict_profile=True
    )

    sched = fe.build_paired_schedule(
        [{"id": it["id"], "question": it["question"], "as_of": it.get("as_of"), "private": False} for it in items],
        777,
    )
    paired_resps = []
    for s in sched:
        paired_resps.extend([ok_a] if s["path"] == "A" else [rw_c, ok_c])

    cnt_p, _ = _install_counting_http(monkeypatch, paired_resps)
    res = fe.execute_formal_run(
        auth_path=auth_path, items_path=p2, run_dir=run_dir,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert res["status"] == "completed" and res["index_unchanged"] is True and cnt_p["sent"] == 6
    all_bodies_str = json.dumps(cnt_p["bodies"], ensure_ascii=False)
    for forbidden in ("ANSWER_POINT_CANARY", "GOLD_QUOTE_CANARY", "syn-01", "syn-02", "PRIVATE_CANARY_T16"):
        assert forbidden not in all_bodies_str

    insp = fg.inspect_run_dir(run_dir)
    for idx_it, it in enumerate(items):
        iid = it["id"]
        slot_a = insp.completed_slots[f"{iid}::A"]
        slot_c = insp.completed_slots[f"{iid}::C"]
        assert slot_a["first_hits_meta"] == orig_a[iid]["first_hits_meta"]
        assert slot_a["sources"] == orig_a[iid]["sources"]
        assert slot_a["llm_calls"] == orig_a[iid]["llm_calls"] == 1
        assert slot_a["request_digests"][0]["request_sha256"] == fg.canonical_json_sha256(cap_orig_a[idx_it]["body"])

        assert slot_c["first_hits_meta"] == orig_c[iid]["first_hits_meta"]
        assert slot_c["sources"] == orig_c[iid]["sources"]
        assert slot_c["llm_calls"] == orig_c[iid]["llm_calls"] == 2
        assert slot_c["request_digests"][0]["request_sha256"] == fg.canonical_json_sha256(cap_orig_c[2 * idx_it]["body"])
        assert slot_c["request_digests"][1]["request_sha256"] == fg.canonical_json_sha256(cap_orig_c[2 * idx_it + 1]["body"])

    assert insp.completed_slots["syn-01::A"]["as_of"] == "2026-12-11"
    assert insp.completed_slots["syn-02::A"]["as_of"] == "2025-10-01"

    assert llm._request_guard.get() is None
    assert settings.llm_preset == "formal" and settings.include_private is False
    cap_plain = _install_http_capture(monkeypatch, [_resp('{"ok": true}', model="other-dev-model", include_usage=False)])
    out_plain = llm.chat_json("hello plain", role="answer", max_tokens=100)
    assert out_plain == {"ok": True} and len(cap_plain) == 1


# ---------- 7. 组四/五：6 题端到端全流程（封存前注入延迟、真实抽查与分歧裁决、全部反例与二次揭晓拦截） ----------

def test_end_to_end_six_items_blind_review_audit_revisions_reveal_and_counterexamples(formal_db_env, monkeypatch, tmp_path):
    """项 6–8 与组四/五：封存前注入合成延迟 [1,2,3,4,5,20]；完整 6 题盲评、锁分、12 抽 10 真实复核、
    分歧裁决、修订保留初评、揭晓与手算汇总，以及标准变更/回答篡改/初评篡改/终评篡改/空抽查/白名单/二次揭晓全部反例。"""
    items = _synthetic_items(6)
    items_path = tmp_path / "frozen6.jsonl"
    ds_sha = _write_items_jsonl(items_path, items)
    run_dir = tmp_path / "run6"
    auth_path = _make_auth_file(
        tmp_path / "auth6.json",
        dataset_sha256=ds_sha, n_items=6, index_digest_v2=formal_db_env.meta["digest"],
        run_dir=run_dir, max_calls=30, max_cost_rmb="2.0", execution_seed=4242,
    )
    exec_items = [{"id": it["id"], "question": it["question"], "as_of": it.get("as_of"), "private": False} for it in items]
    sched = fe.build_paired_schedule(exec_items, 4242)

    ok_a = _resp('{"found": true, "answer": "According to the document, the rule applies [1]."}', prompt=1000, hit=200, completion=100)
    rw_c = _resp('{"queries": [{"en": "policy rule"}]}', prompt=500, hit=100, completion=50)
    ok_c = _resp('{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "According to the document, the rule applies [1]."}',
                 prompt=1200, hit=300, completion=150)

    resps = []
    for s in sched:
        resps.extend([ok_a] if s["path"] == "A" else [rw_c, ok_c])

    # 在封存前通过受控单题包装注入 TASKS.md 指定手算延迟样例 [1,2,3,4,5,20]（绝不在完成后改流水！）
    a_latencies = {"syn-01": 1.0, "syn-02": 2.0, "syn-03": 3.0, "syn-04": 4.0, "syn-05": 5.0, "syn-06": 20.0}
    c_latencies = {"syn-01": 2.0, "syn-02": 4.0, "syn-03": 6.0, "syn-04": 8.0, "syn-05": 10.0, "syn-06": 30.0}
    real_exec_a = fe.execute_formal_a_item
    real_exec_c = fe.execute_formal_c_item

    def timed_exec_a(conn, emb_fn, it, cfg, *, path_id="A"):
        row = real_exec_a(conn, emb_fn, it, cfg, path_id=path_id)
        row["latency"] = {"retrieve": 0.2, "generate": a_latencies[it["id"]] - 0.2}
        return row

    def timed_exec_c(conn, idx, emb_fn, it, cfg, *, path_id="C", strict_formal_stop=False):
        row = real_exec_c(conn, idx, emb_fn, it, cfg, path_id=path_id, strict_formal_stop=strict_formal_stop)
        row["latency"] = {"rewrite": 0.5, "retrieve": 0.5, "generate": c_latencies[it["id"]] - 1.0}
        return row

    monkeypatch.setattr(fe, "execute_formal_a_item", timed_exec_a)
    monkeypatch.setattr(fe, "execute_formal_c_item", timed_exec_c)

    cnt, _ = _install_counting_http(monkeypatch, resps)
    run_res = fe.execute_formal_run(
        auth_path=auth_path, items_path=items_path, run_dir=run_dir,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert run_res["status"] == "completed" and cnt["sent"] == 18

    # 1) 盲评导出：同执行种子被拒；变更后的标准文件被拒；独立种子导出成功
    blind_dir = tmp_path / "blind6"
    with pytest.raises(be.BlindEvalError, match="独立于执行顺序种子"):
        be.export_blind_pack(run_dir=run_dir, blind_dir=blind_dir, items_path=items_path, blind_seed=4242)

    altered_items = tmp_path / "altered_rubric.jsonl"
    mod_items = [dict(it) for it in items]
    mod_items[0]["answer_points"] = ["REPLACED_GOLD_POINT"]
    _write_items_jsonl(altered_items, mod_items)
    with pytest.raises(be.BlindEvalError, match="dataset_sha256"):
        be.export_blind_pack(run_dir=run_dir, blind_dir=blind_dir, items_path=altered_items, blind_seed=99991)

    exp = be.export_blind_pack(run_dir=run_dir, blind_dir=blind_dir, items_path=items_path, blind_seed=99991)
    assert exp["n_blind_items"] == 12 and exp["leak_check"] == "passed"
    assert "mapping" not in json.dumps(exp) and "99991" not in json.dumps(exp)
    assert be.scan_blind_pack_for_leaks(blind_dir / "blind_pack") == []

    # 2) 按 TASKS.md 指定构造 6 题初评，syn-03::C 初评 partial 后在真实复核中发现分歧并修订为 strict
    mapping = json.loads((blind_dir / "sealed" / "mapping.json").read_text(encoding="utf-8"))["entries"]
    initial_plan = {
        ("syn-01", "A"): ("strict", False),
        ("syn-02", "A"): ("strict", False),
        ("syn-03", "A"): ("partial", False),
        ("syn-04", "A"): ("wrong", False),
        ("syn-05", "A"): ("strict", True),
        ("syn-06", "A"): ("false_refusal", False),
        ("syn-01", "C"): ("strict", False),
        ("syn-02", "C"): ("partial", False),
        ("syn-03", "C"): ("partial", False),
        ("syn-04", "C"): ("strict", False),
        ("syn-05", "C"): ("strict", True),
        ("syn-06", "C"): ("miss_refusal", False),
    }
    bid_for = {(m["item_id"], m["path"]): bid for bid, m in mapping.items()}
    first_bid = sorted(mapping.keys())[0]
    m0 = mapping[first_bid]
    lab0, cr0 = initial_plan[(m0["item_id"], m0["path"])]

    # 反例：缺号与重复评分拦截
    be.record_score(blind_dir=blind_dir, blind_id=first_bid, label=lab0, reason="checked p.1", doc_location="p.1", is_correct_refusal=cr0)
    with pytest.raises(be.BlindEvalError, match="重复评分"):
        be.record_score(blind_dir=blind_dir, blind_id=first_bid, label=lab0, reason="dup", doc_location="p.1")
    with pytest.raises(be.BlindEvalError, match="缺少以下匿名编号"):
        be.lock_initial_scores(blind_dir)

    for bid in sorted(mapping.keys())[1:]:
        m = mapping[bid]
        lab, cr = initial_plan[(m["item_id"], m["path"])]
        be.record_score(blind_dir=blind_dir, blind_id=bid, label=lab, reason=f"verified {bid}", doc_location="p.1", is_correct_refusal=cr)

    # 反例（组四）：修改匿名回答内容 -> lock_initial_scores 立即拦截；恢复原件后通过
    item_path = blind_dir / "blind_pack" / "blind_items" / f"{first_bid}.json"
    orig_item_bytes = item_path.read_bytes()
    tampered_ans = json.loads(orig_item_bytes.decode("utf-8")) | {"answer": "REPLACED ANSWER"}
    item_path.write_text(json.dumps(tampered_ans, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(be.BlindEvalError, match="内容已被修改"):
        be.lock_initial_scores(blind_dir)
    item_path.write_bytes(orig_item_bytes)

    # 反例（组五）：盲评包目录夹带多余文件或非白名单键（即使不是禁用键）-> 拦截；清理后通过
    extra_file = blind_dir / "blind_pack" / "stray.txt"
    extra_file.write_text("stray", encoding="utf-8")
    with pytest.raises(be.BlindEvalError, match="非白名单文件"):
        be.lock_initial_scores(blind_dir)
    extra_file.unlink()

    extra_key_doc = json.loads(orig_item_bytes.decode("utf-8")) | {"extra_hint": "not_whitelisted"}
    item_path.write_text(json.dumps(extra_key_doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(be.BlindEvalError, match="非白名单字段"):
        be.lock_initial_scores(blind_dir)
    item_path.write_bytes(orig_item_bytes)

    # 正常锁定初评
    lk = be.lock_initial_scores(blind_dir)
    assert lk["locked"] is True and lk["n_scored"] == 12
    initial_locked_bytes = (blind_dir / "scores_initial_locked.json").read_bytes()

    with pytest.raises(be.BlindEvalError, match="初评已锁定"):
        be.record_score(blind_dir=blind_dir, blind_id=first_bid, label="wrong", reason="illegal edit", overwrite_draft=True)

    # 3) 反例（组五）：未抽查时终锁被拒
    with pytest.raises(be.BlindEvalError, match="未执行随机复核抽样"):
        be.lock_final_scores(blind_dir, owner_confirm=True)

    # 无放回抽查 min(10, 12) = 10 份，隐藏初判
    rev_bid = bid_for[("syn-03", "C")]
    # 选择包含 rev_bid 的稳定抽查种子以测试真实分歧检测与裁决
    audit_seed = next(
        s for s in range(1, 100)
        if rev_bid in __import__("random").Random(s).sample(sorted(mapping.keys()), 10)
    )
    aud = be.sample_audit_items(blind_dir, audit_seed=audit_seed)
    assert aud["n_sampled"] == 10 and len(set(aud["blind_ids"])) == 10 and rev_bid in aud["blind_ids"]
    audit_rows = [json.loads(l) for l in (blind_dir / "audit_pack" / "audit_sheet.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(audit_rows) == 10
    for ar in audit_rows:
        assert "label" not in ar and "initial_label" not in ar and "reason" not in ar

    # 反例（组五）：仅创建空抽查表未填写 -> 终锁被拒
    with pytest.raises(be.BlindEvalError, match="缺少合法复核标签|尚未填写"):
        be.lock_final_scores(blind_dir, owner_confirm=True)

    # 真实填写全部 10 份独立复核，其中 rev_bid（syn-03::C）复核判 strict，与初评 partial 产生分歧
    _complete_blind_audit(blind_dir, overrides={rev_bid: ("strict", False, "independent audit found complete answer")})

    # 反例（组五）：存在未在 revisions.jsonl 裁决的复核分歧 -> 终锁被拒
    with pytest.raises(be.BlindEvalError, match="存在分歧"):
        be.lock_final_scores(blind_dir, owner_confirm=True)

    # 登记修订裁决：初评锁分文件逐字节不变
    rev = be.record_revision(
        blind_dir=blind_dir, blind_id=rev_bid, revised_label="strict",
        revision_reason="复核原件确认必答点完整且出处匹配", doc_location="p.2",
    )
    assert rev["disagreement"] is True and rev["initial_label"] == "partial" and rev["revised_label"] == "strict"
    assert (blind_dir / "scores_initial_locked.json").read_bytes() == initial_locked_bytes

    # 反例（组四，在真实抽查全部齐备后单独测试！）：直接篡改 scores_initial_locked.json -> lock_final_scores 立即拒绝
    init_path = blind_dir / "scores_initial_locked.json"
    bad_init = json.loads(initial_locked_bytes.decode("utf-8"))
    bad_init["scores"][0]["label"] = "wrong"
    init_path.write_text(json.dumps(bad_init, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(be.BlindEvalError, match="initial_scores_sha256|篡改"):
        be.lock_final_scores(blind_dir, owner_confirm=True)
    init_path.write_bytes(initial_locked_bytes)

    # 无确认被拒，确认后终锁成功
    with pytest.raises(be.BlindEvalError, match="owner-confirm"):
        be.lock_final_scores(blind_dir, owner_confirm=False)
    lf = be.lock_final_scores(blind_dir, owner_confirm=True)
    assert lf["audit_completed"] is True and lf["n_audit_disagreements"] == 1 and lf["n_revisions"] == 1

    # 反例（组四，全部前置与真实抽查已完成，单独篡改 scores_final_locked.json）-> reveal 立即拒绝
    final_path = blind_dir / "scores_final_locked.json"
    orig_final_bytes = final_path.read_bytes()
    bad_final = json.loads(orig_final_bytes.decode("utf-8"))
    bad_final["scores"][0]["label"] = "wrong"
    final_path.write_text(json.dumps(bad_final, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(be.BlindEvalError, match="final_lock_sha256|final_scores_sha256|篡改"):
        be.reveal_and_summarize(run_dir=run_dir, blind_dir=blind_dir, owner_confirm=True, items_path=items_path)
    final_path.write_bytes(orig_final_bytes)

    # 反例：盲评包被夹带 path 字段 / 映射篡改 / 变更标准文件 -> reveal 立即拒绝
    tampered_obj = json.loads(orig_item_bytes.decode("utf-8")) | {"path": "A"}
    item_path.write_text(json.dumps(tampered_obj, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(be.BlindEvalError, match="白名单|禁止"):
        be.reveal_and_summarize(run_dir=run_dir, blind_dir=blind_dir, owner_confirm=True, items_path=items_path)
    item_path.write_bytes(orig_item_bytes)

    map_path = blind_dir / "sealed" / "mapping.json"
    orig_map_bytes = map_path.read_bytes()
    bad_map = json.loads(orig_map_bytes.decode("utf-8"))
    bad_map["entries"][first_bid]["path"] = "Z"
    map_path.write_text(json.dumps(bad_map, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(be.BlindEvalError, match="mapping_sha256"):
        be.reveal_and_summarize(run_dir=run_dir, blind_dir=blind_dir, owner_confirm=True, items_path=items_path)
    map_path.write_bytes(orig_map_bytes)

    with pytest.raises(be.BlindEvalError, match="dataset_sha256"):
        be.reveal_and_summarize(run_dir=run_dir, blind_dir=blind_dir, owner_confirm=True, items_path=altered_items)

    # 4) 正常揭晓与全部独立手算数值断言
    rev_out = be.reveal_and_summarize(run_dir=run_dir, blind_dir=blind_dir, owner_confirm=True, items_path=items_path)
    s = rev_out["sanitized_summary"]

    # 禁止二次揭晓覆盖原结果
    with pytest.raises(be.BlindEvalError, match="禁止二次揭晓"):
        be.reveal_and_summarize(run_dir=run_dir, blind_dir=blind_dir, owner_confirm=True, items_path=items_path)

    assert s["paths"]["A"]["strict"] == 3 and s["paths"]["A"]["partial"] == 1
    assert s["paths"]["A"]["wrong"] == 1 and s["paths"]["A"]["false_refusal"] == 1
    assert s["paths"]["A"]["miss_refusal"] == 0 and s["paths"]["A"]["failed"] == 0 and s["paths"]["A"]["not_run"] == 0
    assert s["paths"]["A"]["total"] == 6 and s["paths"]["A"]["correct_refusal"] == 1 and s["paths"]["A"]["wrong_plus_miss_refusal"] == 1

    assert s["paths"]["C"]["strict"] == 4 and s["paths"]["C"]["partial"] == 1
    assert s["paths"]["C"]["wrong"] == 0 and s["paths"]["C"]["false_refusal"] == 0
    assert s["paths"]["C"]["miss_refusal"] == 1 and s["paths"]["C"]["failed"] == 0 and s["paths"]["C"]["not_run"] == 0
    assert s["paths"]["C"]["total"] == 6 and s["paths"]["C"]["correct_refusal"] == 1 and s["paths"]["C"]["wrong_plus_miss_refusal"] == 1

    assert s["paired_2x2"] == {
        "both_strict": 2, "only_a_strict": 1, "only_c_strict": 2, "neither_strict": 1, "c_net_gain": 1,
    }
    assert s["audit_summary"]["audit_completed"] is True and s["audit_summary"]["n_sampled"] == 10
    assert s["audit_summary"]["n_audit_completed"] == 10 and s["audit_summary"]["n_audit_disagreements"] == 1

    assert s["latency"]["A"]["latency_valid"] is True
    assert s["latency"]["A"]["median_s"] == 3.5 and s["latency"]["A"]["p95_nearest_rank_s"] == 20.0
    assert s["latency"]["C"]["median_s"] == 7.0 and s["latency"]["C"]["p95_nearest_rank_s"] == 30.0

    # 精确费用与请求分类统计核对
    assert s["cost"]["A"]["calls"] == 6 and s["cost"]["A"]["known_cost_rmb"] == "0.007224"
    assert s["cost"]["A"]["call_breakdown"] == {
        "query_rewrite": 0, "answer_initial": 6, "format_retry": 0, "supplement_answer": 0, "targeted_rewrite": 0,
    }
    assert s["cost"]["C"]["calls"] == 12 and s["cost"]["C"]["known_cost_rmb"] == "0.012648"
    assert s["cost"]["C"]["call_breakdown"] == {
        "query_rewrite": 6, "answer_initial": 6, "format_retry": 0, "supplement_answer": 0, "targeted_rewrite": 0,
    }
    assert s["cost"]["total"]["calls"] == 18 and s["cost"]["total"]["known_cost_rmb"] == "0.019872"
    assert s["cost"]["total"]["unknown_usage_calls"] == 0 and s["cost"]["total"]["cost_complete"] is True

    assert s["group_breakdowns"]["lang"]["counts"] == {"other_merged": 6}
    assert s["group_breakdowns"]["lang"]["small_groups_merged_or_suppressed"] is True

    for fname in ("sanitized_summary.json", "sanitized_summary.md"):
        san_text = (blind_dir / "codex_summary" / fname).read_text(encoding="utf-8")
        for it in items:
            assert it["id"] not in san_text and it["question"] not in san_text
        for bid in mapping:
            assert bid not in san_text


def test_incomplete_batch_cannot_export_full_blind_or_publish_scores_and_latency(formal_db_env, monkeypatch, tmp_path):
    """未完成批次不得发布完整成绩或完整延迟。"""
    items = _synthetic_items(2)
    p2 = tmp_path / "two.jsonl"
    sha2 = _write_items_jsonl(p2, items)
    run_dir = tmp_path / "run_inc"
    auth_path = _make_auth_file(
        tmp_path / "auth_inc.json",
        dataset_sha256=sha2, n_items=2, index_digest_v2=formal_db_env.meta["digest"],
        run_dir=run_dir, max_calls=1, max_cost_rmb="1.0", execution_seed=11,
    )
    ok_a = _resp('{"found": true, "answer": "CVEC is 105 euros [1]."}')
    rw_c = _resp('{"queries": [{"en": "CVEC fee"}]}')
    _install_counting_http(monkeypatch, [ok_a, rw_c])

    res = fe.execute_formal_run(
        auth_path=auth_path, items_path=p2, run_dir=run_dir,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert res["status"] == "stopped"
    with pytest.raises(be.BlindEvalError, match="尚未完成"):
        be.export_blind_pack(run_dir=run_dir, blind_dir=tmp_path / "blind_inc", items_path=p2, blind_seed=999)


def test_input_upper_bound_c_multistage_normal_refusal_corrupted_ledger_and_cli_smoke(formal_db_env, monkeypatch, tmp_path):
    """组六及补充：输入上界/非文本不可界定即停、C 多阶段请求精确分类统计（改写/首答/补检再答/定向重写）与传输核对、
    正常拒答与失败分开、损坏账本拦截以及 formal_eval / blind_eval（含 grade-audit）完整 CLI 冒烟。"""
    items = _synthetic_items(1)
    p1 = tmp_path / "one.jsonl"
    sha1 = _write_items_jsonl(p1, items)
    seed_c_first = next(
        s for s in range(1, 50)
        if fe.build_paired_schedule(
            [{"id": "syn-01", "question": items[0]["question"], "as_of": None, "private": False}], s
        )[0]["path"] == "C"
    )

    # 1) 输入上界不足 & 非文本结构无法界定 -> 0 发送即停
    with pytest.raises(llm.LLMGuardStop, match="cannot_bound_non_text_message"):
        fg.estimate_input_upper_bound([{"role": "user", "content": [{"type": "image_url"}]}])

    r_ub = tmp_path / "r_ub"
    a_ub = _make_auth_file(
        tmp_path / "auth_ub.json", dataset_sha256=sha1, n_items=1,
        index_digest_v2=formal_db_env.meta["digest"], run_dir=r_ub,
        approved_input_upper_bound=300, max_calls=5, max_cost_rmb="1.0", execution_seed=seed_c_first,
    )
    cnt_ub, _ = _install_counting_http(monkeypatch, [_resp('{"queries":[{"en":"x"}]}')])
    res_ub = fe.execute_formal_run(
        auth_path=a_ub, items_path=p1, run_dir=r_ub,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert cnt_ub["sent"] == 0 and res_ub["stopped_reason"] == "input_upper_bound_exceeded"

    # 2) C 多阶段（改写 + 首答 + 补检再答 + V2/V3 定向重写）4 次 + A 正常拒答 1 次 = 5 次全入账并精准分类
    r_multi = tmp_path / "r_multi"
    a_multi = _make_auth_file(
        tmp_path / "auth_multi.json", dataset_sha256=sha1, n_items=1,
        index_digest_v2=formal_db_env.meta["digest"], run_dir=r_multi,
        max_calls=10, max_cost_rmb="2.0", execution_seed=seed_c_first,
    )
    c_multi_resps = [
        _resp('{"queries": [{"en": "CVEC student contribution fee"}]}', prompt=500, hit=0, completion=50),
        _resp('{"sufficiency":"partial","missing":["dorm"],"missing_core":false,"missing_queries":["dormitory rent"],"found":true,"answer":"CVEC is 105 euros [1]."}',
              prompt=1000, hit=0, completion=100),
        _resp('{"sufficiency":"full","found":true,"answer":"CVEC is 105 euros [2]."}',
              prompt=1500, hit=0, completion=100),
        _resp('{"sufficiency":"full","found":true,"answer":"CVEC is 105 euros [1]."}',
              prompt=1500, hit=0, completion=100),
        _resp('{"found": false, "answer": "No direct evidence in the documents."}',
              prompt=1000, hit=0, completion=50),
    ]
    cnt_m, _ = _install_counting_http(monkeypatch, c_multi_resps)
    res_m = fe.execute_formal_run(
        auth_path=a_multi, items_path=p1, run_dir=r_multi,
        execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert res_m["status"] == "completed" and cnt_m["sent"] == 5
    insp_m = fg.inspect_run_dir(r_multi)
    assert insp_m.calls_used == 5 and insp_m.known_cost_rmb == Decimal("0.0071")
    # 精准区分 5 类请求并与传输总数 5 核对
    assert insp_m.call_breakdown == {
        "query_rewrite": 1,
        "answer_initial": 2,       # C 首答 1 + A 首答 1
        "format_retry": 0,
        "supplement_answer": 1,    # C 补检再答 1
        "targeted_rewrite": 1,     # C V2/V3 定向重写 1
    }
    assert sum(insp_m.call_breakdown.values()) == cnt_m["sent"]
    slot_a = insp_m.completed_slots["syn-01::A"]
    assert slot_a["found"] is False and slot_a["error"] is None

    # 3) 损坏账本拦截
    bad_dir = tmp_path / "r_corrupt"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text((r_multi / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8")
    (bad_dir / "ledger_pending.jsonl").write_text("{corrupted json line\n", encoding="utf-8")
    with pytest.raises(fg.FormalRecoveryError, match="损坏"):
        fg.inspect_run_dir(bad_dir)

    # 4) 完整 CLI 冒烟：status + export + grade + validate + lock + sample-audit + grade-audit + lock-final + reveal
    fe.main(["status", "--run-dir", str(r_multi)])
    b_cli = tmp_path / "blind_cli"
    be.main(["export", "--run-dir", str(r_multi), "--blind-dir", str(b_cli), "--items", str(p1), "--blind-seed", "8888"])
    b_ids = json.loads((b_cli / "blind_pack" / "blind_index.json").read_text(encoding="utf-8"))["blind_ids"]
    for bid in b_ids:
        be.main(["grade", "--blind-dir", str(b_cli), "--blind-id", bid, "--label", "strict", "--reason", "cli ok", "--doc-location", "p.1"])
    be.main(["validate", "--blind-dir", str(b_cli)])
    be.main(["lock", "--blind-dir", str(b_cli)])
    be.main(["sample-audit", "--blind-dir", str(b_cli), "--audit-seed", "77"])
    sampled_ids = json.loads((b_cli / "audit_pack" / "audit_sample_meta.json").read_text(encoding="utf-8"))["blind_ids"]
    for bid in sampled_ids:
        be.main(["grade-audit", "--blind-dir", str(b_cli), "--blind-id", bid, "--label", "strict", "--reason", "cli audit ok", "--doc-location", "p.1"])
    be.main(["lock-final", "--blind-dir", str(b_cli), "--owner-confirm"])
    be.main(["reveal", "--run-dir", str(r_multi), "--blind-dir", str(b_cli), "--items", str(p1), "--owner-confirm"])
    san = json.loads((b_cli / "codex_summary" / "sanitized_summary.json").read_text(encoding="utf-8"))
    assert san["cost"]["C"]["call_breakdown"] == {
        "query_rewrite": 1, "answer_initial": 1, "format_retry": 0, "supplement_answer": 1, "targeted_rewrite": 1,
    }
    assert san["cost"]["A"]["call_breakdown"] == {
        "query_rewrite": 0, "answer_initial": 1, "format_retry": 0, "supplement_answer": 0, "targeted_rewrite": 0,
    }
    assert (b_cli / "codex_summary" / "sanitized_summary.md").exists()
    assert (b_cli / "owner_revealed" / "owner_detail.json").exists()


# ---------- 8. 二审四组回归：进度回退零重发、注册缺失/时段收紧、抽查材料与跨时稳定性、完整发布条件与改判 ----------

def test_r2_four_groups_progress_drop_auth_binding_audit_integrity_and_publish_gates(formal_db_env, monkeypatch, tmp_path):
    """覆盖 Codex 二审全部四组（先建合法正常对照，再单改目标条件，异常后独立断言新增发送次数为 0）。"""
    items = _synthetic_items(1)
    p1 = tmp_path / "one_r2.jsonl"
    sha1 = _write_items_jsonl(p1, items)
    seed_a = next(
        s for s in range(1, 50)
        if fe.build_paired_schedule(
            [{"id": "syn-01", "question": items[0]["question"], "as_of": None, "private": False}], s
        )[0]["path"] == "A"
    )
    ok_a = _resp('{"found": true, "answer": "CVEC is 105 euros [1]."}')
    rw_c = _resp('{"queries": [{"en": "CVEC fee"}]}')
    ok_c = _resp('{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [1]."}')

    # --- 组 1：续跑前核账（同绑定目录内截空三份流水：中断态 & 完成态均拒续跑且新增发送 0 次）---
    # 合法正常续跑对照（1 + 2 = 3 次完成）
    r_ok_res = tmp_path / "r2_resume_ok"
    auth_ok_res = _make_auth_file(
        tmp_path / "auth_r2_ok.json", dataset_sha256=sha1, n_items=1,
        index_digest_v2=formal_db_env.meta["digest"], run_dir=r_ok_res,
        max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a, resume_authorization_id="RESUME-R2-OK",
    )
    cnt0, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    res_s1 = fe.execute_formal_run(
        auth_path=auth_ok_res, items_path=p1, run_dir=r_ok_res, execute=True, current_commit=FAKE_COMMIT,
        clock=lambda: BJ_AT_0800_UTC if (r_ok_res / "slots_completed.jsonl").exists() else BJ_IN_WINDOW_UTC,
    )
    assert cnt0["sent"] == 1 and res_s1["status"] == "stopped" and fg.inspect_run_dir(r_ok_res).status == "clean_resumable"
    cnt1, _ = _install_counting_http(monkeypatch, [rw_c, ok_c])
    res_s2 = fe.execute_formal_run(
        auth_path=auth_ok_res, items_path=p1, run_dir=r_ok_res, execute=True, resume=True,
        resume_confirm="RESUME-R2-OK", current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
    )
    assert cnt1["sent"] == 2 and res_s2["status"] == "completed" and (cnt0["sent"] + cnt1["sent"]) == 3

    # 1a/1b) 在合法绑定目录内同步截空 pending / settled / completed -> 拒绝续跑且新增发送严格为 0
    for which in ("interrupted", "completed"):
        rd = tmp_path / f"r2_drop_{which}"
        ap = _make_auth_file(
            tmp_path / f"auth_drop_{which}.json", dataset_sha256=sha1, n_items=1,
            index_digest_v2=formal_db_env.meta["digest"], run_dir=rd,
            max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a, resume_authorization_id="RESUME-DROP-01",
        )
        c_init, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
        clk = (lambda: BJ_IN_WINDOW_UTC) if which == "completed" else (
            lambda d=rd: BJ_AT_0800_UTC if (d / "slots_completed.jsonl").exists() else BJ_IN_WINDOW_UTC
        )
        r_init = fe.execute_formal_run(auth_path=ap, items_path=p1, run_dir=rd, execute=True, current_commit=FAKE_COMMIT, clock=clk)
        assert c_init["sent"] == (3 if which == "completed" else 1)
        assert r_init["status"] == ("completed" if which == "completed" else "stopped")

        for fname in ("ledger_pending.jsonl", "ledger_settled.jsonl", "slots_completed.jsonl"):
            (rd / fname).write_text("", encoding="utf-8")

        c_re, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
        with pytest.raises(fg.FormalRecoveryError):
            fg.inspect_run_dir(rd)
        with pytest.raises(fg.FormalRecoveryError):
            fe.execute_formal_run(
                auth_path=ap, items_path=p1, run_dir=rd, execute=True, resume=True,
                resume_confirm="RESUME-DROP-01", current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
            )
        assert c_re["sent"] == 0

    # --- 组 2：换注册环境变量、缺失注册记录拒绝续跑不自动补建、北京时间窗不得放宽 ---
    # 2a) 设环境变量 FORMAL_AUTH_REGISTRY_DIR + 换目录仍无法重置预算
    monkeypatch.setenv("FORMAL_AUTH_REGISTRY_DIR", str(tmp_path / "env_ignored_reg"))
    c_env, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    with pytest.raises(fg.FormalConfigError):
        fe.execute_formal_run(
            auth_path=auth_ok_res, items_path=p1, run_dir=tmp_path / "r2_second_dir",
            execute=True, current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    assert c_env["sent"] == 0

    # 2b) 注册记录缺失时续跑拒绝且不自动补建，新增发送 0 次
    r_noreg = tmp_path / "r2_noreg"
    ap_noreg = _make_auth_file(
        tmp_path / "auth_noreg.json", dataset_sha256=sha1, n_items=1,
        index_digest_v2=formal_db_env.meta["digest"], run_dir=r_noreg,
        max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a, resume_authorization_id="RESUME-NOREG-01",
    )
    c_nr1, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    fe.execute_formal_run(
        auth_path=ap_noreg, items_path=p1, run_dir=r_noreg, execute=True, current_commit=FAKE_COMMIT,
        clock=lambda: BJ_AT_0800_UTC if (r_noreg / "slots_completed.jsonl").exists() else BJ_IN_WINDOW_UTC,
    )
    assert c_nr1["sent"] == 1
    nr_aid = json.loads(ap_noreg.read_text(encoding="utf-8"))["authorization_id"]
    reg_file = fg.auth_registry_dir() / f"{hashlib.sha256(nr_aid.encode('utf-8')).hexdigest()}.json"
    assert reg_file.exists()
    reg_file.unlink()
    c_nr2, _ = _install_counting_http(monkeypatch, [rw_c, ok_c])
    with pytest.raises(fg.FormalRecoveryError, match="注册记录"):
        fe.execute_formal_run(
            auth_path=ap_noreg, items_path=p1, run_dir=r_noreg, execute=True, resume=True,
            resume_confirm="RESUME-NOREG-01", current_commit=FAKE_COMMIT, clock=lambda: BJ_IN_WINDOW_UTC,
        )
    assert c_nr2["sent"] == 0 and not reg_file.exists()

    # 2c) 授权误填 08–19 时段在北京时间 08:00 拒发 0 次（预检与执行边界均拦截）
    r_badtw = tmp_path / "r2_badtw"
    ap_badtw = _make_auth_file(
        tmp_path / "auth_badtw.json", dataset_sha256=sha1, n_items=1,
        index_digest_v2=formal_db_env.meta["digest"], run_dir=r_badtw,
        max_calls=3, max_cost_rmb="1.0", execution_seed=seed_a,
        overrides={"time_window_beijing": {"start_hour": 8, "end_hour": 19}},
    )
    c_tw, _ = _install_counting_http(monkeypatch, [ok_a, rw_c, ok_c])
    with pytest.raises(fg.FormalConfigError, match="19:00"):
        fe.execute_formal_run(
            auth_path=ap_badtw, items_path=p1, run_dir=r_badtw, execute=True,
            current_commit=FAKE_COMMIT, clock=lambda: BJ_AT_0800_UTC,
        )
    assert c_tw["sent"] == 0

    # --- 组 3：直接填表跨秒揭晓稳定、初评草稿冒充复核拦截、抽查材料篡改拦截、早于复核的过期裁决拦截 ---
    def _fresh_locked_blind(tag: str) -> Path:
        bd = tmp_path / f"bd_{tag}"
        be.export_blind_pack(run_dir=r_ok_res, blind_dir=bd, items_path=p1, blind_seed=700 + len(tag))
        for bid in ("B-001", "B-002"):
            be.record_score(blind_dir=bd, blind_id=bid, label="strict", reason="ok", doc_location="p.2")
        be.lock_initial_scores(bd)
        be.sample_audit_items(bd, audit_seed=19)
        return bd

    # 3a) 直接填表不导入 & 导入两种模式在跨秒时钟下均稳定通过终锁与揭晓
    for mode in ("direct", "import"):
        bd = _fresh_locked_blind(f"clock_{mode}")
        sp = bd / "audit_pack" / "audit_sheet.jsonl"
        srows = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
        _write_items_jsonl(sp, [dict(r, audit_label="strict", audit_reason="verified p.2") for r in srows])
        monkeypatch.setattr(be, "_now_utc_iso", lambda: "2026-12-28T19:00:00+00:00")
        if mode == "import":
            be.import_audit_scores(bd, sp)
        be.lock_final_scores(bd, owner_confirm=True)
        monkeypatch.setattr(be, "_now_utc_iso", lambda: "2026-12-28T19:00:01+00:00")
        rev = be.reveal_and_summarize(run_dir=r_ok_res, blind_dir=bd, owner_confirm=True, items_path=p1)
        assert rev["sanitized_summary"]["paired_2x2"]["both_strict"] == 1

    # 3b) 初评草稿直接导入为复核 -> 立即拦截
    bd_draft = _fresh_locked_blind("draft_imp")
    with pytest.raises(be.BlindEvalError, match="初评专用字段"):
        be.import_audit_scores(bd_draft, bd_draft / "scores_draft.jsonl")

    # 3c) 篡改抽查表的 answer / rubric / sources -> import 与 direct lock_final 均立即拦截
    for field, bad_val in (
        ("answer", "REPLACED AUDIT ANSWER"),
        ("rubric", {"answer_points": ["DIFFERENT"]}),
        ("sources", []),
    ):
        bd_mat = _fresh_locked_blind(f"mat_{field}")
        sp = bd_mat / "audit_pack" / "audit_sheet.jsonl"
        srows = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in srows:
            r.update(audit_label="strict", audit_reason="verified p.2")
        srows[0][field] = bad_val
        _write_items_jsonl(sp, srows)
        with pytest.raises(be.BlindEvalError, match="不一致"):
            be.import_audit_scores(bd_mat, sp)
        with pytest.raises(be.BlindEvalError, match="不一致"):
            be.lock_final_scores(bd_mat, owner_confirm=True)

    # 3d) 早于复核的修订不能自动算分歧已解决；复核后再登记新裁决则通过
    bd_stale = _fresh_locked_blind("stale_adj")
    be.record_revision(blind_dir=bd_stale, blind_id="B-001", revised_label="strict", revision_reason="before audit")
    be.record_audit_score(blind_dir=bd_stale, blind_id="B-001", label="wrong", reason="independent mismatch")
    be.record_audit_score(blind_dir=bd_stale, blind_id="B-002", label="strict", reason="independent ok")
    with pytest.raises(be.BlindEvalError, match="缺少绑定当前复核结论"):
        be.lock_final_scores(bd_stale, owner_confirm=True)
    # 填写复核后再显式裁决分歧 -> 终锁并揭晓成功
    be.record_revision(blind_dir=bd_stale, blind_id="B-001", revised_label="wrong", revision_reason="post-audit adjudication")
    be.lock_final_scores(bd_stale, owner_confirm=True)
    rev_adj = be.reveal_and_summarize(run_dir=r_ok_res, blind_dir=bd_stale, owner_confirm=True, items_path=p1)
    assert rev_adj["sanitized_summary"]["paired_2x2"]["both_strict"] == 0

    # --- 组 4：缺冻结标准禁止导出/揭晓、原件位置空白拦截、完成题位标 not_run 拦截、CLI 正确拒答改错答 ---
    with pytest.raises(be.BlindEvalError, match="items"):
        be.export_blind_pack(run_dir=r_ok_res, blind_dir=tmp_path / "bd_no_items_exp", blind_seed=801)

    bd_no_items_rev = _fresh_locked_blind("no_items_rev")
    _complete_blind_audit(bd_no_items_rev)
    be.lock_final_scores(bd_no_items_rev, owner_confirm=True)
    with pytest.raises(be.BlindEvalError, match="items"):
        be.reveal_and_summarize(run_dir=r_ok_res, blind_dir=bd_no_items_rev, owner_confirm=True)

    bd_noloc = tmp_path / "bd_noloc"
    be.export_blind_pack(run_dir=r_ok_res, blind_dir=bd_noloc, items_path=p1, blind_seed=802)
    with pytest.raises(be.BlindEvalError, match="doc_location"):
        be.record_score(blind_dir=bd_noloc, blind_id="B-001", label="strict", reason="ok", doc_location="")

    bd_notrun = tmp_path / "bd_notrun"
    be.export_blind_pack(run_dir=r_ok_res, blind_dir=bd_notrun, items_path=p1, blind_seed=803)
    for bid in ("B-001", "B-002"):
        be.record_score(blind_dir=bd_notrun, blind_id=bid, label="not_run", reason="mislabelled", doc_location="p.2")
    be.lock_initial_scores(bd_notrun)
    for bid in be.sample_audit_items(bd_notrun)["blind_ids"]:
        be.record_audit_score(blind_dir=bd_notrun, blind_id=bid, label="not_run", reason="same", doc_location="p.2")
    be.lock_final_scores(bd_notrun, owner_confirm=True)
    with pytest.raises(be.BlindEvalError, match="执行状态冲突"):
        be.reveal_and_summarize(run_dir=r_ok_res, blind_dir=bd_notrun, owner_confirm=True, items_path=p1)

    # 4e) CLI record-revision 将原判正确拒答（strict + is_correct_refusal=True）改为 wrong 自动清除并保留原判
    bd_cli_cr = tmp_path / "bd_cli_cr"
    be.export_blind_pack(run_dir=r_ok_res, blind_dir=bd_cli_cr, items_path=p1, blind_seed=804)
    be.record_score(blind_dir=bd_cli_cr, blind_id="B-001", label="strict", reason="first", doc_location="p.2", is_correct_refusal=True)
    be.record_score(blind_dir=bd_cli_cr, blind_id="B-002", label="strict", reason="first", doc_location="p.2", is_correct_refusal=False)
    be.lock_initial_scores(bd_cli_cr)
    init_bytes = (bd_cli_cr / "scores_initial_locked.json").read_bytes()
    for bid in be.sample_audit_items(bd_cli_cr)["blind_ids"]:
        be.record_audit_score(blind_dir=bd_cli_cr, blind_id=bid, label="wrong" if bid == "B-001" else "strict", reason="review", doc_location="p.2")
    be.main(["record-revision", "--blind-dir", str(bd_cli_cr), "--blind-id", "B-001", "--revised-label", "wrong", "--reason", "correct mistaken refusal"])
    assert (bd_cli_cr / "scores_initial_locked.json").read_bytes() == init_bytes
    be.lock_final_scores(bd_cli_cr, owner_confirm=True)
    rev_cr = be.reveal_and_summarize(run_dir=r_ok_res, blind_dir=bd_cli_cr, owner_confirm=True, items_path=p1)
    assert rev_cr["sanitized_summary"]["paired_2x2"]["both_strict"] == 0
    assert rev_cr["sanitized_summary"]["paths"]["A"]["correct_refusal"] + rev_cr["sanitized_summary"]["paths"]["C"]["correct_refusal"] == 0
