"""T01 首审（12-13）后的修正：各环节缓存的失效条件、失败后重试、权限标记、预算先于请求、评测记录不被覆盖。

都不调网络：httpx.post 换成假的，数据库和存盘文件用临时目录。
"""
import json
import sys

import httpx
import pytest

from app import answer as ans
from app import llm
from app.config import settings
from app.retrieval import rewrite as rw
from app.retrieval.hits import Hit
from evals import common, cost, runopts
from evals import run_answer as ra
from evals import run_retrieval as rr
from tests.test_versions import test_db  # noqa: F401


def fake_post(contents, usage=None):
    """按顺序返回 contents 里的输出；元素是异常时抛出（模拟超时）。记下每次请求体。"""
    seq = list(contents)

    def post(url, **kw):
        post.calls.append(kw["json"])
        c = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(c, Exception):
            raise c
        return httpx.Response(200, json={"model": "m", "usage": usage or {"prompt_tokens": 100, "completion_tokens": 10},
                                         "choices": [{"finish_reason": "stop", "message": {"content": c}}]},
                              request=httpx.Request("POST", url))
    post.calls = []
    return post


def hit(i: int, note: str = "", access: str = "public") -> Hit:
    return Hit(f"c{i}", 0.1, f"texte {i}", "fr", f"cl-{i:03d}", f"Doc {i}", ["root", f"Sec {i}"], i, None, None,
               "active", access, f"https://example.org/{i}", version_note=note)


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "test")
    monkeypatch.setattr(settings, "qwen_api_key", "test")


# ---------- 生成缓存：证据顺序、版本说明、提示词、模型参数变了都失效 ----------

def test_generation_cache_invalidated_by_order_version_note_prompt_and_params(monkeypatch, tmp_path, keys):
    post = fake_post(['{"sufficiency": "full", "found": true, "answer": "oui [1]"}'])
    monkeypatch.setattr(llm.httpx, "post", post)
    hits = [hit(1), hit(2)]
    with llm.use_cache(tmp_path, {"answer"}) as c:
        ans.generate("q", hits)
        ans.generate("q", hits)                                   # 完全一样：命中
        assert len(post.calls) == 1 and c.hits["answer"] == 1
        ans.generate("q", [hit(2), hit(1)])                       # 证据顺序变了
        ans.generate("q", [hit(1, "｜旧版，已被新版取代"), hit(2)])   # 版本说明变了
        ans.generate("q", hits, sufficiency=True)                 # 系统提示词变了（V1）
        monkeypatch.setattr(settings, "answer_max_tokens", 2000)  # 模型参数变了
        ans.generate("q", hits)
        monkeypatch.setattr(settings, "answer_max_tokens", 3000)
        monkeypatch.setattr(settings, "answer_thinking", "off")   # 思考模式变了
        ans.generate("q", hits)
    assert len(post.calls) == 6


def test_generation_format_failure_not_cached_and_retried_next_run(monkeypatch, tmp_path, keys):
    """第一次两次都是坏 JSON（含格式重试）：不存缓存；下一次运行重新请求，成功后才存。"""
    post = fake_post(["not json", "still bad", '{"found": true, "answer": "oui [1]"}'])
    monkeypatch.setattr(llm.httpx, "post", post)
    with llm.use_cache(tmp_path, {"answer"}):
        a = ans.generate("q", [hit(1)])
        assert a.error and len(post.calls) == 2
    with llm.use_cache(tmp_path, {"answer"}) as c:
        assert ans.generate("q", [hit(1)]).found and len(post.calls) == 3
        assert c.hits["answer"] == 0
    with llm.use_cache(tmp_path, {"answer"}) as c:                # 成功的那次之后才复用
        ans.generate("q", [hit(1)])
        assert c.hits["answer"] == 1 and len(post.calls) == 3


# ---------- 评判缓存：回答、要点、证据和版本说明、评判规则变了都失效 ----------

def judge_ok(n: int, missing: list[str] | None = None) -> str:
    """n 个参考要点、指定参考缺失点时的合格评判输出（逐项对应、status 合法）。"""
    return json.dumps({
        "claims": [],
        "points": [{"point": f"p{i}", "covered": True} for i in range(n)],
        "missing": [{"point": pt, "status": "stated_missing"} for pt in (missing or [])],
    })


def test_judge_cache_invalidated_by_answer_points_sources_and_rules(monkeypatch, tmp_path, keys):
    # 第 3 次请求 2 个要点，第 6 次请求 1 个要点 + 缺失点 ["m"]，第 7 次请求 1 个要点
    post = fake_post([judge_ok(1), judge_ok(1), judge_ok(2), judge_ok(1), judge_ok(1), judge_ok(1, ["m"]), judge_ok(1)])
    monkeypatch.setattr(llm.httpx, "post", post)
    src = [{"n": 1, "doc_id": "cl-001", "citation": "[cl-001]", "validity": "active", "text": "t", "version_note": ""}]
    with llm.use_cache(tmp_path, {"judge"}) as c:
        ra.judge("q", "a [1]", src, ["p"])
        ra.judge("q", "a [1]", src, ["p"])                        # 一样：命中
        assert len(post.calls) == 1 and c.hits["judge"] == 1
        ra.judge("q", "a2 [1]", src, ["p"])                       # 回答变了
        ra.judge("q", "a [1]", src, ["p", "p2"])                  # 参考要点变了
        ra.judge("q", "a [1]", [src[0] | {"version_note": "旧版"}], ["p"])   # 证据的版本说明变了
        ra.judge("q", "a [1]", src, ["p"], uncited=[src[0] | {"n": 2}])     # 多了没引用的资料
        ra.judge("q", "a [1]", src, ["p"], missing=["m"])         # insufficient：换评判规则
        monkeypatch.setattr(ra, "JUDGE_SYSTEM", ra.JUDGE_SYSTEM + "。")       # 评判提示词改了
        ra.judge("q", "a [1]", src, ["p"])
    assert len(post.calls) == 7


def test_judge_truncation_not_cached(monkeypatch, tmp_path, keys):
    def post(url, **kw):
        post.n += 1
        return httpx.Response(200, json={"model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                                         "choices": [{"finish_reason": "length", "message": {"content": ""}}]},
                              request=httpx.Request("POST", url))
    post.n = 0
    monkeypatch.setattr(llm.httpx, "post", post)
    with llm.use_cache(tmp_path, {"judge"}):
        with pytest.raises(llm.LLMError):
            ra.judge("q", "a", [], [])
    assert post.n == 2 and not (tmp_path / "judge.jsonl").exists()


# ---------- 改写：失败后能重试、--timing 冷缓存只调一次、非公开题带权限标记 ----------

def test_rewrite_failure_is_not_stored_and_retried(monkeypatch, keys):
    """第一次超时 → 这次用术语表兜底，但不存；第二次恢复 → 重新请求并存下。"""
    post = fake_post([httpx.ReadTimeout("t"), '{"queries": [{"fr": "rattrapage", "en": "make-up exam"}]}'])
    monkeypatch.setattr(llm.httpx, "post", post)
    rw.llm_variants.cache_clear()
    cache: dict = {}
    r1 = rr.cached_rewrite("补考怎么申请", cache, False)
    assert r1.source == "glossary" and cache == {} and len(post.calls) == 1
    rw.llm_variants.cache_clear()
    r2 = rr.cached_rewrite("补考怎么申请", cache, False)
    assert r2.source == "llm" and cache["补考怎么申请"]["source"] == "llm" and len(post.calls) == 2
    rr.cached_rewrite("补考怎么申请", cache, False)                 # 之后复用，不再请求
    assert len(post.calls) == 2
    rw.llm_variants.cache_clear()


def test_stored_fallback_in_current_profile_is_retried_but_legacy_is_kept(monkeypatch, keys):
    """12-13 以前误存的兜底（source=glossary）：当前配置下当作没有，重新请求；LEGACY 是历史记录，原样用。"""
    post = fake_post(['{"queries": [{"fr": "rattrapage", "en": "make-up"}]}'])
    monkeypatch.setattr(llm.httpx, "post", post)
    rw.llm_variants.cache_clear()
    cache = {"补考怎么申请": {"variants": ["x"], "source": "glossary"}}
    assert rr.cached_rewrite("补考怎么申请", cache, False).source == "llm" and len(post.calls) == 1
    monkeypatch.setattr(common, "REWRITE_PROFILE", common.LEGACY)
    legacy = {"补考怎么申请": {"variants": ["x"], "source": "glossary"}}
    assert rr.cached_rewrite("补考怎么申请", legacy, False).variants == ["x"] and len(post.calls) == 1
    rw.llm_variants.cache_clear()


def test_timing_with_cold_cache_calls_rewrite_once(monkeypatch):
    calls = []
    monkeypatch.setattr(rr, "rewrite", lambda q, private=False: calls.append(q) or rw.Rewrite(q, ["v"], "llm"))
    cache: dict = {}
    live = rw.Rewrite("q", ["v"], "llm")
    assert rr.cached_rewrite("q", cache, False, fresh=live).variants == ["v"]
    assert calls == [] and cache["q"]["source"] == "llm"            # 用计时那次的结果，不再调第二次
    failed = rw.Rewrite("q2", [], "none(llm 失败)")
    assert rr.cached_rewrite("q2", cache, False, fresh=failed) is failed and "q2" not in cache


def test_private_question_rewrite_checks_provider_permission(monkeypatch, keys):
    post = fake_post(['{"queries": [{"fr": "a", "en": "b"}]}'])
    monkeypatch.setattr(llm.httpx, "post", post)
    monkeypatch.setitem(llm.PROVIDERS, "deepseek", llm.PROVIDERS["deepseek"] | {"private_ok": False})
    rw.llm_variants.cache_clear()
    r = rr.cached_rewrite("非公开题的问题", {}, False, private=True)
    assert r.source != "llm" and post.calls == []                 # 不允许的供应商：请求没有发出，走兜底
    assert rr.cached_rewrite("公开题的问题", {}, False).source == "llm" and len(post.calls) == 1
    rw.llm_variants.cache_clear()


def test_rewrite_misses_counts_only_unusable_entries(monkeypatch, keys):
    items = [{"question": "a"}, {"question": "b"}, {"question": "c"}]
    cache = {"a": {"variants": [], "source": "llm"}, "b": {"variants": [], "source": "glossary"}}
    assert runopts.rewrite_misses(items, cache) == 2
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    assert runopts.rewrite_misses(items, cache) == 0               # 没有密钥不会调用


def test_qwen_whitelist_only_has_authorized_host(monkeypatch):
    monkeypatch.setattr(settings, "qwen_base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    monkeypatch.setattr(settings, "llm_preset", "dev")
    with pytest.raises(llm.LLMConfigError, match="白名单"):
        llm.role_config("judge")


# ---------- 评判的权限标记：没引用的资料里有非公开片段 ----------

def test_judge_marks_private_when_uncited_context_is_private(monkeypatch):
    seen = []
    monkeypatch.setattr(ra, "judge", lambda *a, private=False, **kw: seen.append(private) or {"claims": [], "points": []})
    item = {"id": "x", "question": "q", "answerable": True, "evidence": [[{"doc_id": "d", "quote": "t"}]], "answer_points": []}
    src = {"n": 1, "doc_id": "d", "access": "public", "text": "t"}

    def row(uncited):
        return {"answer": "a [1]", "found": True, "error": None, "sources": [src], "uncited_context": uncited,
                "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1}
    ra.judge_and_score([item], {"x": row([src | {"access": "public"}])})
    ra.judge_and_score([item], {"x": row([src | {"access": "private_local"}])})
    ra.judge_and_score([item], {"x": row([{k: v for k, v in src.items() if k != "access"}])})   # 旧结果没记 access
    assert seen == [False, True, True]


def test_judge_only_reports_only_this_runs_cost(monkeypatch):
    monkeypatch.setattr(ra, "judge", lambda *a, **kw: {"claims": [], "points": []})
    item = {"id": "x", "question": "q", "answerable": True, "evidence": [[{"doc_id": "d", "quote": "t"}]], "answer_points": []}
    gen = {"role": "answer", "provider": "deepseek", "request_model": "deepseek-flash", "prompt": 1000, "completion": 1000}
    row = {"answer": "a", "found": True, "error": None, "sources": [], "uncited_context": [], "usage_rewrite": [],
           "usage_answer": [gen], "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1}
    _, normal = ra.judge_and_score([item], {"x": dict(row)})
    _, only = ra.judge_and_score([item], {"x": dict(row)}, judge_only=True)
    assert normal["cost"]["total"]["cost"] > 0
    assert only["cost"]["total"]["cost"] == 0 and "answer" not in only["cost"]
    assert only["cost_generation"]["answer"]["calls"] == 1


# ---------- 补评：保留原记录，沿用原评判配置，新增用量单列 ----------

def test_rejudge_keeps_summary_uses_recorded_judge_and_separates_usage(monkeypatch, tmp_path):
    from evals import rejudge_failed as rj
    used = []

    def fake_judge(*a, private=False, **kw):
        cfg = llm.role_config("judge")
        used.append((cfg.provider, cfg.model, cfg.thinking))
        llm._record({"role": "judge", "provider": cfg.provider, "request_model": cfg.model,
                     "prompt": 100, "completion": 100})
        return {"claims": [], "points": []}
    monkeypatch.setattr(rj, "judge", fake_judge)
    item = {"id": "x", "question": "q", "answerable": True, "evidence": [[{"doc_id": "d", "quote": "t"}]], "answer_points": []}
    old_usage = [{"role": "judge", "provider": "qwen", "request_model": "qwen3.7-flash", "error": "truncated"}]
    rows = {"x": {"answer": "a", "found": True, "error": None, "sources": [], "uncited_context": [],
                  "judge_error": "截断", "usage_judge": old_usage,
                  "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1}}
    summary = {"llm": {"judge": {"provider": "qwen", "host": "maas.qianwenaiapi.com", "model": "qwen3.7-flash",
                                 "thinking": "default"}},
               "cost": {"total": {"cost": 0.5, "saved": 0}}, "cache_hits": {"judge": {"hit": 1, "miss": 0}},
               "estimate": {"total": 0.6}, "latency_with_rewrite": False, "latency_valid": True,
               "latency_p50": 9.9, "n_judge_failed": 1}
    f = tmp_path / "answer-dev-quick-dev.json"
    f.write_text(json.dumps({"summary": summary, "scores": {}, "rows": rows}), encoding="utf-8")
    fixed, still, _, new = rj.rejudge(f, {"x": item})
    assert fixed == ["x"] and still == []
    assert used == [("qwen", "qwen3.7-flash", "default")]          # 当前是 formal（DeepSeek），补评仍用原来的千问
    assert llm.role_config("judge").provider == "deepseek"          # 结束后恢复
    for k in ("llm", "cost", "cache_hits", "estimate", "latency_with_rewrite", "latency_valid", "latency_p50"):
        assert new[k] == summary[k]
    assert new["n_judge_failed"] == 0
    assert new["rejudge"][0]["fixed"] == ["x"] and new["rejudge"][0]["cost"]["judge"]["calls"] == 1
    saved = json.loads(f.read_text(encoding="utf-8"))["rows"]["x"]
    assert saved["usage_judge"] == old_usage and len(saved["usage_rejudge"]) == 1


# ---------- 结果文件名：快速集、预设、偏离预设的配置分开 ----------

def test_result_suffix_separates_quick_preset_and_custom_config(monkeypatch):
    class A:
        quick = False
    a, q = A(), A()
    q.quick = True
    assert runopts.suffix(a) == "" and runopts.suffix(q) == "-quick"
    monkeypatch.setattr(settings, "llm_preset", "dev")
    assert runopts.suffix(q) == "-quick-dev"
    monkeypatch.setattr(settings, "judge_provider", "deepseek")
    s1 = runopts.suffix(q)
    assert s1.startswith("-quick-dev-cfg")
    monkeypatch.setattr(settings, "judge_thinking", "off")
    assert runopts.suffix(q) not in (s1, "-quick-dev")


# ---------- 消融：预算确认在任何请求之前 ----------

def test_ablation_budget_refusal_happens_before_any_request(monkeypatch, keys):
    from evals import ablation
    items = [{"id": f"dev-{i:03d}", "question": f"问题{i}", "answerable": True, "reviewed": False,
              "evidence": [[{"doc_id": "d", "quote": "t"}]], "answer_points": [], "type": "fact", "lang": "zh"} for i in range(3)]
    monkeypatch.setattr(ablation, "load", lambda split, private: items)
    monkeypatch.setattr(ablation, "load_cache", lambda private: {})          # 改写全缺，检索阶段就要花钱
    monkeypatch.setattr(ablation, "connect", lambda: pytest.fail("确认预算之前连了数据库"))
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **kw: pytest.fail("确认预算之前发了请求"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys, "argv", ["ablation", "dev", "--budget", "0"])
    with pytest.raises(SystemExit, match="预计"):
        ablation.main()
    monkeypatch.setattr(sys, "argv", ["ablation", "dev", "--answer", "--budget", "0"])
    with pytest.raises(SystemExit, match="预计"):
        ablation.main()


def test_estimate_counts_missing_rewrites_not_items(monkeypatch):
    est = cost.estimate({"rewrite": 2, "answer": 10, "judge": 10})
    assert est["rewrite"]["calls"] == 2 and est["answer"]["calls"] == pytest.approx(14.2)


# ---------- 无效输出不当成功结果缓存（T01 收尾，Codex 复验时复现） ----------

GOOD_RW = '{"queries": [{"fr": "rattrapage", "en": "make-up exam"}]}'


@pytest.mark.parametrize("bad", ["{}", '{"queries": []}', '{"queries": [{"fr": "", "en": " "}]}'])
def test_invalid_rewrite_not_cached_and_retried(monkeypatch, tmp_path, keys, bad):
    post = fake_post([bad, GOOD_RW])
    monkeypatch.setattr(llm.httpx, "post", post)
    rw.llm_variants.cache_clear()
    with llm.use_cache(tmp_path, {"rewrite"}):
        assert rw.rewrite("补考怎么申请").source == "glossary"            # 这次兜底
        assert rw.rewrite("补考怎么申请").source == "llm"                 # 同一进程里再问：重新请求（lru_cache 没存无效结果）
    assert len(post.calls) == 2
    lines = (tmp_path / "rewrite.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["content"] == GOOD_RW
    rw.llm_variants.cache_clear()


def test_empty_judge_output_is_retried_not_scored_zero(monkeypatch, tmp_path, keys):
    """评判返回 {}：以前记成"要点一个没覆盖"（零分）并缓存。现在重试；两次都无效时记评判失败，不算分。"""
    good = json.dumps({"claims": [{"text": "x", "citations": [1], "supported": True, "grounded": True}],
                       "points": [{"point": "p", "covered": True}]})
    post = fake_post(["{}", good])
    monkeypatch.setattr(llm.httpx, "post", post)
    item = {"id": "x", "question": "q", "answerable": True, "evidence": [[{"doc_id": "d", "quote": "t"}]],
            "answer_points": ["p"]}
    src = {"n": 1, "doc_id": "d", "access": "public", "text": "t", "citation": "[d]"}
    row = lambda: {"answer": "a [1]", "found": True, "error": None, "sources": [src], "uncited_context": [],
                   "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1}
    with llm.use_cache(tmp_path, {"judge"}):
        scores, _ = ra.judge_and_score([item], {"x": row()})
    assert scores["x"]["points"] == 1.0 and len(post.calls) == 2
    assert [json.loads(l)["content"] for l in (tmp_path / "judge.jsonl").read_text().splitlines()] == [good]
    post2 = fake_post(["{}"])
    monkeypatch.setattr(llm.httpx, "post", post2)
    rows = {"x": row() | {"answer": "b [1]"}}
    with llm.use_cache(tmp_path, {"judge"}):
        _, summary = ra.judge_and_score([item], rows)
    assert "judge_error" in rows["x"] and summary["n_judge_failed"] == 1 and len(post2.calls) == 2


def test_judge_missing_points_or_missing_list_is_invalid():
    check = ra.judge_checker(["p1", "p2"], ["m"])
    assert check({}) and check({"claims": [], "points": [{"point": "p1"}], "missing": []})
    two = [{"point": "p1", "covered": True}, {"point": "p2", "covered": False}]
    assert check({"claims": [], "points": two})                                          # insufficient 缺 missing
    assert check({"claims": [], "points": two, "missing": []})                           # insufficient missing 条数不对
    assert check({"claims": [], "points": two, "missing": [{"point": "m", "status": "stated_missing"}]}) is None
    assert ra.judge_checker([], None)({"claims": []}) is None                            # 应拒答题：没有要点可判


def test_judge_malformed_claims_and_missing_retried_not_cached_and_tracks_retries(monkeypatch, tmp_path, keys):
    """T16 二轮：非法 claims/supported/missing 走格式错误重试且不写缓存；失败题数与请求重试次数分开统计。"""
    bad_claims = json.dumps({"claims": [42], "points": [{"point": "p", "covered": True}]})
    good_ans = json.dumps({
        "claims": [{"text": "x", "citations": [], "supported": None, "grounded": True}],
        "points": [{"point": "p", "covered": True}],
    })
    bad_sup = json.dumps({
        "claims": [{"text": "x", "citations": [1], "supported": None, "grounded": True}],
        "points": [{"point": "p", "covered": True}],
        "missing": [{"point": "m", "status": "stated_missing"}],
    })
    bad_miss = json.dumps({
        "claims": [],
        "points": [{"point": "p", "covered": True}],
        "missing": [{"point": "m", "status": "invalid_enum"}],
    })
    bad_none = json.dumps({"claims": [42]})

    items = [
        {"id": "a-retry-ok", "question": "q1", "answerable": True,
         "evidence": [[{"doc_id": "d", "quote": "t"}]], "answer_points": ["p"]},
        {"id": "i-fail", "question": "q2", "answerable": False, "refuse_kind": "insufficient",
         "evidence": [[{"doc_id": "d", "quote": "t"}]], "answer_points": ["p"], "missing_point": ["m"]},
        {"id": "n-fail", "question": "q3", "answerable": False, "refuse_kind": "none",
         "evidence": [], "answer_points": []},
    ]
    src = {"n": 1, "doc_id": "d", "access": "public", "text": "t", "citation": "[d]"}
    rows = {
        "a-retry-ok": {"answer": "a [1]", "found": True, "error": None, "sources": [src], "uncited_context": [],
                       "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1},
        "i-fail": {"answer": "b [1]", "found": True, "error": None, "sources": [src], "uncited_context": [],
                   "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1},
        "n-fail": {"answer": "资料中未找到相关说明。", "found": False, "error": None, "sources": [], "uncited_context": [],
                   "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1},
    }
    # a-retry-ok: 1 次非法 + 1 次合法（成功，1 次重试）
    # i-fail: 2 次非法（失败，1 次重试）
    # n-fail: 2 次非法（失败，1 次重试）
    post = fake_post([bad_claims, good_ans, bad_sup, bad_miss, bad_none, bad_none])
    monkeypatch.setattr(llm.httpx, "post", post)
    with llm.use_cache(tmp_path, {"judge"}):
        scores, summary = ra.judge_and_score(items, rows)

    assert len(post.calls) == 6
    assert scores["a-retry-ok"]["judge_status"] == "succeeded" and scores["a-retry-ok"]["points"] == 1.0
    assert scores["i-fail"]["judge_status"] == "failed" and scores["i-fail"]["judge_failed"] is True
    assert scores["n-fail"]["judge_status"] == "failed" and scores["n-fail"]["judge_failed"] is True
    assert summary["n_judge_succeeded"] == 1
    assert summary["n_judge_failed"] == 2
    assert summary["n_judge_not_run"] == 0
    assert summary["n_judge_calls"] == 6
    assert summary["n_judge_retries"] == 3
    assert summary["n_judge_cache_hits"] == 0
    assert summary["refusal_rate"] == 1.0               # n-fail 正常拒答不受评判失败影响
    # 缓存中只能写入合法的那 1 条，非法输出均被禁止写入缓存
    cached = [json.loads(line)["content"] for line in (tmp_path / "judge.jsonl").read_text().splitlines()]
    assert cached == [good_ans]


def test_judge_cache_hits_excluded_from_live_calls_and_batch_survives_malformed_items(monkeypatch, tmp_path, keys):
    """T16 二轮复核：
    1) 缓存命中不计入 n_judge_calls 与 n_judge_retries，单独记入 n_judge_cache_hits；
    2) 首次失败（points=null）重试成功仍正确记录真实请求次数、重试次数与费用用量；
    3) 连续多题中出现 status=[]/{}、points=null 耗尽、citations=[99] 或把 uncited U1 当引用时，
       不中断整批，单列该题评判失败、不写入缓存，后续题目正常完成评判。"""
    src1 = {"n": 1, "doc_id": "d1", "access": "public", "text": "t1", "citation": "[d1]"}
    uncited_bg = {"n": 2, "doc_id": "d2", "access": "public", "text": "bg", "citation": "[d2]"}

    # 场景 A：缓存命中 vs 首次失败重试成功
    it_ok = {"id": "ok1", "question": "q-ok", "answerable": False, "refuse_kind": "none",
             "evidence": [], "answer_points": []}
    row_ok = lambda: {"answer": "资料中未找到相关规定。", "found": False, "error": None, "sources": [],
                      "uncited_context": [], "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1}
    null_pts = json.dumps({"claims": [], "points": None})
    valid_none = json.dumps({"claims": [], "points": []})
    post_a = fake_post([null_pts, valid_none])
    monkeypatch.setattr(llm.httpx, "post", post_a)
    with llm.use_cache(tmp_path, {"judge"}):
        _, s1 = ra.judge_and_score([it_ok], {"ok1": row_ok()})
        _, s2 = ra.judge_and_score([it_ok], {"ok1": row_ok()})

    assert len(post_a.calls) == 2
    assert s1["n_judge_succeeded"] == 1 and s1["n_judge_failed"] == 0
    assert s1["n_judge_calls"] == 2 and s1["n_judge_retries"] == 1 and s1["n_judge_cache_hits"] == 0
    assert s1["cost"]["judge"]["calls"] == 2
    assert s2["n_judge_succeeded"] == 1 and s2["n_judge_failed"] == 0
    assert s2["n_judge_calls"] == 0 and s2["n_judge_retries"] == 0 and s2["n_judge_cache_hits"] == 1
    assert [json.loads(line)["content"] for line in (tmp_path / "judge.jsonl").read_text().splitlines()] == [valid_none]

    # 场景 B：连续 5 题混合——前 4 题分别触发不同非法响应并重试耗尽，第 5 题正常评判成功
    items = [
        {"id": "q-null-pts", "question": "q1", "answerable": False, "refuse_kind": "none",
         "evidence": [], "answer_points": []},
        {"id": "q-bad-status", "question": "q2", "answerable": False, "refuse_kind": "insufficient",
         "evidence": [[{"doc_id": "d1", "quote": "t1"}]], "answer_points": ["p"], "missing_point": ["m1", "m2"]},
        {"id": "q-bad-cit", "question": "q3", "answerable": True,
         "evidence": [[{"doc_id": "d1", "quote": "t1"}]], "answer_points": ["p"]},
        {"id": "q-uncited-ref", "question": "q4", "answerable": True,
         "evidence": [[{"doc_id": "d1", "quote": "t1"}]], "answer_points": ["p"]},
        {"id": "q-tail-ok", "question": "q5", "answerable": True,
         "evidence": [[{"doc_id": "d1", "quote": "t1"}]], "answer_points": ["p"]},
    ]
    rows = {
        "q-null-pts": row_ok(),
        "q-bad-status": {"answer": "a [1]", "found": True, "error": None, "sources": [src1], "uncited_context": [],
                         "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1},
        "q-bad-cit": {"answer": "a [1]", "found": True, "error": None, "sources": [src1], "uncited_context": [],
                      "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1},
        "q-uncited-ref": {"answer": "a [1]", "found": True, "error": None, "sources": [src1],
                          "uncited_context": [uncited_bg], "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1},
        "q-tail-ok": {"answer": "a [1]", "found": True, "error": None, "sources": [src1], "uncited_context": [],
                      "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1},
    }
    bad_status_list = json.dumps({
        "claims": [], "points": [{"point": "p", "covered": True}],
        "missing": [{"point": "m1", "status": []}, {"point": "m2", "status": "stated_missing"}],
    })
    bad_status_dict = json.dumps({
        "claims": [], "points": [{"point": "p", "covered": True}],
        "missing": [{"point": "m1", "status": {}}, {"point": "m2", "status": "stated_missing"}],
    })
    bad_cit_99 = json.dumps({
        "claims": [{"text": "x", "citations": [99], "supported": True, "grounded": True}],
        "points": [{"point": "p", "covered": True}],
    })
    bad_cit_u1_str = json.dumps({
        "claims": [{"text": "x", "citations": ["U1"], "supported": True, "grounded": True}],
        "points": [{"point": "p", "covered": True}],
    })
    bad_cit_uncited_n2 = json.dumps({
        "claims": [{"text": "x", "citations": [2], "supported": True, "grounded": True}],
        "points": [{"point": "p", "covered": True}],
    })
    good_tail = json.dumps({
        "claims": [{"text": "x", "citations": [1], "supported": True, "grounded": True}],
        "points": [{"point": "p", "covered": True}],
    })

    cache_b = tmp_path / "batch"
    post_b = fake_post([
        null_pts, null_pts,
        bad_status_list, bad_status_dict,
        bad_cit_99, bad_cit_99,
        bad_cit_u1_str, bad_cit_uncited_n2,
        good_tail,
    ])
    monkeypatch.setattr(llm.httpx, "post", post_b)
    with llm.use_cache(cache_b, {"judge"}):
        scores_b, sum_b = ra.judge_and_score(items, rows)

    assert len(post_b.calls) == 9
    for fid in ("q-null-pts", "q-bad-status", "q-bad-cit", "q-uncited-ref"):
        assert scores_b[fid]["judge_status"] == "failed" and scores_b[fid]["judge_failed"] is True
        assert rows[fid].get("judge_error")
    assert scores_b["q-tail-ok"]["judge_status"] == "succeeded" and scores_b["q-tail-ok"]["points"] == 1.0
    assert sum_b["n_judge_failed"] == 4 and sum_b["n_judge_succeeded"] == 1
    assert sum_b["n_judge_calls"] == 9 and sum_b["n_judge_retries"] == 4 and sum_b["n_judge_cache_hits"] == 0
    assert [json.loads(line)["content"] for line in (cache_b / "judge.jsonl").read_text().splitlines()] == [good_tail]


def test_judge_points_must_match_count_and_be_boolean():
    """Codex 复现：1 个要点收到两个 true 时覆盖率记 2.0。条数不一致、covered 不是布尔值都算格式错误。"""
    check = ra.judge_checker(["p1"], None)
    assert check({"claims": [], "points": [{"point": "p1", "covered": True}]}) is None
    assert check({"claims": [], "points": [{"point": "p1", "covered": False}]}) is None
    assert check({"claims": [], "points": [{"point": "p1", "covered": True}, {"point": "p1", "covered": True}]})
    assert check({"claims": [], "points": []})
    for bad in ["true", 1, None, "yes"]:
        assert check({"claims": [], "points": [{"point": "p1", "covered": bad}]}), bad
    assert check({"claims": [], "points": [{"point": "p1"}]})                            # 缺 covered
    assert check({"claims": [], "points": ["p1"]})                                       # 不是对象


def test_extra_judge_points_retried_not_scored_over_100(monkeypatch, tmp_path, keys):
    """多返回的要点不再记出 200% 覆盖率：第一次无效重试，第二次合格才算分；两次都无效记评判失败。"""
    over = json.dumps({"claims": [], "points": [{"point": "p", "covered": True}, {"point": "p", "covered": True}]})
    string_bool = json.dumps({"claims": [], "points": [{"point": "p", "covered": "true"}]})
    good = json.dumps({"claims": [], "points": [{"point": "p", "covered": True}]})
    item = {"id": "x", "question": "q", "answerable": True, "evidence": [[{"doc_id": "d", "quote": "t"}]],
            "answer_points": ["p"]}
    src = {"n": 1, "doc_id": "d", "access": "public", "text": "t", "citation": "[d]"}
    row = lambda a: {"answer": a, "found": True, "error": None, "sources": [src], "uncited_context": [],
                     "latency": {"retrieve": 0.1, "generate": 0.1}, "llm_calls": 1}
    post = fake_post([over, good])
    monkeypatch.setattr(llm.httpx, "post", post)
    with llm.use_cache(tmp_path, {"judge"}):
        scores, summary = ra.judge_and_score([item], {"x": row("a [1]")})
    assert scores["x"]["points"] == 1.0 and summary["point_coverage"] == 1.0 and len(post.calls) == 2
    assert [json.loads(l)["content"] for l in (tmp_path / "judge.jsonl").read_text().splitlines()] == [good]
    post2 = fake_post([over, string_bool])
    monkeypatch.setattr(llm.httpx, "post", post2)
    rows = {"x": row("b [1]")}
    with llm.use_cache(tmp_path, {"judge"}):
        scores, summary = ra.judge_and_score([item], rows)
    assert scores["x"].get("judge_failed") and summary["n_judge_failed"] == 1 and len(post2.calls) == 2
    assert summary["point_coverage"] is None


def test_cached_over_count_judge_entry_skipped(monkeypatch, tmp_path, keys):
    """缓存里多要点的旧条目不再被复用：当作未命中，重新请求。"""
    over = json.dumps({"claims": [], "points": [{"point": "p", "covered": True}, {"point": "p", "covered": True}]})
    good = json.dumps({"claims": [], "points": [{"point": "p", "covered": True}]})
    src = [{"n": 1, "doc_id": "d", "citation": "[d]", "validity": "active", "text": "t", "version_note": ""}]
    with llm.use_cache(tmp_path, {"judge"}):
        monkeypatch.setattr(ra, "judge_checker", lambda *a, **kw: (lambda d: None))   # 模拟修复前写进缓存
        monkeypatch.setattr(llm.httpx, "post", fake_post([over]))
        ra.judge("q", "a [1]", src, ["p"])
    monkeypatch.undo()
    monkeypatch.setattr(llm.httpx, "post", post := fake_post([good]))
    with llm.use_cache(tmp_path, {"judge"}) as c:
        out = ra.judge("q", "a [1]", src, ["p"])
    assert c.hits["judge"] == 0 and len(post.calls) == 1 and len(out["points"]) == 1


def test_empty_answer_output_retried_but_normal_refusal_kept(monkeypatch, tmp_path, keys):
    refusal = '{"found": false, "answer": "资料里没有相关规定。"}'
    post = fake_post(["{}", refusal])
    monkeypatch.setattr(llm.httpx, "post", post)
    with llm.use_cache(tmp_path, {"answer"}):
        a = ans.generate("q", [hit(1)])
    assert not a.found and a.text == "资料里没有相关规定。" and len(post.calls) == 2   # {} 触发格式重试
    assert any("格式" in w for w in a.warnings)
    with llm.use_cache(tmp_path, {"answer"}) as c:      # 首次请求（温度 0）当时无效没存，这次重新请求，拿到正常拒答
        ans.generate("q", [hit(1)])
        assert c.hits["answer"] == 0 and len(post.calls) == 3
    with llm.use_cache(tmp_path, {"answer"}) as c:      # 正常拒答照样缓存、复用
        assert not ans.generate("q", [hit(1)]).found
        assert c.hits["answer"] == 1 and len(post.calls) == 3
    check = ans.answer_checker(sufficiency=True)
    assert check({"found": True, "answer": "x"}) and check({"found": True, "answer": " ", "sufficiency": "full"})
    assert check({"sufficiency": "none", "found": False, "answer": ""}) is None


def test_invalid_old_cache_entry_is_skipped_valid_one_kept(monkeypatch, tmp_path, keys):
    """12-13 以前可能存进去的 {}：读缓存时跳过并重新请求；有效条目照样命中。"""
    post = fake_post(['{"found": true, "answer": "oui [1]"}'])
    monkeypatch.setattr(llm.httpx, "post", post)
    with llm.use_cache(tmp_path, {"answer"}):
        ans.generate("q1", [hit(1)])                                                 # 有效条目
    lines = (tmp_path / "answer.jsonl").read_text().splitlines()
    e = json.loads(lines[0])
    with llm.use_cache(tmp_path, {"answer"}):                                        # 伪造一条无效的旧条目（q2 的键）
        ans.generate("q2", [hit(1)])
    bad = json.loads((tmp_path / "answer.jsonl").read_text().splitlines()[1]) | {"content": "{}"}
    (tmp_path / "answer.jsonl").write_text("\n".join([json.dumps(e), json.dumps(bad)]) + "\n")
    n = len(post.calls)
    with llm.use_cache(tmp_path, {"answer"}) as c:
        ans.generate("q1", [hit(1)])
        ans.generate("q2", [hit(1)])
        assert c.hits["answer"] == 1 and c.misses["answer"] == 1
    assert len(post.calls) == n + 1


# ---------- T16 第二轮第二步：历史结果保护、子集重评与真实配置一致性 ----------

def _synthetic_3_items() -> list[dict]:
    base = {"split": "dev", "type": "fact", "lang": "zh", "answerable": True, "private": False, "author": "syn"}
    return [
        base | {"id": "syn-1", "question": "合成问题一？", "reviewed": True,
                "answer_points": ["要点1"], "evidence": [[{"doc_id": "d1", "quote": "证据一"}]]},
        base | {"id": "syn-2", "question": "合成问题二？", "reviewed": True,
                "answer_points": ["要点2"], "evidence": [[{"doc_id": "d1", "quote": "证据二"}]]},
        base | {"id": "syn-3", "question": "合成问题三？", "reviewed": False,
                "answer_points": ["要点3"], "evidence": [[{"doc_id": "d1", "quote": "证据三"}]]},
    ]


def _synthetic_row(q: str, quote: str, *, access: str = "public") -> dict:
    return {
        "question": q,
        "answer": f"回答：{quote} [1]。",
        "found": True,
        "warnings": [],
        "error": None,
        "sources": [{"n": 1, "doc_id": "d1", "access": access, "text": quote, "citation": "d1 · 合成"}],
        "uncited_context": [],
        "llm_calls": 1,
        "usage_rewrite": [],
        "usage_answer": [{"role": "answer", "provider": "deepseek", "request_model": "deepseek-flash",
                          "prompt": 200, "completion": 50}],
        "latency": {"retrieve": 0.25, "generate": 1.45},
    }


def test_judge_only_reviewed_and_quick_preserve_original_bytes_and_record_configs(monkeypatch, tmp_path):
    """3 道历史回答（2 道已审核）：重评已审核子集与 quick 子集后：
    1) 原始结果文件逐字节不变；
    2) 新结果单独保存，rows/scores/summary 严格对应选中子集（允许原文件含额外题目）；
    3) 保留原生成配置，缺失项标 unknown，单独记录本次评判配置；
    4) 复用历史回答时不计真实端到端延迟。"""
    from contextlib import nullcontext

    items = _synthetic_3_items()
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    orig_payload = {
        "summary": {
            "n_answerable": 3,
            "version_rules": True,
            # 模拟历史文件未记录 engine / condition_align / function_calling / answer llm
            "llm": {"rewrite": {"provider": "deepseek", "host": "api.deepseek.com",
                                "model": "deepseek-old-rw", "thinking": "off"}},
        },
        "scores": {it["id"]: {"points": 0.5} for it in items},
        "rows": {
            "syn-1": _synthetic_row("合成问题一？", "证据一"),
            "syn-2": _synthetic_row("合成问题二？", "证据二"),
            "syn-3": _synthetic_row("合成问题三？", "证据三"),
        },
    }
    orig_file = res_dir / "answer-dev.json"
    orig_bytes = json.dumps(orig_payload, ensure_ascii=False, indent=1).encode("utf-8")
    orig_file.write_bytes(orig_bytes)

    (tmp_path / "quick-dev.txt").write_text("syn-1\n", encoding="utf-8")

    def fake_judge(question, answer, sources, points, **kw):
        return {
            "claims": [{"text": answer, "citations": [1], "supported": True, "grounded": True}],
            "points": [{"point": p, "covered": True} for p in points],
        }

    monkeypatch.setattr(ra, "load", lambda split, priv=False: [dict(x) for x in items])
    monkeypatch.setattr(ra, "results_dir", lambda priv: res_dir)
    monkeypatch.setattr(ra, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(runopts, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(ra, "use_cache", lambda folder, roles: nullcontext(None))
    monkeypatch.setattr(ra, "judge", fake_judge)
    monkeypatch.setattr(runopts, "confirm_budget", lambda total, args: None)
    # 故意将当前进程的生成配置改成不同值，验证 --judge-only 绝不会拿当前生成配置冒充历史生成配置
    monkeypatch.setattr(settings, "agent_engine", "agent")
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "verify_condition_align", True)
    monkeypatch.setattr(settings, "agent_function_calling", True)
    monkeypatch.setattr(settings, "llm_preset", "dev")

    # 1) 重新评判已审核子集（2 题）
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--reviewed-only", "--yes"])
    ra.main()

    assert orig_file.read_bytes() == orig_bytes
    rev_file = res_dir / "answer-dev-reviewed-dev-rejudge.json"
    assert rev_file.exists()
    rev_data = json.loads(rev_file.read_text(encoding="utf-8"))
    assert sorted(rev_data["rows"]) == ["syn-1", "syn-2"]
    assert sorted(rev_data["scores"]) == ["syn-1", "syn-2"]
    s = rev_data["summary"]
    assert s["n_answerable"] == 2 and s["n_unanswerable"] == 0 and s["subset"]["n_items"] == 2
    assert s["generation_reused"] is True
    # 原文件已有的 version_rules=True 与 rewrite 模型被保留；原文件缺失的项统一标记为 "unknown"
    assert s["version_rules"] is True
    assert s["engine"] == "unknown"
    assert s["condition_align"] == "unknown"
    assert s["function_calling"] == "unknown"
    assert s["generation_config"]["llm"]["rewrite"]["model"] == "deepseek-old-rw"
    assert s["generation_config"]["llm"]["answer"] == "unknown"
    assert s["generation_config"]["verifier"]["v1"] == "unknown"
    assert s["generation_config"]["reused_from"] == "answer-dev.json"
    # 本次评判配置单独记录为千问 dev 配置
    assert s["judge_config"]["llm"]["provider"] == "qwen"
    assert s["llm"]["judge"]["provider"] == "qwen"
    # 复用历史回答不得将历史耗时标为本次真实端到端延迟
    assert s["latency_valid"] is False
    assert s["latency_p50"] is None and s["latency_p95"] is None
    assert s["latency_mean"] is None and s["latency_no_rewrite_p95"] is None

    # 2) 重新评判 quick 子集（1 题），原文件与上一份重评文件均逐字节不变
    rev_bytes = rev_file.read_bytes()
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--quick", "--yes"])
    ra.main()
    assert orig_file.read_bytes() == orig_bytes
    assert rev_file.read_bytes() == rev_bytes
    quick_file = res_dir / "answer-dev-quick-dev-rejudge.json"
    assert quick_file.exists()
    q_data = json.loads(quick_file.read_text(encoding="utf-8"))
    assert list(q_data["rows"]) == ["syn-1"] and list(q_data["scores"]) == ["syn-1"]
    assert q_data["summary"]["n_answerable"] == 1


def test_judge_only_aborts_before_llm_on_missing_items_conflicts_or_privacy_leak(monkeypatch, tmp_path):
    """缺少选中题目、题号冲突（重复键、内部 id 不符、同题号问题文本冲突）或跨公开/私有复用时，在调用模型前报错。"""
    from contextlib import nullcontext

    items = _synthetic_3_items()[:2]
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    priv_dir = tmp_path / "private"
    priv_dir.mkdir()

    monkeypatch.setattr(ra, "load", lambda split, priv=False: [dict(x) for x in items])
    monkeypatch.setattr(ra, "results_dir", lambda priv: (priv_dir / "results") if priv else res_dir)
    monkeypatch.setattr(ra, "PRIVATE_DIR", priv_dir)
    monkeypatch.setattr(ra, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(ra, "use_cache", lambda folder, roles: nullcontext(None))
    monkeypatch.setattr(ra, "judge", lambda *a, **kw: pytest.fail("校验失败前不应发起任何评判调用"))
    monkeypatch.setattr(runopts, "confirm_budget", lambda total, args: None)

    orig_file = res_dir / "answer-dev.json"

    # 1) 缺少选中题目 syn-2
    payload_missing = {"summary": {}, "scores": {}, "rows": {"syn-1": _synthetic_row("合成问题一？", "证据一")}}
    b1 = json.dumps(payload_missing, ensure_ascii=False).encode("utf-8")
    orig_file.write_bytes(b1)
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--yes"])
    with pytest.raises(SystemExit, match="缺少选中题目"):
        ra.main()
    assert orig_file.read_bytes() == b1

    # 2) JSON 中存在重复题号键
    dup_json = ('{"summary": {}, "rows": {'
                '"syn-1": {"question": "合成问题一？", "answer": "a", "found": true, "sources": []}, '
                '"syn-1": {"question": "合成问题一？", "answer": "b", "found": true, "sources": []}, '
                '"syn-2": {"question": "合成问题二？", "answer": "c", "found": true, "sources": []}}}').encode("utf-8")
    orig_file.write_bytes(dup_json)
    with pytest.raises(SystemExit, match="重复键"):
        ra.main()
    assert orig_file.read_bytes() == dup_json

    # 3) 内部 id 字段与题号键冲突
    bad_id = {"summary": {}, "rows": {
        "syn-1": _synthetic_row("合成问题一？", "证据一") | {"id": "syn-999"},
        "syn-2": _synthetic_row("合成问题二？", "证据二"),
    }}
    orig_file.write_text(json.dumps(bad_id, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="题号冲突"):
        ra.main()

    # 4) 同一题号对应的问题文本不一致
    bad_q = {"summary": {}, "rows": {
        "syn-1": _synthetic_row("完全不同的另一个问题？", "证据一"),
        "syn-2": _synthetic_row("合成问题二？", "证据二"),
    }}
    orig_file.write_text(json.dumps(bad_q, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="题号冲突"):
        ra.main()

    # 5) 公开模式下复用含非公开片段的历史结果被拒绝
    priv_leak = {"summary": {}, "rows": {
        "syn-1": _synthetic_row("合成问题一？", "证据一", access="private_local"),
        "syn-2": _synthetic_row("合成问题二？", "证据二"),
    }}
    orig_file.write_text(json.dumps(priv_leak, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="公开模式禁止复用"):
        ra.main()

    # 6) 选中题集自身存在重复 id
    monkeypatch.setattr(ra, "load", lambda split, priv=False: [dict(items[0]), dict(items[0])])
    with pytest.raises(SystemExit, match="重复题号"):
        ra.main()


def test_answer_and_retrieval_protect_outputs_record_effective_configs_and_strip_secrets(monkeypatch, tmp_path):
    """作答与检索入口：
    1) 同名重复运行、不同配置、不同子集、相同标签均不覆盖旧结果，公开与私有目录严格隔离；
    2) 记录实际生效的引擎、版本规则、条件核验、Function Calling、检索参数、模型与缓存；
    3) 绝不写入密钥、数据库连接串或私有目录路径。"""
    from contextlib import nullcontext
    from app.retrieval.pipeline import Result

    items = _synthetic_3_items()
    pub_dir = tmp_path / "pub_results"
    priv_dir = tmp_path / "priv_results"
    secret_key = "sk-TOP-SECRET-KEY-DO-NOT-LEAK"
    secret_db = "postgresql://sec_user:sec_pwd@127.0.0.1:5432/sec_db"
    secret_priv_path = tmp_path / "secret_private_vault" / "llm_cache"

    monkeypatch.setattr(settings, "deepseek_api_key", secret_key)
    monkeypatch.setattr(settings, "qwen_api_key", secret_key)
    monkeypatch.setattr(settings, "database_url", secret_db)
    monkeypatch.setattr(runopts, "LLM_CACHE_DIR", secret_priv_path)
    monkeypatch.setattr(ra, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(rr, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(ra, "results_dir", lambda priv: priv_dir if priv else pub_dir)
    monkeypatch.setattr(rr, "results_dir", lambda priv: priv_dir if priv else pub_dir)
    monkeypatch.setattr(ra, "load", lambda split, priv=False: [dict(x) | ({"private": True} if priv else {}) for x in items])
    monkeypatch.setattr(rr, "load", lambda split, priv=False: [dict(x) | ({"private": True} if priv else {}) for x in items])
    monkeypatch.setattr(ra, "load_cache", lambda priv: {x["question"]: {"variants": ["v"], "source": "llm"} for x in items})
    monkeypatch.setattr(rr, "load_cache", lambda priv: {x["question"]: {"variants": ["v"], "source": "llm"} for x in items})
    monkeypatch.setattr(ra, "save_cache", lambda cache, priv: None)
    monkeypatch.setattr(rr, "save_cache", lambda cache, priv: None)
    monkeypatch.setattr(runopts, "confirm_budget", lambda total, args: None)

    monkeypatch.setattr(ra, "run_generation", lambda its, **kw: {
        it["id"]: _synthetic_row(it["question"], it["evidence"][0][0]["quote"],
                                 access="private_local" if kw.get("private") else "public")
        for it in its
    })
    monkeypatch.setattr(ra, "judge", lambda q, a, s, pts, **kw: {
        "claims": [{"text": a, "citations": [1], "supported": True, "grounded": True}],
        "points": [{"point": p, "covered": True} for p in pts],
    })

    # A. run_answer：graph 引擎下即使 agent_function_calling=True，实际生效的 function_calling 必须记为 False；
    #    v23=False 时即使 verify_condition_align=True，实际生效的 condition_align 必须记为 False
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(settings, "agent_function_calling", True)
    monkeypatch.setattr(settings, "verify_v23", False)
    monkeypatch.setattr(settings, "verify_condition_align", True)
    monkeypatch.setattr(settings, "version_rules", False)

    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--tag", "same", "--yes"])
    ra.main()
    f1 = pub_dir / "answer-dev-same.json"
    assert f1.exists()
    f1_bytes = f1.read_bytes()
    d1 = json.loads(f1.read_text(encoding="utf-8"))
    assert d1["summary"]["engine"] == "graph"
    assert d1["summary"]["function_calling"] is False
    assert d1["summary"]["condition_align"] is False
    assert d1["summary"]["version_rules"] is False

    # 相同标签 + 不同配置（切到 agent 引擎 + v23=True + version_rules=True）：自动另存为 -run2，原文件逐字节不变
    monkeypatch.setattr(settings, "agent_engine", "agent")
    monkeypatch.setattr(settings, "verify_v23", True)
    monkeypatch.setattr(settings, "version_rules", True)
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--tag", "same", "--yes"])
    ra.main()
    f2 = pub_dir / "answer-dev-same-run2.json"
    assert f2.exists() and f1.read_bytes() == f1_bytes
    d2 = json.loads(f2.read_text(encoding="utf-8"))
    assert d2["summary"]["engine"] == "agent"
    assert d2["summary"]["function_calling"] is True
    assert d2["summary"]["condition_align"] is True
    assert d2["summary"]["version_rules"] is True
    assert "answer" not in d2["summary"]["generation_config"]["cache"]["llm_call_cache_roles"]

    # 不同子集（--reviewed-only）与 --private 目录隔离
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--reviewed-only", "--yes"])
    ra.main()
    assert (pub_dir / "answer-dev-reviewed.json").exists() and not priv_dir.exists()

    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--private", "--yes"])
    ra.main()
    assert (priv_dir / "answer-dev.json").exists()
    assert len(list(pub_dir.glob("*.json"))) == 3

    # B. run_retrieval：验证同名重复运行保护 + 版本规则传递 + 脱敏
    seen_ret_versions = []

    def fake_ret(conn, idx, emb, model, q, k, mode, use_rw, priv, has_vec, **kw):
        seen_ret_versions.append(kw.get("versions"))
        return Result([], mode, kw.get("rw") or rw.Rewrite(q))

    monkeypatch.setattr(rr, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(rr, "build_index", lambda conn, priv: object())
    monkeypatch.setattr(rr, "get_embedder", lambda model: type("E", (), {"encode": lambda s, t: [[0.0] * 4 for _ in t]})())
    monkeypatch.setattr(rr, "retrieve", fake_ret)

    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(sys, "argv", ["run_retrieval", "dev", "--no-rewrite"])
    rr.main()
    r1 = pub_dir / "dev-hybrid-norewrite.json"
    assert r1.exists()
    r1_bytes = r1.read_bytes()
    assert json.loads(r1.read_text(encoding="utf-8"))["config"]["version_rules"] is False

    # 同名再次运行：自动另存为 -run2，原文件逐字节不变
    rr.main()
    r2 = pub_dir / "dev-hybrid-norewrite-run2.json"
    assert r2.exists() and r1.read_bytes() == r1_bytes

    # 打开版本规则：实际传入 retrieve(versions=True) 且报告记录 version_rules=True
    seen_ret_versions.clear()
    monkeypatch.setattr(settings, "version_rules", True)
    monkeypatch.setattr(sys, "argv", ["run_retrieval", "dev", "--no-rewrite"])
    rr.main()
    r3 = pub_dir / "dev-hybrid-norewrite-vrules.json"
    assert r3.exists() and all(v is True for v in seen_ret_versions)
    assert json.loads(r3.read_text(encoding="utf-8"))["config"]["version_rules"] is True

    # 检查全部落盘文件中绝不包含密钥、数据库连接串或私有缓存路径
    for p in [*pub_dir.glob("*"), *priv_dir.glob("*")]:
        raw = p.read_text(encoding="utf-8")
        assert secret_key not in raw
        assert "sec_pwd" not in raw and secret_db not in raw
        assert str(secret_priv_path) not in raw and "secret_private_vault" not in raw


def test_run_retrieval_version_rules_on_and_off_with_temp_db(test_db, monkeypatch, tmp_path):
    """使用真实临时 PostgreSQL 数据库验证 run_retrieval 开启与关闭版本规则均真实生效，且结果互不覆盖。"""
    from contextlib import nullcontext
    from datetime import date
    from pathlib import Path
    from app.ingest.manifest import DocRecord
    from app.ingest.models import Chunk, Section
    from app.ingest.store import write_document
    from app.retrieval.vector import refresh_table_embeddings

    # 写入同族两学年公开合成表格文档：2025-26（archived）在纯向量/字面上排第 1，2026-27（active）为当前适用版本
    for did, ay, val, txt in [
        ("syn-fs25", "2025-26", "archived", "Tuition payment deadline | synalpha schedule 15 Oct 2025"),
        ("syn-fs26", "2026-27", "active", "Tuition payment deadline | synalpha schedule 20 Oct 2026"),
    ]:
        rec = DocRecord(
            doc_id=did, title="Synthetic Exchange Fact Sheet", type="pdf", lang="en",
            version="1.0", validity=val, access="public", url=f"https://example.org/{did}",
            local_path=f"docs/{did}.pdf", sha256=("1" if did.endswith("25") else "2") * 64,
            downloaded_at="2026-09-01", publisher="SYN", path=Path(f"docs/{did}.pdf"),
        )
        sec = Section(f"{did}#t1", did, None, 1, "table", "Deadlines", ["Deadlines"], 1, 1, 1)
        chunks = [Chunk(f"{did}#t1:1", sec.section_id, 1, f"[Deadlines] {txt}", "en", len(txt))]
        write_document(test_db, rec, [sec], chunks)
        with test_db.transaction():
            test_db.execute(
                "INSERT INTO document_family (family_id, title, publisher, doc_kind) "
                "VALUES ('syn-fs', 'Synthetic Exchange Fact Sheet', 'SYN', 'guide') "
                "ON CONFLICT (family_id) DO UPDATE SET title = EXCLUDED.title"
            )
            test_db.execute(
                "UPDATE document_version SET family_id = 'syn-fs', academic_year = %s, validity = %s, "
                "version_status = 'confirmed', checked_at = %s WHERE doc_id = %s",
                (ay, val, date(2026, 12, 11), did),
            )

    def unit(slot: int, extra: tuple[int, float] | None = None) -> list[float]:
        v = [0.0] * 1024
        v[slot] = 1.0
        if extra is not None:
            v[extra[0]] = extra[1]
        norm = sum(x * x for x in v) ** 0.5
        return [x / norm for x in v]

    q_text = "When is the synalpha tuition payment deadline?"
    v_q = unit(20)
    v_26 = unit(20, (21, 0.25))

    class SynthEmb:
        name = settings.embedding_model

        def encode(self, texts):
            out = []
            for t in texts:
                if "2026-27" in t or "20 Oct 2026" in t:
                    out.append(v_26)
                else:
                    out.append(v_q)
            return out

    refresh_table_embeddings(test_db, SynthEmb())

    syn_items = [{
        "id": "syn-v01", "split": "dev", "type": "version", "lang": "en",
        "question": q_text, "as_of": "2026-12-11", "answerable": True, "private": False,
        "reviewed": True, "tags": ["exact"], "answer_points": ["20 Oct 2026"],
        "evidence": [[{"doc_id": "syn-fs26", "quote": "20 Oct 2026"}]],
    }]
    out_dir = tmp_path / "ret_db_results"
    monkeypatch.setattr(rr, "connect", lambda: nullcontext(test_db))
    monkeypatch.setattr(rr, "get_embedder", lambda model: SynthEmb())
    monkeypatch.setattr(rr, "load", lambda split, priv=False: [dict(x) for x in syn_items])
    monkeypatch.setattr(rr, "results_dir", lambda priv: out_dir)
    monkeypatch.setattr(rr, "EVALS_DIR", tmp_path)

    # 1) 关闭版本规则：旧版 syn-fs25 排第 1，现行版 syn-fs26 排第 2（hit@1 = 0.0）
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(sys, "argv", ["run_retrieval", "dev", "--mode", "vector", "--no-rewrite"])
    rr.main()
    off_path = out_dir / "dev-vector-norewrite.json"
    assert off_path.exists()
    off_bytes = off_path.read_bytes()
    off_data = json.loads(off_path.read_text(encoding="utf-8"))
    assert off_data["config"]["version_rules"] is False
    assert off_data["rows"][0]["ranks"] == [2] and off_data["summary"]["全部"]["hit@1"] == 0.0

    # 2) 开启版本规则：现行版 syn-fs26 升至第 1（hit@1 = 1.0），且原结果文件逐字节不变
    monkeypatch.setattr(settings, "version_rules", True)
    monkeypatch.setattr(sys, "argv", ["run_retrieval", "dev", "--mode", "vector", "--no-rewrite"])
    rr.main()
    on_path = out_dir / "dev-vector-norewrite-vrules.json"
    assert on_path.exists() and off_path.read_bytes() == off_bytes
    on_data = json.loads(on_path.read_text(encoding="utf-8"))
    assert on_data["config"]["version_rules"] is True
    assert on_data["rows"][0]["ranks"] == [1] and on_data["summary"]["全部"]["hit@1"] == 1.0


def test_judge_only_source_ambiguity_legacy_privacy_redaction_and_as_of_conflict(monkeypatch, tmp_path):
    """T16 二轮第二步返修：
    1) 同实验存在原始文件与 -run2 时，自动选择必须报错提示 --source（保留单文件与显式 --source）；
    2) 自动选择与显式 --source 两条路径均拦截旧版 summary.retrieval.include_private=true 等隐私标记；
    3) 历史模型配置与缓存配置严格按白名单脱敏，不透传 api_key、私有路径或连接串；
    4) 启用版本规则且历史回答与当前题目明确 as_of 冲突时，在任何模型调用前终止整批评判（保留缺 as_of 兼容）。"""
    from contextlib import nullcontext

    items = _synthetic_3_items()
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    priv_dir = tmp_path / "private"
    priv_dir.mkdir()

    def mk_payload(tag_text: str, *, summary_extra: dict | None = None, as_of_map: dict | None = None) -> dict:
        rows = {}
        for it in items:
            r = _synthetic_row(it["question"], it["evidence"][0][0]["quote"]) | {"answer": f"{tag_text} [1]"}
            if as_of_map and it["id"] in as_of_map:
                r["as_of"] = as_of_map[it["id"]]
            rows[it["id"]] = r
        return {"summary": {"engine": "graph", "version_rules": True} | (summary_extra or {}), "rows": rows}

    calls: list[str] = []

    def fake_judge(q, answer, sources, points, **kw):
        calls.append(answer)
        return {"claims": [], "points": [{"point": p, "covered": True} for p in points]}

    monkeypatch.setattr(ra, "load", lambda split, priv=False: [dict(x) for x in items])
    monkeypatch.setattr(ra, "results_dir", lambda priv: res_dir)
    monkeypatch.setattr(ra, "PRIVATE_DIR", priv_dir)
    monkeypatch.setattr(ra, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(ra, "use_cache", lambda folder, roles: nullcontext(None))
    monkeypatch.setattr(ra, "judge", fake_judge)
    monkeypatch.setattr(runopts, "confirm_budget", lambda total, args: None)

    p1 = res_dir / "answer-dev.json"
    p2 = res_dir / "answer-dev-run2.json"
    p1.write_text(json.dumps(mk_payload("首轮"), ensure_ascii=False), encoding="utf-8")
    p2.write_text(json.dumps(mk_payload("次轮"), ensure_ascii=False), encoding="utf-8")

    # 1) 多份同实验历史文件：不传 --source 时在模型调用前报错提示 --source
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--reviewed-only", "--no-cache", "--yes"])
    with pytest.raises(SystemExit, match="--source"):
        ra.main()
    assert calls == []

    # 显式指定 --source 选次轮成功，原文件均逐字节不变
    b1, b2 = p1.read_bytes(), p2.read_bytes()
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--reviewed-only", "--no-cache",
                                      "--source", str(p2), "--yes"])
    ra.main()
    assert calls == ["次轮 [1]", "次轮 [1]"]
    assert p1.read_bytes() == b1 and p2.read_bytes() == b2
    p2.unlink()
    calls.clear()

    # 2) 旧版 summary.retrieval.include_private=true：自动选择与显式 --source 两条路径均在调用前拒绝
    priv_payload = mk_payload("私密", summary_extra={"retrieval": {"include_private": True}})
    p1.write_text(json.dumps(priv_payload, ensure_ascii=False), encoding="utf-8")
    for extra_args in ([], ["--source", str(p1)]):
        monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--reviewed-only",
                                          "--no-cache", *extra_args, "--yes"])
        with pytest.raises(SystemExit, match="公开模式禁止复用"):
            ra.main()
    assert calls == []

    # 3) 历史模型/缓存配置脱敏：保留合法模型名与缓存角色，彻底过滤 api_key、连接串与私有路径
    dirty = mk_payload("脱敏测试", summary_extra={
        "llm": {
            "answer": {"provider": "qwen", "model": "synthetic-ans", "api_key": "SYN_SECRET_KEY",
                       "base_url": "https://user:pass@secret.local/v1"},
            "rewrite": {"provider": "deepseek", "model": "/private/secret/path"},
        },
        "cache": {
            "path": "/fake_private_dir/cache.jsonl",
            "rewrite_disk_cache": "current",
            "llm_call_cache_roles": ["answer", "unknown_role"],
        },
    })
    p1.write_text(json.dumps(dirty, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--reviewed-only", "--no-cache", "--yes"])
    ra.main()
    latest_raw = (res_dir / "answer-dev-reviewed-rejudge-run2.json").read_text(encoding="utf-8")
    latest = json.loads(latest_raw)
    assert "SYN_SECRET_KEY" not in latest_raw and "/fake_private_dir/" not in latest_raw
    assert "/private/secret/path" not in latest_raw and "user:pass" not in latest_raw
    assert latest["summary"]["llm"]["answer"] == {"provider": "qwen", "model": "synthetic-ans"}
    assert latest["summary"]["generation_config"]["cache"] == {
        "rewrite_disk_cache": "current", "llm_call_cache_roles": ["answer"],
    }
    calls.clear()

    # 4) 启用版本规则且历史 as_of 与当前题明确 as_of 冲突：整批在任何模型调用前终止
    items[1]["as_of"] = "2028-04-01"
    p1.write_text(json.dumps(mk_payload("日期冲突", as_of_map={"syn-2": "2027-04-01"}), ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--reviewed-only", "--no-cache", "--yes"])
    with pytest.raises(SystemExit, match="版本日期冲突"):
        ra.main()
    assert calls == []

    # 历史缺少 as_of 或与当前 as_of 一致时保持正常兼容
    p1.write_text(json.dumps(mk_payload("日期一致", as_of_map={"syn-2": "2028-04-01"}), ensure_ascii=False), encoding="utf-8")
    ra.main()
    assert len(calls) == 2


def test_concurrent_interleaved_answer_and_retrieval_preserve_both_results(monkeypatch, tmp_path):
    """并发/交错运行作答与检索入口时，通过原子占位保证两份结果均完整保留，不发生后者覆盖前者；异常退出不留空占位。"""
    from contextlib import nullcontext
    from app.retrieval.pipeline import Result

    items = _synthetic_3_items()[:2]
    res_dir = tmp_path / "concurrent_results"
    res_dir.mkdir()

    # A. 交错运行 run_answer --judge-only（与 Codex 复现场景一致）
    src_a = res_dir / "answer-dev.json"
    src_b = res_dir / "answer-dev-run2.json"
    mk = lambda txt: {"summary": {"engine": "graph", "version_rules": False}, "rows": {
        it["id"]: _synthetic_row(it["question"], it["evidence"][0][0]["quote"]) | {"answer": txt} for it in items
    }}
    src_a.write_text(json.dumps(mk("首轮回答"), ensure_ascii=False), encoding="utf-8")
    src_b.write_text(json.dumps(mk("次轮回答"), ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(ra, "load", lambda split, priv=False: [dict(x) for x in items])
    monkeypatch.setattr(ra, "results_dir", lambda priv: res_dir)
    monkeypatch.setattr(ra, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(ra, "use_cache", lambda folder, roles: nullcontext(None))
    monkeypatch.setattr(runopts, "confirm_budget", lambda total, args: None)

    reentered = []

    def interleaved_judge(q, answer, sources, points, **kw):
        if not reentered:
            reentered.append(True)
            monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--no-cache",
                                              "--source", str(src_b), "--yes"])
            ra.main()
        return {"claims": [], "points": [{"point": p, "covered": True} for p in points]}

    monkeypatch.setattr(ra, "judge", interleaved_judge)
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--no-cache",
                                      "--source", str(src_a), "--yes"])
    ra.main()
    rejudge_outs = [json.loads(p.read_text(encoding="utf-8")) for p in res_dir.glob("*-rejudge*.json")]
    assert sorted(d["rows"]["syn-1"]["answer"] for d in rejudge_outs) == ["次轮回答", "首轮回答"]

    # B. 交错运行 run_retrieval：两次交错检索均保留独立输出文件
    ret_dir = tmp_path / "concurrent_ret"
    ret_dir.mkdir()
    monkeypatch.setattr(rr, "load", lambda split, priv=False: [dict(x) for x in items[:1]])
    monkeypatch.setattr(rr, "results_dir", lambda priv: ret_dir)
    monkeypatch.setattr(rr, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(rr, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(rr, "build_index", lambda conn, priv: object())
    monkeypatch.setattr(rr, "get_embedder", lambda model: type("E", (), {"encode": lambda s, t: [[0.0] * 4 for _ in t]})())

    ret_reentered = []

    def interleaved_retrieve(conn, idx, emb, model, q, k, mode, use_rw, priv, has_vec, **kw):
        if not ret_reentered:
            ret_reentered.append(True)
            monkeypatch.setattr(sys, "argv", ["run_retrieval", "dev", "--no-rewrite"])
            rr.main()
        return Result([], mode, kw.get("rw") or rw.Rewrite(q))

    monkeypatch.setattr(rr, "retrieve", interleaved_retrieve)
    monkeypatch.setattr(sys, "argv", ["run_retrieval", "dev", "--no-rewrite"])
    rr.main()
    ret_files = sorted(p.name for p in ret_dir.glob("*.json"))
    assert ret_files == ["dev-hybrid-norewrite-run2.json", "dev-hybrid-norewrite.json"]

    # C. 占位后中途异常退出：自动清理空占位文件，不污染结果目录
    def failing_retrieve(*a, **kw):
        raise RuntimeError("simulated db crash")

    monkeypatch.setattr(rr, "retrieve", failing_retrieve)
    with pytest.raises(RuntimeError, match="simulated db crash"):
        rr.main()
    assert sorted(p.name for p in ret_dir.glob("*.json")) == ret_files
