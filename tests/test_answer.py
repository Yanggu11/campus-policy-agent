"""回答生成的测试：不联网，大模型调用用假函数替换。"""
from fastapi.testclient import TestClient

from app import answer as ans
from app import main
from app.config import settings
from app.llm import LLMError
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite


def hit(i: int, validity: str = "unknown") -> Hit:
    return Hit(f"c{i}", 0.1, f"texte {i}", "fr", f"cl-{i:03d}", f"Doc {i}", ["root", f"Sec {i}"], i, None, None,
               validity, "public", f"https://example.org/{i}")


HITS = [hit(1), hit(2), hit(3, "archived")]


def fake_llm(payload):
    def f(prompt, **kw):
        f.prompt = prompt
        return payload
    return f


def test_markers_normalized_and_renumbered():
    # 模型引用了 [3] 和 [1, 3]：按第一次出现的顺序改成 [1] [2]，重复的合并
    text, order, invalid = ans.renumber("A [3]. B [1, 3]【3】. C [9].", 3)
    assert text == "A [1]. B [2][1]. C."
    assert order == [3, 1] and invalid == [9]


def test_answer_cites_only_used_sources(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setattr(ans, "chat_json", fake_llm({"found": True, "answer": "需要提交证明 [2]。"}))
    a = ans.generate("缺勤怎么办", HITS)
    assert a.found and a.text == "需要提交证明 [1]。"
    assert [s["doc_id"] for s in a.sources] == ["cl-002"] and a.sources[0]["n"] == 1
    assert a.warnings == []


def test_context_numbers_sources_with_code_generated_citation(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = fake_llm({"found": True, "answer": "x [1]"})
    monkeypatch.setattr(ans, "chat_json", llm)
    ans.generate("q", HITS)
    assert "[1] 出处：[cl-001 · Doc 1 · Sec 1 · p.1]\n" in llm.prompt          # unknown 不标状态
    assert "[3] 出处：[cl-003 · Doc 3 · Sec 3 · p.3]｜状态：archived" in llm.prompt


def test_warnings_for_no_citation_invalid_number_and_archived(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setattr(ans, "chat_json", fake_llm({"found": True, "answer": "没有出处的回答"}))
    assert "回答没有标出处，可能不可靠" in ans.generate("q", HITS).warnings
    monkeypatch.setattr(ans, "chat_json", fake_llm({"found": True, "answer": "旧规定 [3] [7]"}))
    w = ans.generate("q", HITS).warnings
    assert any("[7]" in x for x in w) and any("时效" in x for x in w)


def test_not_found_uses_question_language(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setattr(ans, "chat_json", fake_llm({"found": False, "answer": ""}))
    a = ans.generate("How much is the gym membership?", HITS)
    assert not a.found and a.text.startswith("Sorry")
    assert ans.generate("食堂几点开门", []).text.startswith("抱歉")


def test_llm_failure_returns_retrieved_sources(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")

    def boom(*a, **kw):
        raise LLMError("timeout")
    monkeypatch.setattr(ans, "chat_json", boom)
    a = ans.generate("q", HITS)
    assert a.error and len(a.sources) == 3 and not a.found


def test_ask_endpoint(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")

    class FakeConn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(main, "connect", lambda: FakeConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    import app.agent.run as run
    monkeypatch.setattr(run, "retrieve", lambda *a, **kw: Result(HITS, "hybrid", Rewrite("q")))   # /ask 走共用入口
    monkeypatch.setattr(ans, "chat_json", fake_llm({"found": True, "answer": "Réponse [1]."}))
    r = TestClient(main.app).get("/ask", params={"q": "absence examen"}).json()
    assert r["answer"] == "Réponse [1]." and r["sources"][0]["citation"].startswith("[cl-001")
    assert set(r["timing_ms"]) == {"retrieve", "generate"}


def test_format_error_retried_once(monkeypatch):
    # V0：第一次坏 JSON → 温度 0.2 重试一次；截断时 max_tokens 加大一半
    from app.llm import LLMFormatError
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    calls = []

    def flaky(prompt, **kw):
        calls.append(kw)
        if len(calls) == 1:
            raise LLMFormatError("输出被截断", truncated=True)
        return {"found": True, "answer": "Réponse [1]."}
    monkeypatch.setattr(ans, "chat_json", flaky)
    a = ans.generate("q", HITS)
    assert a.found and not a.error and len(calls) == 2
    assert calls[1]["temperature"] == ans.RETRY_TEMPERATURE
    assert calls[1]["max_tokens"] == int(settings.answer_max_tokens * 1.5)
    assert any("重试" in w for w in a.warnings)


def test_format_error_twice_gives_error(monkeypatch):
    from app.llm import LLMFormatError
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    calls = []

    def bad(prompt, **kw):
        calls.append(kw)
        raise LLMFormatError("坏 JSON")
    monkeypatch.setattr(ans, "chat_json", bad)
    a = ans.generate("q", HITS)
    assert a.error and not a.found and len(calls) == 2
    assert calls[1]["max_tokens"] == settings.answer_max_tokens      # 不是截断，不加额度


def test_timeout_not_retried(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    calls = []

    def slow(prompt, **kw):
        calls.append(kw)
        raise LLMError("timeout")
    monkeypatch.setattr(ans, "chat_json", slow)
    assert ans.generate("q", HITS).error and len(calls) == 1


# ---------- Verifier 流程（answer_verified）----------

def seq_llm(*payloads):
    """按顺序返回几次大模型输出，并记下每次的 system 和 prompt。"""
    calls = []

    def f(prompt, **kw):
        calls.append({"prompt": prompt, **kw})
        return payloads[min(len(calls), len(payloads)) - 1]
    f.calls = calls
    return f


def verified_hits():
    return [Hit(f"c{i}", 0.1, t, "fr", f"cl-{i:03d}", f"Doc {i}", ["root", f"Sec {i}"], i, None, None,
                "unknown", "public", f"https://example.org/{i}")
            for i, t in enumerate(["La CVEC coûte 105 €.", "texte sans rapport", "autre texte"], 1)]


def test_full_answer_needs_one_call(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = seq_llm({"sufficiency": "full", "missing": [], "missing_queries": [], "found": True,
                   "answer": "CVEC 是 105 欧元 [1]。"})
    monkeypatch.setattr(ans, "chat_json", llm)
    more_calls = []
    a = ans.answer_verified("CVEC 多少钱？", verified_hits(), lambda qs, n: more_calls.append((qs, n)) or [])
    assert a.found and len(llm.calls) == 1 and not more_calls
    assert llm.calls[0]["system"] == ans.SYSTEM_V1
    assert a.verify["sufficiency"] == "full" and not a.verify["retrieval_retry"] and a.verify["issues_left"] == []


def test_partial_keeps_cited_and_retries_with_missing_queries(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = seq_llm({"sufficiency": "partial", "missing": ["能不能退"], "missing_queries": ["CVEC remboursement"],
                   "found": True, "answer": "105 欧元 [1]；能不能退资料里没写。"},
                  {"sufficiency": "full", "missing": [], "missing_queries": [], "found": True,
                   "answer": "105 欧元 [1]；中途离校可以退 [2]。"})
    monkeypatch.setattr(ans, "chat_json", llm)
    new = [Hit("n1", 0.1, "remboursement possible", "fr", "cl-099", "Doc 99", ["root", "R"], 9, None, None,
               "unknown", "public", "u")]
    seen = []
    a = ans.answer_verified("CVEC？", verified_hits(), lambda qs, n: seen.append((qs, n)) or new)
    assert seen == [(["CVEC remboursement"], ans.MAX_RETRY_CONTEXT - 1)]       # 留了第一轮引用的 1 条
    assert "[2] 出处：[cl-099" in llm.calls[1]["prompt"] and "texte sans rapport" not in llm.calls[1]["prompt"]
    assert a.verify["used_retry"] and a.verify["sufficiency_after"] == "full"
    assert [s["doc_id"] for s in a.sources] == ["cl-001", "cl-099"]


def test_none_drops_first_round_and_falls_back_to_missing(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = seq_llm({"sufficiency": "none", "missing": ["宿舍网速"], "missing_queries": [], "found": False, "answer": "没找到。"})
    monkeypatch.setattr(ans, "chat_json", llm)
    seen = []
    a = ans.answer_verified("网速？", verified_hits(), lambda qs, n: seen.append((qs, n)) or [])
    assert seen == [(["宿舍网速"], ans.MAX_RETRY_CONTEXT)]    # 没写检索词时用 missing；none 时第一轮一条不留
    assert not a.found and len(llm.calls) == 1                 # 补检索没拿到新结果，不再生成


def test_retry_refusal_does_not_replace_partial_answer(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = seq_llm({"sufficiency": "partial", "missing": ["x"], "missing_queries": ["x"], "found": True,
                   "answer": "105 欧元 [1]。"},
                  {"sufficiency": "none", "missing": [], "missing_queries": [], "found": False, "answer": "没找到。"})
    monkeypatch.setattr(ans, "chat_json", llm)
    new = [verified_hits()[2]]
    a = ans.answer_verified("q", verified_hits(), lambda qs, n: new)
    assert a.found and "105" in a.text and not a.verify.get("used_retry")


def test_exact_value_problem_triggers_one_rewrite(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = seq_llm({"sufficiency": "full", "missing": [], "missing_queries": [], "found": True, "answer": "CVEC 是 150 欧元 [1]。"},
                  {"sufficiency": "full", "missing": [], "missing_queries": [], "found": True, "answer": "CVEC 是 105 欧元 [1]。"})
    monkeypatch.setattr(ans, "chat_json", llm)
    a = ans.answer_verified("q", verified_hits(), None)
    assert len(llm.calls) == 2 and "【需要修改的地方】" in llm.calls[1]["prompt"] and "150" in llm.calls[1]["prompt"]
    assert a.verify["rewritten"] and a.verify["issues_left"] == [] and "105" in a.text


def test_problem_left_after_rewrite_becomes_warning(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    bad = {"sufficiency": "full", "missing": [], "missing_queries": [], "found": True, "answer": "CVEC 是 150 欧元 [1]。"}
    llm = seq_llm(bad, bad)
    monkeypatch.setattr(ans, "chat_json", llm)
    a = ans.answer_verified("q", verified_hits(), None)
    assert len(llm.calls) == 2 and "150" in a.text                       # 不删句子
    assert any("150" in w for w in a.warnings) and a.verify["issues_left"]


def test_verifier_switches_off(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = seq_llm({"found": True, "answer": "CVEC 是 150 欧元 [1]。"})
    monkeypatch.setattr(ans, "chat_json", llm)
    a = ans.answer_verified("q", verified_hits(), lambda qs, n: [], v1=False, v23=False)
    assert len(llm.calls) == 1 and llm.calls[0]["system"] == ans.SYSTEM and a.sufficiency is None
    assert a.warnings == []


def _partial(core):
    return {"sufficiency": "partial", "missing": ["能不能退"], "missing_core": core, "missing_queries": ["remboursement"],
            "found": True, "answer": "105 欧元 [1]。"}


def test_retry_policy_none_skips_partial(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = seq_llm(_partial(True))
    monkeypatch.setattr(ans, "chat_json", llm)
    seen = []
    a = ans.answer_verified("q", verified_hits(), lambda qs, n: seen.append(qs) or [], retry="none")
    assert not seen and len(llm.calls) == 1 and a.found and a.verify["retry_policy"] == "none"


def test_retry_policy_key_depends_on_missing_core(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    for core, expect in ((True, True), (False, False)):
        monkeypatch.setattr(ans, "chat_json", seq_llm(_partial(core)))
        seen = []
        a = ans.answer_verified("q", verified_hits(), lambda qs, n: seen.append(qs) or [], retry="key")
        assert bool(seen) is expect and a.verify["missing_core"] is core


def test_none_retries_under_every_policy(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    for policy in ans.RETRY_POLICIES:
        monkeypatch.setattr(ans, "chat_json", seq_llm({"sufficiency": "none", "missing": ["x"], "missing_core": True,
                                                        "missing_queries": ["x"], "found": False, "answer": "没有依据。"}))
        seen = []
        ans.answer_verified("q", verified_hits(), lambda qs, n: seen.append(qs) or [], retry=policy)
        assert seen, policy


def test_answer_keeps_full_context_for_eval(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    monkeypatch.setattr(ans, "chat_json", seq_llm({"sufficiency": "full", "missing": [], "missing_core": False,
                                                   "missing_queries": [], "found": True, "answer": "105 欧元 [1]。"}))
    a = ans.answer_verified("q", verified_hits(), None)
    assert [c["n"] for c in a.context] == [1, 2, 3] and a.cited == [1]


def test_short_retry_prompt_and_stage_timing(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    llm = seq_llm(_partial(True), {"sufficiency": "full", "found": True, "answer": "105 欧元 [1]，可以退 [2]。"})
    monkeypatch.setattr(ans, "chat_json", llm)
    new = [verified_hits()[2]]
    a = ans.answer_verified("q", verified_hits(), lambda qs, n: new, short_retry=True)
    assert llm.calls[0]["system"] == ans.SYSTEM_V1 and llm.calls[1]["system"] == ans.SYSTEM_V1_SHORT
    assert "missing_queries" not in ans.SYSTEM_V1_SHORT and "sufficiency" in ans.SYSTEM_V1_SHORT
    assert {"generate_1", "retrieve_more", "generate_2", "check", "check_final"} <= set(a.verify["timing"])
    assert a.verify["used_retry"] and a.verify["short_retry"]


# ---------- P0-2：空正文与纯引用标记拦截 ----------

def test_empty_or_citation_only_answers_are_format_errors(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    one_hit = [HITS[0]]

    # 清理引用后按通用字符类别没有字母或数字：绝不能判 found=True，且必须明确走格式错误（error 非空）
    for hits_in, raw_text in [
        (one_hit, "[99]"),
        (one_hit, "[1]"),
        (one_hit, "[1]。"),
        (one_hit, "（[1]）"),
        (one_hit, "**[1]**"),
        (one_hit, "…"),
        (one_hit, "[1]\u3000"),
        (HITS, "[1][2] [1, 3]【2】；。"),
    ]:
        monkeypatch.setattr(ans, "chat_json", fake_llm({"found": True, "answer": raw_text}))
        a = ans.generate("缺勤怎么办？", hits_in)
        assert a.found is False and a.text == "" and a.error is not None
        assert "输出缺必要字段" in a.error

    # 保留正常短回答（数字、金额、日期、中英法短词、前置引用）
    for short_text in ("105 € [1]", "2026-10-15 [1]", "0 [1]", "是 [1]", "Yes [1]", "Été [1]"):
        monkeypatch.setattr(ans, "chat_json", fake_llm({"found": True, "answer": short_text}))
        ok_short = ans.generate("费用或日期？", one_hit)
        assert ok_short.found is True and ok_short.error is None and ok_short.text == short_text

    # 正常前置引用 + 有效正文：正常保留并重排引用
    monkeypatch.setattr(ans, "chat_json", fake_llm({"found": True, "answer": "[1] 需要提交证明。"}))
    ok_front = ans.generate("缺勤怎么办？", one_hit)
    assert ok_front.found is True and ok_front.error is None
    assert ok_front.text == "[1] 需要提交证明。" and [s["doc_id"] for s in ok_front.sources] == ["cl-001"]

    # 正常拒答：found=False 且 error=None，不误判格式错误
    for refuse_text in ("", "资料中没有提到相关规定。"):
        monkeypatch.setattr(ans, "chat_json", fake_llm({"found": False, "answer": refuse_text}))
        ref = ans.generate("食堂几点开门？", one_hit)
        assert ref.found is False and ref.error is None and ref.text

    # 无引用但有实质正文：仍判定有效回答并保留无出处警告
    monkeypatch.setattr(ans, "chat_json", fake_llm({"found": True, "answer": "需要在 48 小时内提交证明。"}))
    uncited = ans.generate("缺勤怎么办？", one_hit)
    assert uncited.found is True and uncited.error is None
    assert "回答没有标出处，可能不可靠" in uncited.warnings


def test_citation_only_triggers_format_retry_and_is_not_cached(monkeypatch, tmp_path):
    """走真实 chat_json + answer_checker：纯引用输出触发 V0 格式重试且不进缓存。"""
    import httpx
    from app import llm

    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    replies = [
        '{"found": true, "answer": "[99]"}',
        '{"found": true, "answer": "[1]。"}',
    ]
    calls = []

    def fake_post(url, **kw):
        calls.append(kw["json"])
        content = replies[len(calls) - 1]
        return httpx.Response(
            200,
            json={"model": "deepseek-flash", "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                  "choices": [{"finish_reason": "stop", "message": {"content": content}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    for bad_a, bad_b in [
        ("[99]", "[1]。"),
        ("（[1]）", "**[1]**"),
        ("…", "[1]\u3000"),
    ]:
        replies[:] = [
            f'{{"found": true, "answer": "{bad_a}"}}',
            f'{{"found": true, "answer": "{bad_b}"}}',
        ]
        calls.clear()
        with llm.use_cache(tmp_path, {"answer"}):
            a = ans.generate("缺勤怎么办？", [HITS[0]])
        assert len(calls) == 2
        assert a.found is False and a.error is not None and "输出缺必要字段" in a.error
        assert not (tmp_path / "answer.jsonl").exists()

    # 第二次重试返回有效回答时恢复成功
    replies[:] = ['{"found": true, "answer": "[1]"}', '{"found": true, "answer": "[1] 需提交证明。"}']
    calls.clear()
    a2 = ans.generate("缺勤怎么办？", [HITS[0]])
    assert len(calls) == 2
    assert a2.found is True and a2.error is None and a2.text == "[1] 需提交证明。"
    assert any("重试" in w for w in a2.warnings)


def test_empty_citation_only_consistent_across_legacy_graph_and_non_fc_agent(monkeypatch):
    """兼容 legacy、graph 与非 FC agent 三条路径，均将纯引用空正文判为格式错误。"""
    from app.agent.graph import answer_agent, answer_graph
    from app.agent.tools import ToolCtx

    monkeypatch.setattr(settings, "deepseek_api_key", "x")
    payload = {"sufficiency": "full", "missing": [], "missing_queries": [], "need": [],
               "found": True, "answer": "[99]"}
    hits = [verified_hits()[0]]

    monkeypatch.setattr(ans, "chat_json", seq_llm(payload))
    a_legacy = ans.answer_verified("CVEC？", hits, None)
    assert a_legacy.found is False and a_legacy.error is not None

    monkeypatch.setattr(ans, "chat_json", seq_llm(payload))
    a_graph = answer_graph("CVEC？", hits, None)
    assert a_graph.found is False and a_graph.error is not None

    monkeypatch.setattr(ans, "chat_json", seq_llm(payload))
    ctx = ToolCtx(conn=None, index=None, get_embedder=lambda: None, model="m",  # type: ignore[arg-type]
                  question="CVEC？", rewrite=Rewrite("CVEC？"), context=hits, include_private=False)
    a_agent = answer_agent("CVEC？", hits, ctx, None, function_calling=False)
    assert a_agent.found is False and a_agent.error is not None
    assert a_agent.verify["stop_reason"] == "error"
