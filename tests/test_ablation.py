"""消融脚本的配置和表格：不连数据库。"""
from evals.ablation import CONFIGS, by_type_table, markdown_table


def test_each_step_adds_exactly_one_module():
    # 递进链上相邻两行只能差一个开关，否则 Δ 说不清是哪个模块带来的
    chain = [c for c in CONFIGS if c.kind == "chain"]
    for a, b in zip(chain, chain[1:]):
        diff = (a.mode != b.mode) + (a.rewrite != b.rewrite) + (a.dedupe != b.dedupe)
        assert diff == 1, (a.key, b.key)
    assert chain[0].mode == "vector" and not chain[0].rewrite and not chain[0].dedupe   # 起点是基础向量 RAG


def _res(label, hit6, kind="chain", answer=None):
    m = {"hit@1": 0.5, "hit@3": 0.6, "hit@6": hit6, "recall@6": hit6, "rr": 0.55, "n": 10}
    return {"label": label, "kind": kind, "reference": kind == "ref", "answer": answer,
            "retrieval": {"fact": m, "全部": m}}


def test_delta_compares_with_previous_chain_row_and_skips_reference():
    rows = [_res("A", 0.60), _res("参考", 0.90, kind="ref"), _res("B", 0.70)]
    lines = markdown_table(rows, with_answer=False).splitlines()
    assert lines[2].endswith("|  |")            # 第一行没有 Δ
    assert lines[3].endswith("|  |")            # 参考行不算 Δ
    assert "+0.10" in lines[4]                  # B 和 A 比，不和参考行比


def test_answer_columns_show_dash_when_missing():
    rows = [_res("A", 0.6, answer={"false_refusal_rate": 0.04, "refusal_rate": 1.0, "citation_precision": None,
                                   "point_coverage": 0.87, "latency_p95": 7.2})]
    table = markdown_table(rows, with_answer=True)
    assert "误拒率" in table and "| — |" in table and "7.2" in table


def test_by_type_table_lists_counts():
    assert "fact（10）" in by_type_table([_res("A", 0.6)])


def test_minus_rows_compare_with_current_system():
    # 「当前系统 − X」和递进链最后一行（当前系统）比，不和上一行比
    rows = [_res("A", 0.60), _res("全", 0.90), _res("全−X", 0.80, kind="minus"), _res("全−Y", 0.92, kind="minus")]
    lines = markdown_table(rows, with_answer=False).splitlines()
    assert "-0.10" in lines[4] and "+0.02" in lines[5]


def test_minus_rows_differ_from_full_system_by_one_switch():
    full = [c for c in CONFIGS if c.kind == "chain"][-1]
    for c in (c for c in CONFIGS if c.kind == "minus"):
        diff = (c.mode != full.mode) + (c.rewrite != full.rewrite) + (c.dedupe != full.dedupe)
        assert diff == 1, c.key


def test_ablation_main_with_engine_and_answer_writes_results(monkeypatch, tmp_path):
    """完整入口验证：--engine 与 --answer 能跑完检索、回答、评判并写入 .md / .json。"""
    import json
    import sys
    from contextlib import nullcontext

    from app.agent.run import AskResult
    from app.answer import Answer
    from app.config import settings
    from app.retrieval.hits import Hit
    from app.retrieval.rewrite import Rewrite
    from evals import ablation, run_answer, run_retrieval, runopts

    item = {
        "id": "dev-s1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True, "private": False,
        "evidence": [[{"doc_id": "cl-071", "quote": "€105"}]],
        "answer_points": ["105 euros"], "author": "test", "reviewed": True, "tags": ["exact"],
    }
    hit = Hit("cl-071#a:0", 0.9, "The CVEC fee is €105.", "en", "cl-071", "Tuition", ["Tuition", "CVEC"],
              1, None, None, "active", "public", "https://example.org/cvec", section_id="cl-071#a",
              chunk_ids=["cl-071#a:0"])

    class FakeEmb:
        def encode(self, texts):
            return [[0.0] * 4 for _ in texts]

    seen_engines = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, private, has_vec, **kw):
        from app.retrieval.pipeline import Result
        return Result([hit], mode, kw.get("rw") or Rewrite(q))

    def fake_answer_question(conn, idx, emb, model, q, opts, rw=None, **kw):
        seen_engines.append(opts.engine)
        src = {"n": 1, "doc_id": "cl-071", "citation": hit.citation, "text": hit.text,
               "validity": "active", "access": "public", "section_id": hit.section_id,
               "chunk_ids": list(hit.chunk_ids), "version": "", "version_note": ""}
        ans = Answer(text="The CVEC fee is €105 [1].", found=True, sources=[src], cited=[1],
                     context=[src], verify={"v1": opts.v1, "v23": opts.v23, "timing": {"generate_1": 0.05}, "usage": {}})
        return AskResult(ans, rw or Rewrite(q), [hit], opts.mode, {"retrieve": 0.01, "generate": 0.05})

    def fake_judge(question, answer, sources, points, **kw):
        return {
            "claims": [{"text": "The CVEC fee is €105.", "citations": [1], "supported": True, "grounded": True}],
            "points": [{"point": p, "covered": True} for p in points],
        }

    monkeypatch.setattr(settings, "agent_engine", "legacy")
    monkeypatch.setattr(ablation, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(run_answer, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(ablation, "build_index", lambda conn, private: object())
    monkeypatch.setattr(run_answer, "build_index", lambda conn, private: object())
    monkeypatch.setattr(run_answer, "get_embedder", lambda model: FakeEmb())
    monkeypatch.setattr(run_retrieval, "get_embedder", lambda model: FakeEmb())
    monkeypatch.setattr(run_retrieval, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_answer, "answer_question", fake_answer_question)
    monkeypatch.setattr(run_answer, "judge", fake_judge)
    monkeypatch.setattr(ablation, "load", lambda split, private=False: [dict(item)])
    monkeypatch.setattr(ablation, "load_cache", lambda private: {item["question"]: {"variants": ["CVEC"], "source": "llm"}})
    monkeypatch.setattr(run_answer, "load_cache", lambda private: {item["question"]: {"variants": ["CVEC"], "source": "llm"}})
    monkeypatch.setattr(ablation, "save_cache", lambda cache, private: None)
    monkeypatch.setattr(run_answer, "save_cache", lambda cache, private: None)
    out_dir = tmp_path / "evals" / "results"
    monkeypatch.setattr(ablation, "EVALS_DIR", tmp_path / "evals")
    monkeypatch.setattr(ablation, "results_dir", lambda private: out_dir)
    monkeypatch.setattr(runopts, "LLM_CACHE_DIR", tmp_path / "llm_cache")

    # 1) --answer + 显式 --engine graph：完成检索、回答、评判与结果落盘
    monkeypatch.setattr(sys, "argv", ["evals.ablation", "dev", "--only", "vector,rewrite",
                                      "--engine", "graph", "--answer", "--no-cache", "--yes"])
    ablation.main()
    assert settings.agent_engine == "graph"
    assert seen_engines == ["graph", "graph"]
    md_path = out_dir / "ablation-dev-answer.md"
    json_path = out_dir / "ablation-dev-answer.json"
    group_path = out_dir / "answer-dev-rewrite.json"
    assert md_path.exists() and json_path.exists() and group_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert [r["key"] for r in data] == ["vector", "rewrite"]
    assert all(r["answer"]["engine"] == "graph" and r["answer"]["point_coverage"] == 1.0 for r in data)
    assert "要点覆盖" in md_path.read_text(encoding="utf-8")

    # 2) 仅检索 + 显式 --engine legacy：参数行为保持正常
    monkeypatch.setattr(sys, "argv", ["evals.ablation", "dev", "--only", "vector", "--engine", "legacy"])
    ablation.main()
    assert settings.agent_engine == "legacy"
    assert (out_dir / "ablation-dev.json").exists()


def test_ablation_protects_partial_existing_outputs_and_records_group_overrides(monkeypatch, tmp_path):
    """T16 二轮第二步：
    1) 当消融部分输出文件（例如逐组 answer-dev-rewrite.json）已存在时，整组自动另存为 -run2，原文件逐字节不变；
    2) 各组刻意设置的覆盖配置（如 rewrite 组 versions=False/v23=False 与 verify-short-v 组 versions=True/v23=True）
       均真实生效并如实记录，不受全局 settings 误导；
    3) 未知 --only 配置名在调用前明确报错。"""
    import json
    import sys
    from contextlib import nullcontext
    import pytest

    from app.agent.run import AskResult
    from app.answer import Answer
    from app.config import settings
    from app.retrieval.hits import Hit
    from app.retrieval.rewrite import Rewrite
    from evals import ablation, run_answer, run_retrieval, runopts

    item = {
        "id": "dev-s1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True, "private": False,
        "evidence": [[{"doc_id": "cl-071", "quote": "€105"}]],
        "answer_points": ["105 euros"], "author": "test", "reviewed": True, "tags": ["exact"],
    }
    hit = Hit("cl-071#a:0", 0.9, "The CVEC fee is €105.", "en", "cl-071", "Tuition", ["Tuition", "CVEC"],
              1, None, None, "active", "public", "https://example.org/cvec", section_id="cl-071#a",
              chunk_ids=["cl-071#a:0"])

    class FakeEmb:
        def encode(self, texts):
            return [[0.0] * 4 for _ in texts]

    seen_opts = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, private, has_vec, **kw):
        from app.retrieval.pipeline import Result
        return Result([hit], mode, kw.get("rw") or Rewrite(q))

    def fake_answer_question(conn, idx, emb, model, q, opts, rw=None, **kw):
        seen_opts.append((opts.versions, opts.v1, opts.v23, opts.short_retry, opts.condition_align))
        src = {"n": 1, "doc_id": "cl-071", "citation": hit.citation, "text": hit.text,
               "validity": "active", "access": "public", "section_id": hit.section_id,
               "chunk_ids": list(hit.chunk_ids), "version": "", "version_note": ""}
        ans = Answer(text="The CVEC fee is €105 [1].", found=True, sources=[src], cited=[1],
                     context=[src], verify={"v1": opts.v1, "v23": opts.v23, "timing": {"generate_1": 0.05}, "usage": {}})
        return AskResult(ans, rw or Rewrite(q), [hit], opts.mode, {"retrieve": 0.01, "generate": 0.05})

    monkeypatch.setattr(ablation, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(run_answer, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(ablation, "build_index", lambda conn, private: object())
    monkeypatch.setattr(run_answer, "build_index", lambda conn, private: object())
    monkeypatch.setattr(run_answer, "get_embedder", lambda model: FakeEmb())
    monkeypatch.setattr(run_retrieval, "get_embedder", lambda model: FakeEmb())
    monkeypatch.setattr(run_retrieval, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_answer, "answer_question", fake_answer_question)
    monkeypatch.setattr(run_answer, "judge", lambda q, a, s, pts, **kw: {
        "claims": [{"text": a, "citations": [1], "supported": True, "grounded": True}],
        "points": [{"point": p, "covered": True} for p in pts],
    })
    monkeypatch.setattr(ablation, "load", lambda split, private=False: [dict(item)])
    monkeypatch.setattr(ablation, "load_cache", lambda private: {item["question"]: {"variants": ["CVEC"], "source": "llm"}})
    monkeypatch.setattr(run_answer, "load_cache", lambda private: {item["question"]: {"variants": ["CVEC"], "source": "llm"}})
    monkeypatch.setattr(ablation, "save_cache", lambda cache, private: None)
    monkeypatch.setattr(run_answer, "save_cache", lambda cache, private: None)

    out_dir = tmp_path / "evals" / "results"
    out_dir.mkdir(parents=True)
    monkeypatch.setattr(ablation, "EVALS_DIR", tmp_path / "evals")
    monkeypatch.setattr(ablation, "results_dir", lambda private: out_dir)
    monkeypatch.setattr(runopts, "LLM_CACHE_DIR", tmp_path / "llm_cache")

    # 未知配置名在调用前明确终止
    monkeypatch.setattr(sys, "argv", ["evals.ablation", "dev", "--only", "nonexistent_cfg"])
    with pytest.raises(SystemExit, match="未知的消融配置名"):
        ablation.main()
    assert seen_opts == []

    # 预先写入部分已存在输出文件 answer-dev-rewrite.json（主文件 ablation-dev-answer.* 尚不存在）
    existing_partial = out_dir / "answer-dev-rewrite.json"
    partial_bytes = b'{"legacy_partial": true}\n'
    existing_partial.write_bytes(partial_bytes)

    # 打开全局 version_rules 与 verify_condition_align，验证消融各组仍按自身刻意覆盖的配置执行与记录
    monkeypatch.setattr(settings, "version_rules", True)
    monkeypatch.setattr(settings, "verify_condition_align", True)
    monkeypatch.setattr(settings, "agent_engine", "graph")

    monkeypatch.setattr(sys, "argv", ["evals.ablation", "dev", "--only", "rewrite,verify-short-v",
                                      "--answer", "--no-cache", "--yes"])
    ablation.main()

    # 原已存在的部分文件逐字节不变，本次整组输出统一另存为 -run2
    assert existing_partial.read_bytes() == partial_bytes
    assert not (out_dir / "ablation-dev-answer.json").exists()
    md_run2 = out_dir / "ablation-dev-answer-run2.md"
    json_run2 = out_dir / "ablation-dev-answer-run2.json"
    rw_run2 = out_dir / "answer-dev-rewrite-run2.json"
    vsv_run2 = out_dir / "answer-dev-verify-short-v-run2.json"
    assert md_run2.exists() and json_run2.exists() and rw_run2.exists() and vsv_run2.exists()

    # 核对两组实际传入 AskOptions 的差异及报告记录一致性
    assert seen_opts == [
        (False, False, False, False, True),   # rewrite 组：versions=False, v1=False, v23=False
        (True, True, True, True, True),       # verify-short-v 组：versions=True, v1=True, v23=True, short=True
    ]
    by_key = {r["key"]: r for r in json.loads(json_run2.read_text(encoding="utf-8"))}
    rw_ans = by_key["rewrite"]["answer"]
    vsv_ans = by_key["verify-short-v"]["answer"]
    assert rw_ans["version_rules"] is False
    assert rw_ans["condition_align"] is False   # v23=False 时不进入核验节点，实际生效为 False
    assert rw_ans["generation_config"]["verifier"] == {"v1": False, "v23": False, "retry": None, "short_retry": False}
    assert vsv_ans["version_rules"] is True
    assert vsv_ans["condition_align"] is True   # v23=True 且开启 verify_condition_align，实际生效为 True
    assert vsv_ans["generation_config"]["verifier"] == {"v1": True, "v23": True, "retry": "all", "short_retry": True}


def test_ablation_concurrent_interleaved_runs_keep_consistent_group_numbers(monkeypatch, tmp_path):
    """两个消融实验交错运行时，原子预占整组路径，保证两套结果完整保留且各自的 .md/.json/逐组文件编号一致。"""
    import json
    import sys
    from contextlib import nullcontext

    from app.agent.run import AskResult
    from app.answer import Answer
    from app.retrieval.hits import Hit
    from app.retrieval.rewrite import Rewrite
    from evals import ablation, run_answer, run_retrieval, runopts

    item = {
        "id": "dev-s1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True, "private": False,
        "evidence": [[{"doc_id": "cl-071", "quote": "€105"}]],
        "answer_points": ["105 euros"], "author": "test", "reviewed": True, "tags": ["exact"],
    }
    hit = Hit("cl-071#a:0", 0.9, "The CVEC fee is €105.", "en", "cl-071", "Tuition", ["Tuition", "CVEC"],
              1, None, None, "active", "public", "https://example.org/cvec", section_id="cl-071#a",
              chunk_ids=["cl-071#a:0"])

    class FakeEmb:
        def encode(self, texts):
            return [[0.0] * 4 for _ in texts]

    out_dir = tmp_path / "evals" / "results"
    reentered = []
    call_seq = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, private, has_vec, **kw):
        from app.retrieval.pipeline import Result
        return Result([hit], mode, kw.get("rw") or Rewrite(q))

    def fake_answer_question(conn, idx, emb, model, q, opts, rw=None, **kw):
        if not reentered:
            reentered.append(True)
            monkeypatch.setattr(sys, "argv", ["evals.ablation", "dev", "--only", "rewrite",
                                              "--answer", "--no-cache", "--yes"])
            ablation.main()
        tag = f"run-seq-{len(call_seq) + 1}"
        call_seq.append(tag)
        src = {"n": 1, "doc_id": "cl-071", "citation": hit.citation, "text": hit.text,
               "validity": "active", "access": "public", "section_id": hit.section_id,
               "chunk_ids": list(hit.chunk_ids), "version": "", "version_note": ""}
        ans = Answer(text=f"CVEC €105 ({tag}) [1].", found=True, sources=[src], cited=[1],
                     context=[src], verify={"v1": opts.v1, "v23": opts.v23, "timing": {"generate_1": 0.05}, "usage": {}})
        return AskResult(ans, rw or Rewrite(q), [hit], opts.mode, {"retrieve": 0.01, "generate": 0.05})

    monkeypatch.setattr(ablation, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(run_answer, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(ablation, "build_index", lambda conn, private: object())
    monkeypatch.setattr(run_answer, "build_index", lambda conn, private: object())
    monkeypatch.setattr(run_answer, "get_embedder", lambda model: FakeEmb())
    monkeypatch.setattr(run_retrieval, "get_embedder", lambda model: FakeEmb())
    monkeypatch.setattr(run_retrieval, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_answer, "answer_question", fake_answer_question)
    monkeypatch.setattr(run_answer, "judge", lambda q, a, s, pts, **kw: {
        "claims": [{"text": a, "citations": [1], "supported": True, "grounded": True}],
        "points": [{"point": p, "covered": True} for p in pts],
    })
    monkeypatch.setattr(ablation, "load", lambda split, private=False: [dict(item)])
    monkeypatch.setattr(ablation, "load_cache", lambda private: {item["question"]: {"variants": ["CVEC"], "source": "llm"}})
    monkeypatch.setattr(run_answer, "load_cache", lambda private: {item["question"]: {"variants": ["CVEC"], "source": "llm"}})
    monkeypatch.setattr(ablation, "save_cache", lambda cache, private: None)
    monkeypatch.setattr(run_answer, "save_cache", lambda cache, private: None)
    monkeypatch.setattr(ablation, "EVALS_DIR", tmp_path / "evals")
    monkeypatch.setattr(ablation, "results_dir", lambda private: out_dir)
    monkeypatch.setattr(runopts, "LLM_CACHE_DIR", tmp_path / "llm_cache")

    monkeypatch.setattr(sys, "argv", ["evals.ablation", "dev", "--only", "rewrite",
                                      "--answer", "--no-cache", "--yes"])
    ablation.main()

    expected_files = {
        "ablation-dev-answer.md",
        "ablation-dev-answer.json",
        "answer-dev-rewrite.json",
        "ablation-dev-answer-run2.md",
        "ablation-dev-answer-run2.json",
        "answer-dev-rewrite-run2.json",
    }
    assert {p.name for p in out_dir.iterdir()} == expected_files
    a1 = json.loads((out_dir / "answer-dev-rewrite.json").read_text(encoding="utf-8"))["rows"]["dev-s1"]["answer"]
    a2 = json.loads((out_dir / "answer-dev-rewrite-run2.json").read_text(encoding="utf-8"))["rows"]["dev-s1"]["answer"]
    assert {a1, a2} == {"CVEC €105 (run-seq-1) [1].", "CVEC €105 (run-seq-2) [1]."}


def test_latency_modes_and_mixed_ablation_note_cover_all_five_cases(monkeypatch):
    """T16 二轮第三步：按组准确区分五种延迟口径，混合配置逐组说明，生成缓存与历史复用不报有效端到端延迟。"""
    from evals import ablation, run_answer as ra

    item = {
        "id": "q1", "question": "q", "answerable": True,
        "evidence": [[{"doc_id": "d", "quote": "x"}]], "answer_points": ["p"],
    }
    base_row = lambda lat, ans_usage: {
        "question": "q", "answer": "x [1]", "found": True,
        "sources": [{"n": 1, "doc_id": "d", "access": "public", "text": "x"}],
        "uncited_context": [], "llm_calls": 1, "latency": lat, "usage_answer": ans_usage,
    }
    monkeypatch.setattr(ra, "judge", lambda *a, **kw: {
        "claims": [{"text": "x", "citations": [1], "supported": True, "grounded": True}],
        "points": [{"point": "p", "covered": True}],
    })
    real_u = [{"role": "answer", "provider": "deepseek", "request_model": "deepseek-flash", "prompt": 100, "completion": 20}]
    cached_u = [real_u[0] | {"cached": True}]

    # 1) 现场查询改写 + 检索 + 生成
    _, s_live = ra.judge_and_score([item], {"q1": base_row({"rewrite": 0.5, "retrieve": 0.2, "generate": 1.0}, real_u)},
                                   use_rewrite=True)
    assert s_live["latency_mode"] == "live_rewrite_end_to_end" and s_live["latency_valid"] is True
    assert s_live["latency_with_rewrite"] is True and s_live["latency_p50"] == 1.7

    # 2) 使用存盘改写，仅统计检索 + 生成
    _, s_disk = ra.judge_and_score([item], {"q1": base_row({"retrieve": 0.2, "generate": 1.0}, real_u)},
                                   use_rewrite=True)
    assert s_disk["latency_mode"] == "disk_rewrite_retrieve_generate" and s_disk["latency_valid"] is True
    assert s_disk["latency_with_rewrite"] is False and s_disk["latency_p50"] == 1.2

    # 3) 实验主动关闭查询改写
    _, s_norw = ra.judge_and_score([item], {"q1": base_row({"retrieve": 0.2, "generate": 1.0}, real_u)},
                                   use_rewrite=False)
    assert s_norw["latency_mode"] == "no_rewrite_retrieve_generate" and s_norw["latency_valid"] is True
    assert s_norw["latency_with_rewrite"] is False and s_norw["latency_p50"] == 1.2

    # 4) 生成缓存命中：不得报有效端到端延迟
    _, s_cache = ra.judge_and_score([item], {"q1": base_row({"retrieve": 0.2, "generate": 0.01}, cached_u)},
                                    use_rewrite=True)
    assert s_cache["latency_mode"] == "gen_cache_hit" and s_cache["latency_valid"] is False
    assert s_cache["latency_p50"] is None and s_cache["latency_p95"] is None

    # 5) 复用历史回答：不得报有效端到端延迟
    _, s_hist = ra.judge_and_score([item], {"q1": base_row({"retrieve": 0.2, "generate": 1.0}, real_u)},
                                   judge_only=True)
    assert s_hist["latency_mode"] == "reused_history" and s_hist["latency_valid"] is False
    assert s_hist["latency_p50"] is None and s_hist["latency_p95"] is None

    # 混合配置消融报告：含关闭改写组与现场改写组混跑时，按组准确说明，不得笼统说没加 --timing
    mixed_rows = [
        _res("基础 RAG：纯向量", 0.6, answer=s_norw) | {"rewrite": False},
        _res("+ 查询改写", 0.8, answer=s_live) | {"rewrite": True},
        _res("缓存命中组", 0.8, answer=s_cache) | {"rewrite": True},
        _res("历史复用组", 0.8, answer=s_hist) | {"rewrite": True},
    ]
    note = ablation.latency_note(mixed_rows)
    assert "混合配置，按组区分" in note
    assert "基础 RAG：纯向量：实验主动关闭查询改写" in note
    assert "+ 查询改写：现场查询改写 + 检索 + 生成" in note
    assert "缓存命中组：命中生成/改写本地缓存" in note
    assert "历史复用组：复用历史回答" in note
    assert "没加 --timing" not in note
    table = markdown_table(mixed_rows, with_answer=True)
    assert "1.2" in table and "1.7" in table and table.count("| — |") >= 2
