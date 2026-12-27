"""T16 单轮接入离线验收测试：共用执行函数、三入口请求体一致性、反例回归与前端真实脚本执行。

全部离线运行，零真实密钥、零外部网络请求、仅使用合成数据与一次性临时数据库。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

import app.agent.graph as graph_mod
import app.agent.run as run
import app.agent.single_turn as st
import app.answer as ans
import app.llm as llm
import app.main as main
import app.retrieval.bm25 as bm25_mod
import app.retrieval.diversify as div_mod
import app.retrieval.hybrid as hybrid_mod
import app.retrieval.pipeline as pipeline_mod
import app.retrieval.rewrite as rw_mod
import app.retrieval.vector as vec_mod
import app.verify as verify_mod
from app.config import settings
from app.ingest.chunker import Chunk
from app.ingest.manifest import DocRecord
from app.ingest.models import Section
from app.ingest.store import write_document
from app.retrieval.embed import to_pgvector
from app.retrieval.hits import Hit
from app.versions import VersionRow, desired_state, current_state, diff, write as write_versions
from evals import common, cost, run_answer as ra, run_retrieval as rr, runopts
from tests.test_agent_stream import _parse_sse, _strip_volatile
from tests.test_versions import test_db  # noqa: F401


# ---------- 合成向量与临时公开库辅助 ----------

def _vec(dim_weights: dict[int, float]) -> list[float]:
    v = [0.0] * 1024
    for idx, val in dim_weights.items():
        v[idx] = float(val)
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v] if norm > 0 else v


class _FakeEmbedder:
    """可记录调用次数的确定性合成向量模型（离线替身）。"""

    def __init__(self, name: str = "BAAI/bge-m3", mapping: dict[str, list[float]] | None = None):
        self.name = name
        self.mapping = mapping or {}
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out = []
        for t in texts:
            if t in self.mapping:
                out.append(self.mapping[t])
            elif "lens" in t.lower():
                out.append(_vec({0: 0.7, 1: 0.7}))
            elif "lab" in t.lower() or "实验室" in t:
                out.append(_vec({2: 1.0}))
            elif "empty_nomatch" in t.lower():
                out.append(_vec({50: 1.0}))
            else:
                out.append(_vec({0: 1.0}))
        return out


def _canonical_req_sha(url: str, body: dict) -> str:
    raw = json.dumps({"url": url, "body": body}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _seed_synthetic_public_db(conn) -> dict:
    """向一次性临时 PostgreSQL 写入公开文档（含校区、表格、两版同族）与非公开陷阱文档。"""
    docs_spec = [
        # 公开主文档（CVEC + 常规）
        ("pub-01", "Public Guide CVEC", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-01#h1", "heading", "[Public Guide CVEC › Fee] CVEC fee is 105 euros per year.", {}, _vec({0: 0.99, 3: 0.1})),
        ("pub-02", "Public Guide Registration", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-02#h1", "heading", "[Public Guide Registration › Portal] Register online on the CVEC portal.", {}, _vec({0: 0.95, 3: 0.3})),
        # 表格块（用于验证 pipeline vector 会走表格分支，而 direct 不走）
        ("pub-03", "Calendar Table", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-03#t1", "table", "[Calendar Table › Dates] Autumn classes start on 1 September 2026.", {}, _vec({0: 0.985, 4: 0.15})),
        # 校区专属文档：Lens vs Lille
        ("pub-04", "Lens Campus Notice", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-04#h1", "heading", "[Lens Campus Notice › Address] Lens campus address is 13 rue Jean Souvraz, 62300 Lens.",
         {"campus": ["Lens"]}, _vec({0: 0.72, 1: 0.69})),
        ("pub-05", "Lille Campus Notice", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-05#h1", "heading", "[Lille Campus Notice › Address] Lille campus address is Cité Scientifique, Villeneuve d'Ascq.",
         {"campus": ["Lille"]}, _vec({0: 0.75, 1: 0.66})),
        # 两版同族文档（2025-26 旧版 vs 2026-27 新版，用于验证版本规则关/开与同问异日）
        ("pub-v25", "Fact Sheet 2025-26", "en", "public", "archived", "2025-26", "2025-02-01",
         "pub-v25#h1", "heading", "[Fact Sheet 2025-26 › Labs] Centrale Lille has 6 research laboratories in 2025-26.",
         {}, _vec({2: 0.99, 5: 0.1})),
        ("pub-v26", "Fact Sheet 2026-27", "en", "public", "active", "2026-27", "2026-06-01",
         "pub-v26#h1", "heading", "[Fact Sheet 2026-27 › Labs] Centrale Lille has 7 research laboratories in 2026-27.",
         {}, _vec({2: 0.94, 5: 0.34})),
        # 额外公开段落（填满 > 6 候选以测试前 6 截断、不拉取第 7 名）
        ("pub-06", "Extra Info A", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-06#h1", "heading", "[Extra Info A › Misc] Student card replacement is handled at Scolarité.", {}, _vec({0: 0.92, 6: 0.39})),
        ("pub-07", "Extra Info B", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-07#h1", "heading", "[Extra Info B › Misc] Library opens at 8:30 AM on weekdays.", {}, _vec({0: 0.89, 7: 0.45})),
        ("pub-08", "Extra Info C", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-08#h1", "heading", "[Extra Info C › Misc] Campus housing office answers by email.", {}, _vec({0: 0.85, 8: 0.52})),
        ("pub-09", "Extra Info D", "en", "public", "active", "2026-27", "2026-09-01",
         "pub-09#h1", "heading", "[Extra Info D › Misc] Rank 7 candidate should never be pulled after top-6 cut.", {}, _vec({0: 0.80, 9: 0.60})),
        # 非公开陷阱文档（相似度刻意设为 1.0，公开实例绝不能返回或发送给模型）
        ("priv-99", "Internal Confidential Memo", "en", "private", "active", "2026-27", "2026-09-01",
         "priv-99#h1", "heading", "[Internal Confidential Memo › Secret] PRIVATE_CANARY_T16_DO_NOT_LEAK CVEC internal waiver.",
         {}, _vec({0: 1.0})),
    ]

    for doc_id, title, lang, access, validity, ay, issued, sec_id, kind, text, scope, vec in docs_spec:
        rec = DocRecord(
            doc_id, title, "pdf", lang, access, Path("x"),
            f"https://centralelille.fr/{doc_id}" if access == "public" else "ENT",
            issued, validity, local_path=f"raw/{doc_id}.pdf",
            sha256=hashlib.sha256(doc_id.encode()).hexdigest(),
        )
        sec = Section(sec_id, doc_id, None, 1, kind, title, [title, "Section"])
        cid = f"{sec_id}:0"
        chk = Chunk(cid, sec_id, 0, text, lang, len(text))
        write_document(conn, rec, [sec], [chk])
        if scope:
            conn.execute(
                "UPDATE chunk SET scope = %s::jsonb WHERE chunk_id = %s",
                (json.dumps(scope), cid),
            )
        conn.execute(
            "INSERT INTO embedding (chunk_id, model, vector) VALUES (%s, %s, %s::vector)",
            (cid, "BAAI/bge-m3", to_pgvector(vec)),
        )

    # 写入两版同族元数据（pub-v26 取代 pub-v25，confirmed）
    vrows = [
        VersionRow("pub-v25", "fam-labs", "Fact Sheet", academic_year="2025-26", issued_on="2025-02-01",
                   validity="archived", status="confirmed", checked_at="2026-12-11"),
        VersionRow("pub-v26", "fam-labs", "Fact Sheet", academic_year="2026-27", issued_on="2026-06-01",
                   validity="active", status="confirmed", checked_at="2026-12-11",
                   supersedes=["pub-v25"]),
    ]
    cur = current_state(conn)
    want, _ = desired_state(vrows, {"pub-v25", "pub-v26"}, {
        "pub-v25": {"publisher": "Centrale Lille", "doc_kind": "guide"},
        "pub-v26": {"publisher": "Centrale Lille", "doc_kind": "guide"},
    })
    write_versions(conn, diff(cur, want), want)
    conn.commit()
    return {"digest": st.compute_index_digest(conn, "BAAI/bge-m3", False)}


def _install_http_capture(monkeypatch, responses: list[str | Exception]):
    """在 httpx.post 发送前截获真实构造的请求 URL、JSON 请求体与摘要。"""
    seq = list(responses)
    captured: list[dict] = []

    def fake_post(url, **kw):
        body = json.loads(json.dumps(kw["json"], ensure_ascii=False))
        captured.append({
            "url": url,
            "body": body,
            "sha256": _canonical_req_sha(url, body),
        })
        nxt = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(nxt, Exception):
            raise nxt
        if isinstance(nxt, dict):
            return httpx.Response(200, json=nxt, request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "prompt_cache_hit_tokens": 40},
                "choices": [{"finish_reason": "stop", "message": {"content": nxt}}],
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    return captured


# ---------- 1. 配置校验与正式配置核验（绝不硬编码通过） ----------

def test_direct_config_rejects_non_6_k_and_conflicting_flags():
    cfg = st.direct_single_turn_config()
    assert cfg.engine == "direct" and cfg.k == 6 and cfg.candidates == 36
    assert cfg.version_rules is False and cfg.as_of == date(2026, 12, 11) and cfg.as_of_explicit is False

    for bad_kw in (
        {"k": 4},
        {"k": 8},
        {"candidates": 20},
        {"mode": "hybrid"},
        {"mode": "bm25"},
        {"use_rewrite": True},
        {"dedupe": True},
        {"v1": True},
        {"v23": True},
        {"condition_align": True},
        {"function_calling": True},
        {"local_answer_cache": True},
        {"max_format_retries": 2},
        {"expected_index_digest": "not-hex!"},
    ):
        with pytest.raises(st.DirectConfigError):
            st.direct_single_turn_config(**bad_kw)

    # AskOptions.from_settings(engine="direct") 独立于全局开关，但显式冲突仍拒绝
    assert run.AskOptions.from_settings(engine="direct").engine == "direct"
    with pytest.raises(st.DirectConfigError):
        run.AskOptions.from_settings(engine="direct", k=5)
    with pytest.raises(st.DirectConfigError):
        run.AskOptions.from_settings(engine="direct", v1=True)

    # prepare_question / answer_prepared 禁止直接接收 direct
    with pytest.raises(st.DirectConfigError):
        run.prepare_question(None, None, lambda: None, "BAAI/bge-m3", "q",
                             run.AskOptions.from_settings(engine="direct"))


def test_formal_profile_validation_accepts_match_and_rejects_every_mismatch(monkeypatch):
    # 默认 conftest 对应 formal DeepSeek + deepseek-flash + default thinking + 3000 + BGE-M3 + public
    cfg_a = st.direct_single_turn_config(include_private=False)
    checked_a = st.validate_formal_profile(cfg_a)
    assert checked_a["prompts"]["system"] == st.SIGNED_DIRECT_SYSTEM_SHA256_PREFIX
    assert checked_a["llm"]["answer"]["provider"] == "deepseek"
    assert checked_a["llm"]["answer"]["model"] == "deepseek-flash"

    cfg_c = st.graph_single_turn_config(include_private=False, require_k6=True)
    checked_c = st.validate_formal_profile(cfg_c)
    assert checked_c["prompts"]["system_v1"] == st.SIGNED_GRAPH_SYSTEM_V1_SHA256_PREFIX

    # 逐项破坏并确认全部被拒绝
    with pytest.raises(st.DirectConfigError, match="公开范围"):
        st.validate_formal_profile(st.direct_single_turn_config(include_private=True))
    with pytest.raises(st.DirectConfigError, match="向量模型"):
        st.validate_formal_profile(st.direct_single_turn_config(embedding_model="other/embed"))
    with pytest.raises(st.DirectConfigError, match="版本规则"):
        st.validate_formal_profile(st.direct_single_turn_config(versions=True))

    with monkeypatch.context() as mp:
        mp.setattr(settings, "llm_preset", "dev")
        with pytest.raises(st.DirectConfigError, match="供应商"):
            st.validate_formal_profile(cfg_a)
    with monkeypatch.context() as mp:
        mp.setattr(settings, "answer_model", "deepseek-v4-flash")
        with pytest.raises(st.DirectConfigError, match="模型不符"):
            st.validate_formal_profile(cfg_a)
    with monkeypatch.context() as mp:
        mp.setattr(settings, "answer_thinking", "off")
        with pytest.raises(st.DirectConfigError, match="思考模式"):
            st.validate_formal_profile(cfg_a)
    with monkeypatch.context() as mp:
        mp.setattr(settings, "answer_max_tokens", 2048)
        with pytest.raises(st.DirectConfigError, match="answer_max_tokens"):
            st.validate_formal_profile(cfg_a)
    with monkeypatch.context() as mp:
        mp.setattr(st, "SYSTEM", st.SYSTEM + "\nmodified")
        with pytest.raises(st.DirectConfigError, match="SYSTEM 摘要不符"):
            st.validate_formal_profile(cfg_a)


# ---------- 2. 禁用分支零调用 & 区别于 pipeline vector 模式 ----------

def test_direct_bypasses_all_forbidden_branches_and_differs_from_pipeline_vector(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "version_rules", True)          # 全局开，但 direct 独立关闭
    monkeypatch.setattr(settings, "verify_condition_align", True)
    monkeypatch.setattr(settings, "agent_function_calling", True)

    def forbidden(name):
        def _boom(*a, **kw):
            raise AssertionError(f"单轮 direct 禁止调用 {name}")
        return _boom

    monkeypatch.setattr(main, "get_index", forbidden("main.get_index"))
    monkeypatch.setattr(bm25_mod, "build_index", forbidden("bm25.build_index"))
    monkeypatch.setattr(pipeline_mod, "retrieve", forbidden("pipeline.retrieve"))
    monkeypatch.setattr(pipeline_mod, "retrieve_more", forbidden("pipeline.retrieve_more"))
    monkeypatch.setattr(vec_mod, "vector_search_tables", forbidden("vector_search_tables"))
    monkeypatch.setattr(hybrid_mod, "weighted_rrf", forbidden("weighted_rrf"))
    monkeypatch.setattr(div_mod, "diversify", forbidden("diversify"))
    monkeypatch.setattr(rw_mod, "rewrite", forbidden("rewrite"))
    monkeypatch.setattr(rw_mod, "rewrite_uncached", forbidden("rewrite_uncached"))
    monkeypatch.setattr(rw_mod, "llm_variants", forbidden("llm_variants"))
    monkeypatch.setattr(graph_mod, "answer_graph", forbidden("answer_graph"))
    monkeypatch.setattr(graph_mod, "answer_agent", forbidden("answer_agent"))
    monkeypatch.setattr(ans, "answer_verified", forbidden("answer_verified"))
    monkeypatch.setattr(verify_mod, "check", forbidden("verify.check"))
    monkeypatch.setattr(verify_mod, "check_with_meta", forbidden("verify.check_with_meta"))
    monkeypatch.setattr(st, "apply_versions", forbidden("apply_versions"))

    fake_emb = _FakeEmbedder()
    vs_calls: list[tuple] = []
    fh_calls: list[tuple] = []

    def fake_vs(conn, qvec, model, k, include_private):
        vs_calls.append((model, k, include_private))
        return [(f"pub-0{i}#h1:0", 0.99 - i * 0.01) for i in range(1, 9)]

    def fake_fh(conn, ranked, include_private, campus=None):
        fh_calls.append((len(ranked), include_private, campus))
        return [
            Hit(cid, sc, f"text {cid}", "en", f"pub-0{i}", f"Doc {i}", ["Doc", "Sec"], 1, "2026-27",
                None, "active", "public", "https://centralelille.fr/doc", section_id=f"pub-0{i}#h1",
                chunk_ids=[cid])
            for i, (cid, sc) in enumerate(ranked, 1)
        ]

    monkeypatch.setattr(st, "vector_search", fake_vs)
    monkeypatch.setattr(st, "fetch_hits", fake_fh)
    captured = _install_http_capture(monkeypatch, ['{"found": true, "answer": "CVEC is 105 euros [1]."}'])

    cfg = st.direct_single_turn_config()
    res = st.answer_direct(None, lambda: fake_emb, "BAAI/bge-m3", "CVEC fee?", cfg, has_vectors=True)

    assert fake_emb.calls == [["CVEC fee?"]]                  # 原问只编码一次
    assert vs_calls == [("BAAI/bge-m3", 36, False)]           # 直接 vector_search 取 36
    assert fh_calls == [(8, False, None)]
    assert len(res.hits) == 6                                 # 原序取前 6
    assert [h.chunk_id for h in res.hits] == [f"pub-0{i}#h1:0" for i in range(1, 7)]
    assert res.mode == "vector" and res.rewrite.source == "none"
    assert res.as_of == date(2026, 12, 11)
    assert len(captured) == 1
    assert captured[0]["body"]["messages"][0]["content"] == ans.SYSTEM
    assert res.answer.found is True and res.answer.verify["engine"] == "direct"
    assert res.answer.verify["version_rules"] is False
    # 全局设置未被污染
    assert settings.version_rules is True
    assert settings.verify_condition_align is True
    assert settings.agent_function_calling is True


def test_pipeline_vector_mode_is_not_a_because_it_adds_table_branch(monkeypatch):
    """反例证明：现有 pipeline.retrieve(mode='vector') 仍会触发 vector_search_tables 和 weighted_rrf，不能当 A。"""
    tbl_called = []
    rrf_called = []
    monkeypatch.setattr(pipeline_mod, "vector_search", lambda *a, **kw: [("c1", 0.90)])
    monkeypatch.setattr(pipeline_mod, "vector_search_tables",
                        lambda *a, **kw: (tbl_called.append(1) or [("t1", 0.895)]))
    orig_rrf = pipeline_mod.weighted_rrf
    monkeypatch.setattr(pipeline_mod, "weighted_rrf", lambda lists: (rrf_called.append(len(lists)) or orig_rrf(lists)))
    monkeypatch.setattr(pipeline_mod, "fetch_hits", lambda conn, ranked, inc, campus=None: [
        Hit(cid, sc, f"t {cid}", "en", "d", "T", ["T"], None, None, None, "active", "public", "", chunk_ids=[cid])
        for cid, sc in ranked
    ])
    emb = _FakeEmbedder()
    pipeline_mod.retrieve(None, None, lambda: emb, "BAAI/bge-m3", "calendar?", 6, "vector", False, False, True, dedupe=False)
    assert len(tbl_called) == 1 and len(rrf_called) == 1


# ---------- 3. 临时公开库集成测试：A 与 C 三入口请求体一致性 + 反例 ----------

def test_three_way_consistency_for_A_and_C_on_temp_public_db(test_db, monkeypatch, tmp_path):  # noqa: F811
    """核心验收：在一次性临时公开库上，对 A 与 C 分别验证 /ask、/ask/stream 与正式评测三入口的
    权限、配置、生效日期、首轮有序块、最终来源与实际发送前构造的 HTTP 请求体 SHA256 完全一致。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "agent_engine", "graph")
    # 故意开启全局开关，证明正式单轮 A 与 C 均不受全局污染且不修改全局 settings
    monkeypatch.setattr(settings, "version_rules", True)
    monkeypatch.setattr(settings, "verify_condition_align", True)
    monkeypatch.setattr(settings, "agent_function_calling", True)
    monkeypatch.setattr(settings, "single_turn_index_digest", meta["digest"][:16])

    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "embedder", lambda: fake_emb)
    monkeypatch.setattr(main, "_index", None)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    monkeypatch.setattr(runopts, "LLM_CACHE_DIR", tmp_path / "llm_cache")
    rw_mod.llm_variants.cache_clear()

    # 构造含敏感测试元数据的合成题集（验证题号、参考答案、标签、预期版本绝不进入生成请求）
    synth_items = [
        {
            "id": "SYNTH_CANARY_ID_001",
            "split": "dev",
            "type": "fact",
            "lang": "en",
            "question": "What is the CVEC fee?",
            "answerable": True,
            "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
            "answer_points": ["CANARY_SECRET_ANSWER_POINT_105"],
            "missing_point": ["CANARY_MISSING_POINT"],
            "tags": ["CANARY_TAG_EXACT"],
            "expected_doc": "CANARY_EXPECTED_VERSION_DOC",
            "author": "test",
            "reviewed": True,
            "private": False,
        },
        {
            "id": "SYNTH_CANARY_ID_002",
            "split": "dev",
            "type": "version",
            "lang": "en",
            "question": "How many research laboratories does Centrale Lille have?",
            "as_of": "2025-10-01",
            "answerable": True,
            "evidence": [[{"doc_id": "pub-v25", "quote": "6 research laboratories"}]],
            "answer_points": ["CANARY_POINT_LABS_6"],
            "tags": ["CANARY_TAG_VER"],
            "author": "test",
            "reviewed": True,
            "private": False,
        },
    ]
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(x) for x in synth_items])

    # ---------- Path A (direct)：三入口一致性 ----------
    get_idx_calls = []
    orig_get_index = main.get_index
    monkeypatch.setattr(main, "get_index", lambda: (get_idx_calls.append(1) or orig_get_index()))
    monkeypatch.setattr(ra, "load_cache", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("A 禁止读改写缓存")))
    monkeypatch.setattr(ra, "save_cache", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("A 禁止写改写缓存")))
    monkeypatch.setattr(ra, "build_index", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("A 禁止建 BM25 索引")))

    client = TestClient(main.app)
    a_reply = '{"found": true, "answer": "The CVEC fee is 105 euros per year [1]."}'

    # 1) 同步 /ask?engine=direct（缺省日期 -> 2026-12-11）
    cap_sync_a = _install_http_capture(monkeypatch, [a_reply])
    sync_a = client.get("/ask", params={"q": "What is the CVEC fee?", "engine": "direct"})
    assert sync_a.status_code == 200
    sync_a_data = sync_a.json()

    # 2) 流式 /ask/stream?engine=direct（缺省日期 -> 2026-12-11）
    cap_stream_a = _install_http_capture(monkeypatch, [a_reply])
    stream_a = client.get("/ask/stream", params={"q": "What is the CVEC fee?", "engine": "direct"})
    assert stream_a.status_code == 200
    events_a = _parse_sse(stream_a.text)
    stage_names_a = [(d["stage"], d["status"]) for name, d in events_a if name == "stage"]
    assert stage_names_a == [
        ("retrieve", "start"), ("retrieve", "done"),
        ("generate", "start"), ("generate", "done"),
    ]
    done_a_data = next(d for name, d in events_a if name == "done")

    # 3) 正式评测 --single-turn A（含显式日期与缺省日期两题）
    cap_eval_a = _install_http_capture(monkeypatch, [
        a_reply,
        '{"found": true, "answer": "Centrale Lille has 6 research laboratories [1]."}',
    ])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A", "--strict-profile", "--yes"])
    ra.main()
    eval_a_files = list((tmp_path / "pub").glob("answer-dev-single-turn-A*.json"))
    assert len(eval_a_files) == 1
    eval_a = json.loads(eval_a_files[0].read_text(encoding="utf-8"))
    eval_a_row0 = eval_a["rows"]["SYNTH_CANARY_ID_001"]
    eval_a_row1 = eval_a["rows"]["SYNTH_CANARY_ID_002"]

    # 校验 A 三入口：实际构造的 HTTP 请求体 SHA256、日期、来源、回答、权限完全一致
    assert len(cap_sync_a) == 1 and len(cap_stream_a) == 1 and len(cap_eval_a) == 2
    assert cap_sync_a[0]["sha256"] == cap_stream_a[0]["sha256"] == cap_eval_a[0]["sha256"]
    assert cap_sync_a[0]["body"] == cap_stream_a[0]["body"] == cap_eval_a[0]["body"]
    assert _strip_volatile(done_a_data) == _strip_volatile(sync_a_data)
    assert sync_a_data["engine"] == done_a_data["engine"] == eval_a_row0["engine"] == "direct"
    assert sync_a_data["as_of"] == done_a_data["as_of"] == eval_a_row0["as_of"] == "2026-12-11"
    assert eval_a_row0["as_of_source"] == "default"
    assert eval_a_row1["as_of"] == "2025-10-01" and eval_a_row1["as_of_source"] == "explicit"
    assert sync_a_data["sources"] == done_a_data["sources"] == eval_a_row0["sources"]
    assert sync_a_data["answer"] == done_a_data["answer"] == eval_a_row0["answer"]
    assert get_idx_calls == []  # A 路径从未构建或读取 BM25 索引
    assert len(eval_a_row0["first_hits_meta"]) == 6
    assert all(m["doc_id"] != "priv-99" for m in eval_a_row0["first_hits_meta"])

    # 校验零隐私泄露 & 零评测标签/答案泄漏进入构造请求体
    all_a_req_text = json.dumps([cap_sync_a[0]["body"], cap_eval_a[0]["body"], cap_eval_a[1]["body"]], ensure_ascii=False)
    for forbidden_str in (
        "PRIVATE_CANARY_T16_DO_NOT_LEAK",
        "SYNTH_CANARY_ID_001",
        "CANARY_SECRET_ANSWER_POINT_105",
        "CANARY_MISSING_POINT",
        "CANARY_TAG_EXACT",
        "CANARY_EXPECTED_VERSION_DOC",
        "CANARY_POINT_LABS_6",
    ):
        assert forbidden_str not in all_a_req_text

    # 校验盲评仅生成汇总：不虚报评判失败，不把未评判写成 0 分
    s_a = eval_a["summary"]
    assert s_a["judged"] is False and s_a["judge_mode"] == "not_run"
    assert s_a["n_judge_failed"] == 0 and s_a["n_judge_calls"] == 0 and s_a["n_judge_not_run"] == 2
    assert s_a["point_coverage"] is None and s_a["citation_precision"] is None
    assert s_a["ungrounded_claim_rate"] is None and s_a["miss_refusal_rate"] is None
    assert s_a["generation_config"]["retrieval"]["direct_vector"] is True
    assert s_a["generation_config"]["retrieval"]["table_branch"] is False
    assert s_a["generation_config"]["version_rules"] is False
    assert s_a["generation_config"]["condition_align"] is False
    assert s_a["generation_config"]["function_calling"] is False
    assert s_a["estimate"]["answer"]["calls"] == 2.0 and "rewrite" not in s_a["estimate"] and "judge" not in s_a["estimate"]

    # ---------- Path C (graph)：三入口一致性（固定同一模拟改写） ----------
    monkeypatch.setattr(main, "get_index", orig_get_index)
    monkeypatch.setattr(ra, "build_index", bm25_mod.build_index)
    rw_reply = '{"queries": [{"fr": "montant CVEC", "en": "CVEC fee amount"}]}'
    c_reply = '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "The CVEC fee is 105 euros per year [1]."}'

    # 1) 同步 /ask?engine=graph
    rw_mod.llm_variants.cache_clear()
    cap_sync_c = _install_http_capture(monkeypatch, [rw_reply, c_reply])
    sync_c = client.get("/ask", params={"q": "What is the CVEC fee?", "engine": "graph"})
    assert sync_c.status_code == 200
    sync_c_data = sync_c.json()

    # 2) 流式 /ask/stream?engine=graph
    rw_mod.llm_variants.cache_clear()
    cap_stream_c = _install_http_capture(monkeypatch, [rw_reply, c_reply])
    stream_c = client.get("/ask/stream", params={"q": "What is the CVEC fee?", "engine": "graph"})
    assert stream_c.status_code == 200
    done_c_data = next(d for name, d in _parse_sse(stream_c.text) if name == "done")

    # 3) 正式评测 --single-turn C（单题测试以直接比对首题请求体）
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(synth_items[0])])
    cap_eval_c = _install_http_capture(monkeypatch, [rw_reply, c_reply])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C", "--strict-profile", "--yes"])
    ra.main()
    eval_c_files = list((tmp_path / "pub").glob("answer-dev-single-turn-C*.json"))
    assert len(eval_c_files) == 1
    eval_c = json.loads(eval_c_files[0].read_text(encoding="utf-8"))
    eval_c_row = eval_c["rows"]["SYNTH_CANARY_ID_001"]

    # C 三入口：改写请求体与首答请求体 SHA256 完全一致
    assert len(cap_sync_c) == 2 and len(cap_stream_c) == 2 and len(cap_eval_c) == 2
    assert cap_sync_c[0]["sha256"] == cap_stream_c[0]["sha256"] == cap_eval_c[0]["sha256"]
    assert cap_sync_c[1]["sha256"] == cap_stream_c[1]["sha256"] == cap_eval_c[1]["sha256"]
    assert _strip_volatile(done_c_data) == _strip_volatile(sync_c_data)
    assert sync_c_data["engine"] == done_c_data["engine"] == eval_c_row["engine"] == "graph"
    assert sync_c_data["as_of"] == done_c_data["as_of"] == eval_c_row["as_of"] == "2026-12-11"
    assert sync_c_data["sources"] == done_c_data["sources"] == eval_c_row["sources"]
    assert eval_c_row["live_rewrite_used"] is True
    assert eval_c["summary"]["latency_mode"] == "live_rewrite_end_to_end"
    assert eval_c["summary"]["judged"] is False and eval_c["summary"]["n_judge_failed"] == 0
    assert eval_c["summary"]["generation_config"]["cache"]["live_rewrite_used_for_retrieval"] is True

    # 连续运行 A 与 C 后，全局 settings 未被任何一次调用污染
    assert settings.agent_engine == "graph"
    assert settings.version_rules is True
    assert settings.verify_condition_align is True
    assert settings.agent_function_calling is True


def test_direct_version_switch_and_same_question_different_dates(test_db, monkeypatch):  # noqa: F811
    """受控版本后处理测试能力：关侧同问异日请求体完全相同；开侧仅对前 6 条执行 apply_versions，同问异日产生合理差异。"""
    _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    q = "How many research laboratories does Centrale Lille have?"

    cap_off_2025 = _install_http_capture(monkeypatch, ['{"found": true, "answer": "6 [1]."}'])
    r_off_25 = st.answer_direct(
        test_db, lambda: fake_emb, "BAAI/bge-m3", q,
        st.direct_single_turn_config(as_of=date(2025, 10, 1), versions=False),
    )
    cap_off_2026 = _install_http_capture(monkeypatch, ['{"found": true, "answer": "6 [1]."}'])
    r_off_26 = st.answer_direct(
        test_db, lambda: fake_emb, "BAAI/bge-m3", q,
        st.direct_single_turn_config(as_of=date(2026, 12, 11), versions=False),
    )
    assert cap_off_2025[0]["sha256"] == cap_off_2026[0]["sha256"]
    assert [h.doc_id for h in r_off_25.hits] == [h.doc_id for h in r_off_26.hits]

    cap_on_2025 = _install_http_capture(monkeypatch, ['{"found": true, "answer": "6 [1]."}'])
    r_on_25 = st.answer_direct(
        test_db, lambda: fake_emb, "BAAI/bge-m3", q,
        st.direct_single_turn_config(as_of=date(2025, 10, 1), versions=True),
    )
    cap_on_2026 = _install_http_capture(monkeypatch, ['{"found": true, "answer": "7 [1]."}'])
    r_on_26 = st.answer_direct(
        test_db, lambda: fake_emb, "BAAI/bge-m3", q,
        st.direct_single_turn_config(as_of=date(2026, 12, 11), versions=True),
    )
    # 开侧在 2025-10-01 时 pub-v26 尚未发布(2026-06-01)，在 2026-12-11 时 pub-v25 已被 confirmed 取代并移除
    assert cap_on_2025[0]["sha256"] != cap_on_2026[0]["sha256"]
    assert "pub-v25" in [h.doc_id for h in r_on_25.hits]
    assert "pub-v26" in [h.doc_id for h in r_on_26.hits]
    assert "pub-v25" not in [h.doc_id for h in r_on_26.hits]
    # 开侧移除被取代旧版后，不从第 7 名额外拉取 pub-09
    assert "pub-09" not in [h.doc_id for h in r_on_26.hits]


def test_direct_campus_isolation_empty_hits_missing_vectors_and_digest_mismatch(test_db, monkeypatch):  # noqa: F811
    """校区过滤、空命中、缺向量、向量模型不符、索引摘要不符、非 6 的 k：全部显式报错或按原无证据返回，禁止自动换路径。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "embedder", lambda: fake_emb)
    client = TestClient(main.app)

    # 1) 校区隔离：问 Lens 时排除 Lille 专属块，保留 Lens 与通用块
    cap_lens = _install_http_capture(monkeypatch, ['{"found": true, "answer": "13 rue Jean Souvraz [1]."}'])
    r_lens = st.answer_direct(
        test_db, lambda: fake_emb, "BAAI/bge-m3", "What is the Lens campus address?",
        st.direct_single_turn_config(),
    )
    doc_ids_lens = [h.doc_id for h in r_lens.hits]
    assert "pub-04" in doc_ids_lens and "pub-05" not in doc_ids_lens and "priv-99" not in doc_ids_lens
    assert "Villeneuve d'Ascq" not in json.dumps(cap_lens[0]["body"])

    # 2) k != 6：/ask 与 /ask/stream 均直接返回 400，零模型调用
    cap_none = _install_http_capture(monkeypatch, ['{"found": true, "answer": "x"}'])
    assert client.get("/ask", params={"q": "CVEC?", "engine": "direct", "k": 4}).status_code == 400
    assert client.get("/ask/stream", params={"q": "CVEC?", "engine": "direct", "k": 4}).status_code == 400
    assert cap_none == []

    # 3) 空命中：沿用原无证据行为，0 次模型调用
    with monkeypatch.context() as mp:
        mp.setattr(st, "vector_search", lambda *a, **kw: [])
        r_empty = st.answer_direct(
            test_db, lambda: fake_emb, "BAAI/bge-m3", "empty_nomatch question?",
            st.direct_single_turn_config(),
        )
    assert r_empty.answer.found is False and r_empty.hits == [] and cap_none == []
    assert "检索没有返回任何结果" in r_empty.answer.warnings

    # 4) 索引摘要不符：/ask 返回 503，/ask/stream 推送 DirectUnavailableError，不自动回退
    with monkeypatch.context() as mp:
        mp.setattr(settings, "single_turn_index_digest", "deadbeef0000")
        assert client.get("/ask", params={"q": "CVEC?", "engine": "direct"}).status_code == 503
        s_bad = client.get("/ask/stream", params={"q": "CVEC?", "engine": "direct"})
        errs = [d for name, d in _parse_sse(s_bad.text) if name == "error"]
        assert len(errs) == 1 and errs[0]["code"] == "DirectUnavailableError"
        assert cap_none == []

    # 5) 向量模型名不符：DirectUnavailableError
    wrong_emb = _FakeEmbedder(name="wrong/model")
    with pytest.raises(st.DirectUnavailableError, match="已加载的向量模型"):
        st.answer_direct(test_db, lambda: wrong_emb, "BAAI/bge-m3", "CVEC?", st.direct_single_turn_config())

    # 6) 仅剩非公开向量（删掉所有公开向量）：公开 direct 明确报缺向量 503，不回退 BM25
    test_db.execute(
        "DELETE FROM embedding WHERE chunk_id IN ("
        "SELECT c.chunk_id FROM chunk c JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id WHERE v.access = 'public')"
    )
    test_db.commit()
    assert st.has_direct_vectors(test_db, "BAAI/bge-m3", include_private=False) is False
    assert client.get("/ask", params={"q": "CVEC?", "engine": "direct"}).status_code == 503
    s_novec = client.get("/ask/stream", params={"q": "CVEC?", "engine": "direct"})
    errs_novec = [d for name, d in _parse_sse(s_novec.text) if name == "error"]
    assert len(errs_novec) == 1 and errs_novec[0]["code"] == "DirectUnavailableError"
    assert cap_none == []
    assert meta["digest"] != ""  # 确保前面真实算出了 64 位摘要


# ---------- 4. 缓存防污染、正式 C 现场改写实用于检索、格式重试、未知用量与反馈记录 ----------

def test_cache_contamination_prevented_and_formal_c_uses_live_rewrite_in_retrieval(test_db, monkeypatch, tmp_path):  # noqa: F811
    """反例回归：即使磁盘改写缓存、内存改写缓存与 LLM CallCache 均存在毒化旧条目：
    - A 完全无视并绕过所有缓存；
    - 正式 C 现场改写的结果真正进入 BM25 与向量检索，而不是只计费计时后仍取旧缓存。"""
    _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(runopts, "LLM_CACHE_DIR", tmp_path / "llm_cache")

    q = "What is the CVEC fee?"
    # 毒化 1：内存改写缓存
    rw_mod.llm_variants.cache_clear()
    prof_key = rw_mod.rewrite_profile()[0]
    rw_mod._LLM_VARIANTS_CACHE[(prof_key, q, False)] = ("POISONED_MEM_REWRITE",)
    # 毒化 2：磁盘改写缓存
    monkeypatch.setattr(common, "EVALS_DIR", tmp_path / "evals_pub")
    common.save_cache({q: {"variants": ["POISONED_DISK_REWRITE"], "source": "llm"}}, private=False)

    # 毒化 3：外层主动打开 llm.use_cache({"answer", "rewrite"}) 并预先写入毒化回答
    poison_dir = tmp_path / "poison_call_cache"
    cap_seed = _install_http_capture(monkeypatch, ['{"found": true, "answer": "POISONED_CACHED_ANSWER [1]."}'])
    with llm.use_cache(poison_dir, {"answer", "rewrite"}):
        # 构造一次同样输入的调用写入缓存
        r_seed = st.answer_direct(test_db, lambda: fake_emb, "BAAI/bge-m3", q, st.direct_single_turn_config())
        assert r_seed.answer.found is True and len(cap_seed) == 1
        # 手动把同请求写进 CallCache 模拟历史遗留毒化缓存
        cfg_llm = llm.role_config("answer")
        key_a = llm.CallCache.key(cfg_llm, cap_seed[0]["body"])
        llm._cache.put("answer", key_a, '{"found": true, "answer": "POISONED_CACHED_ANSWER [1]."}',
                       {"model": "deepseek-flash", "prompt": 10, "completion": 5})

        # A 在外层开启 CallCache 时依然必须绕过缓存发起真实请求
        cap_a = _install_http_capture(monkeypatch, ['{"found": true, "answer": "FRESH_DIRECT_ANSWER [1]."}'])
        rows_a = ra.run_direct_generation([{"id": "t1", "question": q, "answerable": True, "evidence": [], "answer_points": []}])
        assert len(cap_a) == 1
        assert rows_a["t1"]["answer"] == "FRESH_DIRECT_ANSWER [1]."
        assert not any(c.get("cached") for c in rows_a["t1"]["usage_answer"])

        # 正式 C：记录实际进入检索的查询词，证明使用的是现场改写 LIVE_UNIQUE_TOKEN_C 而非毒化缓存
        seen_encoded: list[list[str]] = []
        orig_encode = fake_emb.encode
        monkeypatch.setattr(fake_emb, "encode", lambda xs: (seen_encoded.append(list(xs)) or orig_encode(xs)))

        cap_c = _install_http_capture(monkeypatch, [
            '{"queries": [{"fr": "LIVE_UNIQUE_TOKEN_C_FR", "en": "LIVE_UNIQUE_TOKEN_C_EN"}]}',
            '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "FRESH_C_ANSWER [1]."}',
        ])
        rows_c = ra.run_formal_c_generation([{"id": "t1", "question": q, "answerable": True, "evidence": [], "answer_points": []}])
        assert len(cap_c) == 2
        assert rows_c["t1"]["answer"] == "FRESH_C_ANSWER [1]."
        assert rows_c["t1"]["live_rewrite_used"] is True
        flat_encoded = [x for batch in seen_encoded for x in batch]
        assert "LIVE_UNIQUE_TOKEN_C_FR" in flat_encoded and "LIVE_UNIQUE_TOKEN_C_EN" in flat_encoded
        assert "POISONED_DISK_REWRITE" not in flat_encoded
        assert "POISONED_MEM_REWRITE" not in flat_encoded
        assert not any(c.get("cached") for c in rows_c["t1"]["usage_rewrite"] + rows_c["t1"]["usage_answer"])


def test_direct_format_retry_unknown_usage_missing_key_sanitization_and_feedback(test_db, monkeypatch):  # noqa: F811
    """覆盖格式重试（含截断加倍 max_tokens）、超时未知用量、无密钥、错误脱敏与反馈入库关联。"""
    _seed_synthetic_public_db(test_db)
    test_db.execute(Path("db/feedback.sql").read_text(encoding="utf-8"))
    test_db.commit()
    fb_url = settings.database_url.rsplit("/", 1)[0] + "/" + test_db.info.dbname

    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "feedback_public_url", fb_url)
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "embedder", lambda: fake_emb)
    client = TestClient(main.app)

    # 1) 无密钥：0 次模型调用，返回安全提示和原文出处，不入反馈库
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    r_nokey = client.get("/ask", params={"q": "What is the CVEC fee?", "engine": "direct"}).json()
    assert r_nokey["found"] is False and "没有配置密钥" in (r_nokey["error"] or "")
    assert len(r_nokey["sources"]) == 6 and "feedback_token" not in r_nokey

    # 2) 截断格式重试 -> 第二次成功：max_tokens 3000 -> 4500、temperature 0 -> 0.2、两次用量均记账、反馈绑定 engine="direct"
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    cap_retry = _install_http_capture(monkeypatch, [
        {
            "model": "deepseek-flash",
            "usage": {"prompt_tokens": 200, "completion_tokens": 3000},
            "choices": [{"finish_reason": "length", "message": {"content": '{"found": true'}}],
        },
        '{"found": true, "answer": "CVEC is 105 euros [1]."}',
    ])
    resp_ok = client.get("/ask", params={"q": "What is the CVEC fee?", "engine": "direct"})
    assert resp_ok.status_code == 200 and resp_ok.headers["cache-control"] == "no-store"
    data_ok = resp_ok.json()
    assert data_ok["found"] is True and data_ok["engine"] == "direct"
    assert len(cap_retry) == 2
    assert cap_retry[0]["body"]["max_tokens"] == 3000 and cap_retry[0]["body"]["temperature"] == 0.0
    assert cap_retry[1]["body"]["max_tokens"] == 4500 and cap_retry[1]["body"]["temperature"] == 0.2
    assert any("第一次输出格式有误，已重试一次（输出被截断）" in w for w in data_ok["warnings"])
    assert "feedback_token" in data_ok

    # 验证反馈库记录 engine="direct"、citations、tools=[]、2 次 model_calls，且可点赞和删除
    fb_row = test_db.execute("SELECT engine, citations, tools, model_calls FROM qa_record").fetchone()
    assert fb_row[0] == "direct" and fb_row[1][0]["doc_id"] == "pub-01" and fb_row[2] == [] and len(fb_row[3]) == 2
    assert client.post("/feedback", json={"feedback_token": data_ok["feedback_token"], "vote": 1}).status_code == 200
    assert client.request("DELETE", "/feedback", json={"feedback_token": data_ok["feedback_token"]}).status_code == 200

    # 3) 超时未知用量与异常脱敏（含敏感标记绝不透传）
    secret = "SECRET_BEARER_TOKEN_XYZ_987"
    _install_http_capture(monkeypatch, [httpx.ReadTimeout(f"timeout with {secret}")])
    with llm.collect() as calls_timeout:
        res_to = st.answer_direct(test_db, lambda: fake_emb, "BAAI/bge-m3", "What is the CVEC fee?",
                                  st.direct_single_turn_config())
    assert res_to.answer.error and "ReadTimeout" in res_to.answer.error and secret not in res_to.answer.error
    rep = cost.report(calls_timeout)
    assert rep["answer"]["calls"] == 1 and rep["answer"]["unknown_usage_calls"] == 1
    assert rep["answer"]["cost_complete"] is False and rep["total"]["cost_complete"] is False


def test_cli_conflicts_non_overwrite_and_rejudge_compat(test_db, monkeypatch, tmp_path):  # noqa: F811
    """校验 CLI 冲突拦截、A/C 防覆盖独立保存，以及 --single-turn A 结果兼容 --judge-only 重评。"""
    _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    item = {
        "id": "d1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True,
        "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
        "answer_points": ["105 euros"], "author": "t", "reviewed": True, "private": False,
    }
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(item)])

    for bad_argv in (
        ["run_answer", "dev", "--single-turn", "A", "--engine", "graph"],
        ["run_answer", "dev", "--single-turn", "C", "--engine", "direct"],
        ["run_answer", "dev", "--single-turn", "A", "--judge-only"],
        ["run_answer", "dev", "--single-turn", "A", "--private"],
        ["run_answer", "dev", "--single-turn", "A", "--gen-cache"],
        ["run_answer", "dev", "--single-turn", "C", "--rewrite-cache", "legacy"],
        ["run_answer", "dev", "--no-judge", "--judge-only"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit):
            ra.main()

    # 连续运行两次 A：防覆盖生成 -run2，原文件逐字节不变
    _install_http_capture(monkeypatch, ['{"found": true, "answer": "CVEC is 105 euros [1]."}'])
    digest_prefix = st.compute_index_digest(test_db, "BAAI/bge-m3", False)[:16]
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A", "--index-digest", digest_prefix, "--yes"])
    ra.main()
    f1 = tmp_path / "pub" / "answer-dev-single-turn-A.json"
    raw1 = f1.read_bytes()
    ra.main()
    f2 = tmp_path / "pub" / "answer-dev-single-turn-A-run2.json"
    assert f1.read_bytes() == raw1 and f2.exists()
    data_f1 = json.loads(raw1.decode("utf-8"))
    assert data_f1["summary"]["generation_config"]["verified_index_digest"].startswith(digest_prefix)
    assert data_f1["summary"]["generation_config"]["index_digest_format"] == st.INDEX_DIGEST_FORMAT

    # 兼容 --judge-only --source 复评 A 的仅生成文件
    _install_http_capture(monkeypatch, [json.dumps({
        "claims": [{"text": "CVEC is 105 euros.", "citations": [1], "supported": True, "grounded": True, "reason": "ok"}],
        "points": [{"point": "105 euros", "covered": True}],
    })])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--source", str(f1), "--yes"])
    ra.main()
    rejudge_files = list((tmp_path / "pub").glob("*rejudge*.json"))
    assert len(rejudge_files) == 1
    rj = json.loads(rejudge_files[0].read_text(encoding="utf-8"))
    assert rj["summary"]["engine"] == "direct"
    assert rj["summary"]["generation_config"]["llm"]["rewrite"] is None
    assert rj["summary"]["point_coverage"] == 1.0


# ---------- 5. 多轮 /chat 隔离：始终使用 graph，不受单轮 direct 影响 ----------

def test_chat_stays_on_graph_even_when_direct_runs_or_global_engine_is_direct(monkeypatch):
    """验证 /chat 首轮、追问与删除始终使用 graph，绝不继承单轮 direct 或 2026-12-11 缺省日。"""
    seen_opts = []

    class _DummyConn:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "agent_engine", "direct")  # 模拟隔离切换全局默认，/chat 仍须锁定 graph
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)

    orig_prepare = run.prepare_question

    def spy_prepare(conn, index, get_embedder, model, q, opts, **kw):
        seen_opts.append(opts)
        h = Hit("c1", 0.9, "CVEC is 105 euros.", "en", "pub-01", "CVEC", ["CVEC"], 1, "2026-27",
                None, "active", "public", "https://centralelille.fr/cvec", section_id="pub-01#h1", chunk_ids=["c1"])
        return run.Prepared(question=q, rewrite=rw_mod.Rewrite(q, [q], "none"), hits=[h], mode="hybrid", timing_retrieve=0.01)

    monkeypatch.setattr("app.agent.chat.prepare_question", spy_prepare)
    monkeypatch.setattr(ans, "chat_json", lambda *a, **kw: {
        "sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [],
        "found": True, "answer": "CVEC is 105 euros [1].",
    })
    assert orig_prepare is not None

    client = TestClient(main.app)
    r = client.post("/chat", json={"message": "What is the CVEC fee?"})
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-store"
    body = r.json()
    assert body["engine"] == "graph"
    assert body["as_of"] == date.today().isoformat()   # 不透传单轮 2026-12-11 缺省日
    assert len(seen_opts) == 1 and seen_opts[0].engine == "graph"

    del_r = client.request("DELETE", "/chat", headers={"X-Chat-Session": body["session_id"]})
    assert del_r.status_code == 200 and del_r.json() == {"deleted": True}


# ---------- 6. 前端真实 JS 执行测试（Node VM）：三语、切换默认、防重复回退、旧记录与多轮隔离 ----------

_NODE_UI_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const html = fs.readFileSync(process.argv[2], "utf8");
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
assert(scriptMatch, "missing <script> in index.html");
const rawScript = scriptMatch[1];

function makeEl(tag, id = "") {
  const listeners = new Map();
  const children = [];
  const attrs = new Map();
  const elem = {
    tagName: tag.toUpperCase(),
    id,
    className: "",
    textContent: "",
    value: "",
    hidden: false,
    disabled: false,
    open: false,
    dataset: {},
    style: {},
    children,
    get childNodes() { return children; },
    classList: {
      add() {}, remove() {}, toggle() {},
    },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.get(k) || null; },
    addEventListener(ev, fn) {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    dispatch(ev, evtObj = {}) {
      for (const fn of (listeners.get(ev) || [])) fn(evtObj);
    },
    append(...nodes) {
      for (const n of nodes) children.push(n);
    },
    replaceChildren(...nodes) {
      children.length = 0;
      for (const n of nodes) children.push(n);
    },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    focus() {},
    scrollIntoView() {},
    requestSubmit() { this.dispatch("submit", { preventDefault() {} }); },
    remove() {},
    get allText() {
      return (this.textContent || "") + " " + this.children.map((c) => typeof c === "string" ? c : c.allText).join(" ");
    },
  };
  return elem;
}

function createEnv({ search = "", fetchImpl, defaultEngineOverride = null, disableReadableStream = false }) {
  const byId = new Map();
  const langBtns = ["zh", "en", "fr"].map((l) => {
    const b = makeEl("button");
    b.dataset.lang = l;
    return b;
  });
  const modeBtns = ["single", "chat"].map((m) => {
    const b = makeEl("button");
    b.dataset.mode = m;
    return b;
  });
  function getOrCreate(id) {
    if (!byId.has(id)) byId.set(id, makeEl("div", id));
    return byId.get(id);
  }
  // 预建关键表单控件
  getOrCreate("engine-select").value = "";
  getOrCreate("as-of").value = "";
  getOrCreate("chat-as-of").value = "";
  getOrCreate("q").value = "";
  getOrCreate("chat-input").value = "";

  const replacedUrls = [];
  const ctx = {
    console,
    URL,
    URLSearchParams,
    TextDecoder,
    ReadableStream: disableReadableStream ? undefined : ReadableStream,
    AbortController,
    Date,
    Math,
    Number,
    String,
    Array,
    Object,
    Map,
    Set,
    JSON,
    Error,
    RegExp,
    setInterval: () => 1,
    clearInterval: () => {},
    location: { search },
    history: { replaceState: (_a, _b, url) => replacedUrls.push(url) },
    document: {
      documentElement: { lang: "zh-CN" },
      getElementById: getOrCreate,
      createElement: (tag) => makeEl(tag),
      querySelectorAll: (sel) => sel === ".lang-btn" ? langBtns : (sel === ".mode-btn" ? modeBtns : []),
    },
    fetch: fetchImpl,
    confirm: () => true,
    prompt: () => "",
  };
  let code = rawScript;
  if (defaultEngineOverride !== null) {
    code = code.replace(
      /const SINGLE_TURN_DEFAULT_ENGINE = "[^"]*";/,
      `const SINGLE_TURN_DEFAULT_ENGINE = ${JSON.stringify(defaultEngineOverride)};`
    );
  }
  code += "\nthis.__exports = { state, ask, renderResponse, renderOutcomeAndTrace, switchMode, sendChatMessage, applyLocale, loadStatus };";
  vm.createContext(ctx);
  vm.runInContext(code, ctx);
  return { ctx, byId, langBtns, modeBtns, replacedUrls, exp: ctx.__exports };
}

function makeStreamResponse(chunks, status = 200) {
  const enc = new TextEncoder();
  let i = 0;
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => ({ detail: `err-${status}` }),
    body: {
      getReader() {
        return {
          async read() {
            if (i >= chunks.length) return { value: undefined, done: true };
            const v = chunks[i++];
            if (v instanceof Error) throw v;
            return { value: enc.encode(v), done: false };
          },
        };
      },
    },
  };
}

(async () => {
  // 1) 现行默认保持 ""，手动选择 direct 与三语切换，且 /health=graph 不覆盖已选 direct
  {
    const urls = [];
    const env = createEnv({
      search: "?engine=direct",
      fetchImpl: async (url) => {
        urls.push(url);
        if (url === "/health") return { ok: true, status: 200, json: async () => ({ db: "ok", llm: true, include_private: false, agent_engine: "graph" }) };
        return makeStreamResponse([
          'event: stage\ndata: {"stage":"retrieve","status":"start","engine":"direct"}\n\n',
          'event: stage\ndata: {"stage":"retrieve","status":"done","engine":"direct","hits":6,"ms":12}\n\n',
          'event: stage\ndata: {"stage":"generate","status":"start","round":1,"engine":"direct"}\n\n',
          'event: done\ndata: {"query":"CVEC?","engine":"direct","as_of":"2026-12-11","answer":"105 euros [1].","found":true,"sources":[{"n":1,"doc_id":"pub-01","citation":"[pub-01]","text":"105 euros","access":"public","validity":"active"}],"warnings":[],"error":null,"verify":{"engine":"direct","v1":false,"v23":false,"as_of":"2026-12-11","timing":{"generate_1":0.5}},"rewrite":{"source":"none","queries":["CVEC?"]},"timing_ms":{"retrieve":12,"generate":500}}\n\n',
        ]);
      },
    });
    await env.exp.loadStatus();
    assert.strictEqual(env.byId.get("engine-select").value, "direct", "/health graph 不得覆盖已选 direct");
    await env.exp.ask("CVEC?", "", "direct");
    assert(urls.some((u) => u.startsWith("/ask/stream?") && u.includes("engine=direct")));
    assert(!urls.some((u) => u.startsWith("/ask?")));
    assert(env.byId.get("answer-meta-right").textContent.includes("2026-12-11"));
    assert.strictEqual(env.byId.get("trace-steps").children.length, 2, "direct 只展示检索与直接生成 2 步");

    // 三语切换验证
    for (const [lang, expectedHint] of [["zh", "2026-12-11"], ["en", "Direct Vector"], ["fr", "Vecteur direct"]]) {
      env.exp.state.lang = lang;
      env.exp.applyLocale();
      assert(env.byId.get("opt-engine-direct").textContent.includes("direct"));
      assert(env.byId.get("outcome-row").allText.includes(expectedHint) || env.byId.get("asof-hint").textContent.includes(expectedHint));
    }

    // 旧记录缺少 engine 字段：必须标「历史默认」，绝不冒充 A/direct
    env.exp.state.lang = "zh";
    env.exp.applyLocale();
    env.exp.renderResponse({
      query: "old?", answer: "old ans", found: true, sources: [], warnings: [], error: null,
      verify: {}, timing_ms: { retrieve: 10, generate: 20 },
    });
    assert(env.byId.get("outcome-row").allText.includes("历史默认"));
    assert(!env.byId.get("outcome-row").allText.includes("纯向量"));
  }

  // 2) 隔离验证目标默认（SINGLE_TURN_DEFAULT_ENGINE = "direct"）：页面初始即选中 direct，/health=graph 不覆盖
  {
    const env = createEnv({
      defaultEngineOverride: "direct",
      fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({ db: "ok", llm: true, include_private: false, agent_engine: "graph" }) }),
    });
    await env.exp.loadStatus();
    assert.strictEqual(env.byId.get("engine-select").value, "direct");
    assert(env.byId.get("asof-hint").textContent.includes("2026-12-11"));
  }

  // 3) 合法同步回退：仅 404/405 确认未执行时回退 /ask 并保留全部参数
  {
    const calls = [];
    const env = createEnv({
      fetchImpl: async (url) => {
        calls.push(url);
        if (url === "/health") return { ok: true, status: 200, json: async () => ({ db: "ok", llm: true, include_private: false, agent_engine: "graph" }) };
        if (url.startsWith("/ask/stream?")) return { ok: false, status: 404, json: async () => ({ detail: "Not Found" }) };
        return {
          ok: true, status: 200,
          json: async () => ({ query: "CVEC?", engine: "direct", as_of: "2025-10-01", answer: "ok", found: true, sources: [], warnings: [], error: null, verify: { engine: "direct" }, timing_ms: { retrieve: 5, generate: 10 } }),
        };
      },
    });
    await env.exp.ask("CVEC?", "2025-10-01", "direct");
    const askCalls = calls.filter((u) => u.startsWith("/ask"));
    assert.strictEqual(askCalls.length, 2);
    assert(askCalls[0].startsWith("/ask/stream?") && askCalls[0].includes("as_of=2025-10-01") && askCalls[0].includes("engine=direct"));
    assert(askCalls[1].startsWith("/ask?") && askCalls[1].includes("as_of=2025-10-01") && askCalls[1].includes("engine=direct"));
  }

  // 4) 禁止自动重复提交：HTTP 200 空流、半途断流、event:error、HTTP 400、HTTP 503、网络错误 均绝不调用 /ask
  const noFallbackCases = [
    ["http200_empty", async () => makeStreamResponse([], 200)],
    ["http200_mid_drop", async () => makeStreamResponse(['event: stage\ndata: {"stage":"retrieve","status":"done","engine":"direct"}\n\n'], 200)],
    ["http200_read_throw", async () => makeStreamResponse(['event: stage\ndata: {"stage":"retrieve","status":"start"}\n\n', new Error("ECONNRESET")], 200)],
    ["http200_sse_error", async () => makeStreamResponse(['event: error\ndata: {"code":"DirectUnavailableError","error":"缺向量"}\n\n'], 200)],
    ["http400", async () => ({ ok: false, status: 400, json: async () => ({ detail: "k 必须为 6" }) })],
    ["http503", async () => ({ ok: false, status: 503, json: async () => ({ detail: "缺向量" }) })],
    ["network_err", async () => { throw new Error("Failed to fetch"); }],
  ];
  for (const [label, handler] of noFallbackCases) {
    const calls = [];
    const env = createEnv({
      fetchImpl: async (url) => {
        if (url === "/health") return { ok: true, status: 200, json: async () => ({ db: "ok", llm: true, include_private: false, agent_engine: "graph" }) };
        calls.push(url);
        return handler(url);
      },
    });
    await env.exp.ask("CVEC?", "", "direct");
    assert.strictEqual(calls.length, 1, `${label}: 禁止自动回退重复提交，实际请求=${JSON.stringify(calls)}`);
    assert(calls[0].startsWith("/ask/stream?"), `${label}: 首个请求应为 /ask/stream`);
    assert(env.exp.state.lastError, `${label}: 应向用户展示错误`);
  }

  // 5) 浏览器无 ReadableStream 时：发送前即直走 /ask，不发 /ask/stream
  {
    const calls = [];
    const env = createEnv({
      disableReadableStream: true,
      fetchImpl: async (url) => {
        if (url === "/health") return { ok: true, status: 200, json: async () => ({ db: "ok", llm: true, include_private: false, agent_engine: "graph" }) };
        calls.push(url);
        return {
          ok: true, status: 200,
          json: async () => ({ query: "CVEC?", engine: "direct", as_of: "2026-12-11", answer: "ok", found: true, sources: [], warnings: [], error: null, verify: { engine: "direct" }, timing_ms: { retrieve: 1, generate: 2 } }),
        };
      },
    });
    await env.exp.ask("CVEC?", "", "direct");
    assert.strictEqual(calls.length, 1);
    assert(calls[0].startsWith("/ask?") && calls[0].includes("engine=direct"));
  }

  // 6) 历史回放、无效 URL 校验、取消流不重复提交与错误重试保留参数
  {
    const calls = [];
    const env = createEnv({
      search: "?engine=bogus&as_of=2025-10-01",
      fetchImpl: async (url) => {
        if (url === "/health") return { ok: true, status: 200, json: async () => ({ db: "ok", llm: true, include_private: false, agent_engine: "graph" }) };
        calls.push(url);
        return { ok: false, status: 503, json: async () => ({ detail: "缺向量" }) };
      },
    });
    assert.strictEqual(env.byId.get("engine-select").value, "", "非法 URL engine=bogus 应被忽略");
    await env.exp.ask("CVEC?", "2025-10-01", "direct");
    assert.strictEqual(calls.length, 1);
    assert(calls[0].includes("as_of=2025-10-01") && calls[0].includes("engine=direct"));

    // AbortError（取消）：绝不触发同步 /ask 回退
    const abortCalls = [];
    const envAbort = createEnv({
      fetchImpl: async (url) => {
        if (url === "/health") return { ok: true, status: 200, json: async () => ({ db: "ok", llm: true, include_private: false, agent_engine: "graph" }) };
        abortCalls.push(url);
        const err = new Error("Aborted");
        err.name = "AbortError";
        throw err;
      },
    });
    await envAbort.exp.ask("CVEC?", "2025-10-01", "direct");
    assert.strictEqual(abortCalls.length, 1, "取消请求后禁止回退 /ask");
    assert(abortCalls[0].startsWith("/ask/stream?"));
  }

  // 7) 模式切换与多轮隔离：单轮 direct 与日期不透传给 POST /chat
  {
    const chatPayloads = [];
    const env = createEnv({
      defaultEngineOverride: "direct",
      fetchImpl: async (url, init) => {
        if (url === "/health") return { ok: true, status: 200, json: async () => ({ db: "ok", llm: true, include_private: false, agent_engine: "graph" }) };
        if (url === "/chat") {
          chatPayloads.push(JSON.parse(init.body));
          return {
            ok: true, status: 200,
            json: async () => ({
              status: "completed", session_id: "sid-1", session_reset: false, turn: 1,
              message: "Spring?", standalone: "Spring?", lang: "en", as_of: "2026-12-27",
              index_epoch: 0, engine: "graph", slots: {}, slots_used: {}, uses_history: false,
              resolution_mode: "first_turn", cancelled_pending: false, calls: { rewrite: 1, clarify: 0, generate: 1 },
              answer: "ans", found: true, sources: [], warnings: [], error: null, verify: {}, timing_ms: { retrieve: 1, generate: 1 },
            }),
          };
        }
        return makeStreamResponse(['event: done\ndata: {"query":"single q","engine":"direct","as_of":"2026-12-11","answer":"a","found":true,"sources":[],"warnings":[],"error":null,"verify":{"engine":"direct"},"timing_ms":{"retrieve":1,"generate":1}}\n\n']);
      },
    });
    await env.exp.ask("single q", "", "direct");
    env.exp.switchMode("chat");
    assert.strictEqual(env.exp.state.chat.items.length, 0, "切到多轮不应带入单轮问题");
    await env.exp.sendChatMessage("Spring?");
    assert.strictEqual(chatPayloads.length, 1);
    assert.strictEqual("engine" in chatPayloads[0], false, "POST /chat 不得透传 engine=direct");
    assert.strictEqual("as_of" in chatPayloads[0], false, "POST /chat 不得透传单轮默认 2026-12-11");
  }

  console.log("ALL_NODE_UI_CHECKS_PASSED");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


def test_frontend_js_execution_trilingual_fallback_and_isolation(tmp_path):
    """在 Node 中实际执行 app/static/index.html 脚本，验证三语、目标默认、防重复回退、旧记录与多轮隔离。"""
    harness = tmp_path / "ui_harness.js"
    harness.write_text(_NODE_UI_HARNESS, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(harness), str(main.INDEX_HTML)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node UI 验证失败：\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_NODE_UI_CHECKS_PASSED" in proc.stdout


# ---------- 7. 首审返修五组回归测试（全部独立复现并验证修复） ----------

@pytest.mark.parametrize("path", ["A", "C"])
def test_review_group1_formal_cli_enforces_model_and_required_index_digest(test_db, monkeypatch, tmp_path, path):  # noqa: F811
    """组 1：--single-turn A/C 自动强制核对正式模型与索引摘要，--llm dev、继承 dev 预设、缺摘要均在首次请求前停止。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "qwen_api_key", "test-qwen-key")
    monkeypatch.setattr(settings, "single_turn_index_digest", "")
    monkeypatch.setattr(settings, "single_turn_strict_profile", False)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    item = {
        "id": "r1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True,
        "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
        "answer_points": ["105"], "author": "t", "reviewed": True, "private": False,
    }
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(item)])
    cap = _install_http_capture(monkeypatch, ['{"found": true, "answer": "x [1]."}'])

    # 1) --llm dev 被拦截（即使提供有效摘要）
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", path, "--llm", "dev",
                                      "--index-digest", meta["digest"][:16], "--yes"])
    with pytest.raises(SystemExit):
        ra.main()
    assert cap == []

    # 2) 进程默认继承 llm_preset='dev'（未传 --llm）同样被拦截
    with monkeypatch.context() as mp:
        mp.setattr(settings, "llm_preset", "dev")
        mp.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", path,
                                 "--index-digest", meta["digest"][:16], "--yes"])
        with pytest.raises(SystemExit):
            ra.main()
    assert cap == []

    # 3) 缺少索引摘要（不传 --index-digest 且未配 SINGLE_TURN_INDEX_DIGEST）无论是否加 --strict-profile 均拦截
    for extra in ([], ["--strict-profile"]):
        monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", path, *extra, "--yes"])
        with pytest.raises(SystemExit):
            ra.main()
    assert cap == []

    # 4) Web API 开启 SINGLE_TURN_STRICT_PROFILE 但缺索引摘要时，direct 和 graph 均返回 400 且 0 次模型调用
    monkeypatch.setattr(settings, "single_turn_strict_profile", True)
    client = TestClient(main.app)
    for eng in ("direct", "graph"):
        assert client.get("/ask", params={"q": "CVEC?", "engine": eng}).status_code == 400
        assert client.get("/ask/stream", params={"q": "CVEC?", "engine": eng}).status_code == 400
    assert cap == []


def test_review_group2_index_digest_covers_citations_text_versions_and_compose_passthrough(test_db):  # noqa: F811
    """组 2：在真实临时 PostgreSQL 验证页码、路径、标题、版本、正文、scope、取代状态与向量任一变化均改变摘要，且 Compose 透传两项配置。"""
    _seed_synthetic_public_db(test_db)
    base = st.compute_index_digest(test_db, "BAAI/bge-m3", False)

    mutations = [
        ("page_start", "UPDATE section SET page_start = 999 WHERE section_id = 'pub-01#h1'"),
        ("path", "UPDATE section SET path = ARRAY['Public Guide CVEC', 'Changed Path'] WHERE section_id = 'pub-01#h1'"),
        ("heading", "UPDATE section SET heading = 'Modified Heading' WHERE section_id = 'pub-01#h1'"),
        ("family_title", "UPDATE document_family SET title = 'Modified Family Title' WHERE family_id = 'fam-labs'"),
        ("version_label", "UPDATE document_version SET version_label = 'v99' WHERE doc_id = 'pub-01'"),
        ("source_url", "UPDATE document_version SET source_url = 'https://centralelille.fr/changed' WHERE doc_id = 'pub-01'"),
        ("chunk_text_without_hash", "UPDATE chunk SET text = text || ' mutated' WHERE chunk_id = 'pub-01#h1:0'"),
        ("chunk_scope", "UPDATE chunk SET scope = '{\"campus\": [\"Lille\"]}'::jsonb WHERE chunk_id = 'pub-01#h1:0'"),
        ("supersedes_status", "UPDATE version_supersedes SET status = 'proposed' WHERE doc_id = 'pub-v26'"),
        ("embedding_deleted", "DELETE FROM embedding WHERE chunk_id = 'pub-01#h1:0'"),
    ]
    # 用显式 SAVEPOINT 独立验证每一项
    for label, sql in mutations:
        test_db.execute("SAVEPOINT sp_mut")
        test_db.execute(sql)
        changed = st.compute_index_digest(test_db, "BAAI/bge-m3", False)
        test_db.execute("ROLLBACK TO SAVEPOINT sp_mut")
        test_db.execute("RELEASE SAVEPOINT sp_mut")
        assert changed != base, f"修改 {label} 后公开索引摘要未变化"

    # 非公开文档的改动不应影响公开摘要（权限隔离）
    test_db.execute("SAVEPOINT sp_priv")
    test_db.execute("UPDATE chunk SET text = 'changed private text' WHERE chunk_id = 'priv-99#h1:0'")
    assert st.compute_index_digest(test_db, "BAAI/bge-m3", False) == base
    test_db.execute("ROLLBACK TO SAVEPOINT sp_priv")
    test_db.execute("RELEASE SAVEPOINT sp_priv")

    # 校验 docker-compose.yml 透传两项单轮环境变量且保持原默认
    compose_txt = (Path(__file__).resolve().parent.parent / "docker-compose.yml").read_text(encoding="utf-8")
    assert "SINGLE_TURN_INDEX_DIGEST: ${SINGLE_TURN_INDEX_DIGEST:-}" in compose_txt
    assert "SINGLE_TURN_STRICT_PROFILE: ${SINGLE_TURN_STRICT_PROFILE:-false}" in compose_txt


def test_review_group3_formal_c_never_degrades_to_bm25_and_reports_truthful_rewrite_status(test_db, monkeypatch, tmp_path):  # noqa: F811
    """组 3：正式 C（含严格演示路径）缺公开向量或模型不符时改写前即停、不退化 BM25；无密钥/改写超时绝不虚报 live_rewrite_used=true。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "embedder", lambda: fake_emb)
    monkeypatch.setattr(main, "_index", None)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    item = {
        "id": "c1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True,
        "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
        "answer_points": ["105"], "author": "t", "reviewed": True, "private": False,
    }
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(item)])

    # 1) 无密钥运行正式 C：严格入口在生成前直接拒绝（0 次请求、不生成结果文件）；
    #    非严格调用 run_formal_c_generation 时 0 次请求，live_rewrite_used=False、状态 no_key，且汇总标延迟无效
    with monkeypatch.context() as mp:
        mp.setattr(settings, "deepseek_api_key", "")
        cap_nk = _install_http_capture(monkeypatch, ['{"found": true, "answer": "x"}'])
        mp.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                 "--index-digest", meta["digest"][:16], "--yes"])
        with pytest.raises(SystemExit):
            ra.main()
        assert cap_nk == []
        assert not list((tmp_path / "pub").glob("answer-dev-single-turn-C*.json"))

        rows_nk = ra.run_formal_c_generation([dict(item)], private=False, strict_profile=False)
        assert cap_nk == []
        row_nk = rows_nk["c1"]
        assert row_nk["live_rewrite_used"] is False
        assert row_nk["live_rewrite_status"] == "no_key"
        assert row_nk["rewrite_digest"]["source"] == "none"
        _, sum_nk = ra.summarize_generation_only([dict(item)], rows_nk, use_rewrite=True, direct=False)
        assert sum_nk["n_generation_errors"] == 1
        assert sum_nk["latency_valid"] is False
        assert sum_nk["latency_mode"] == "generation_incomplete"
        assert sum_nk["latency_p50"] is None and sum_nk["latency_p95"] is None
        assert sum_nk["latency_mean"] is None and sum_nk["latency_no_rewrite_p95"] is None

    # 2) 改写超时回退（非 LLM 成功）：live_rewrite_used 必须为 False，状态为 failed，延迟标 rewrite_incomplete
    cap_to = _install_http_capture(monkeypatch, [
        httpx.ReadTimeout("rw timeout"),
        '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "105 euros [2]."}',
    ])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                      "--index-digest", meta["digest"][:16], "--tag", "rwto", "--yes"])
    ra.main()
    assert len(cap_to) == 2
    d_to = json.loads((tmp_path / "pub" / "answer-dev-single-turn-C-rwto.json").read_text(encoding="utf-8"))
    assert d_to["rows"]["c1"]["live_rewrite_used"] is False
    assert d_to["rows"]["c1"]["live_rewrite_status"] == "failed"
    assert d_to["summary"]["generation_config"]["cache"]["live_rewrite_used_for_retrieval"] is False
    assert d_to["summary"]["latency_mode"] == "rewrite_incomplete"

    # 3) 向量模型不符：正式 C 在改写前即停，0 次模型调用
    wrong_emb = _FakeEmbedder(name="wrong/embed")
    with monkeypatch.context() as mp:
        mp.setattr(ra, "get_embedder", lambda m: wrong_emb)
        cap_wm = _install_http_capture(monkeypatch, ['{"queries":[{"en":"x"}]}'])
        mp.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                 "--index-digest", meta["digest"][:16], "--yes"])
        with pytest.raises(SystemExit):
            ra.main()
        assert cap_wm == []

    # 4) 删除全部公开向量（仅留 priv-99 非公开向量）：正式 C 与严格演示 /ask、/ask/stream 均在改写前明确停止，0 次模型调用
    test_db.execute(
        "DELETE FROM embedding WHERE chunk_id IN ("
        "SELECT c.chunk_id FROM chunk c JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id WHERE v.access = 'public')"
    )
    test_db.commit()
    cap_nv = _install_http_capture(monkeypatch, ['{"queries":[{"en":"x"}]}'])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                      "--index-digest", meta["digest"][:16], "--yes"])
    with pytest.raises(SystemExit):
        ra.main()
    assert cap_nv == []

    with monkeypatch.context() as mp:
        mp.setattr(settings, "single_turn_strict_profile", True)
        mp.setattr(settings, "single_turn_index_digest", meta["digest"][:16])
        client = TestClient(main.app)
        assert client.get("/ask", params={"q": "What is the CVEC fee?", "engine": "graph"}).status_code == 503
        s_resp = client.get("/ask/stream", params={"q": "What is the CVEC fee?", "engine": "graph"})
        errs = [d for name, d in _parse_sse(s_resp.text) if name == "error"]
        assert len(errs) == 1 and errs[0]["code"] == "DirectUnavailableError"
        assert cap_nv == []


def test_review_group4_warm_rewrite_cache_consistent_across_sync_stream_eval_without_clearing_global(test_db, monkeypatch, tmp_path):  # noqa: F811
    """组 4：预先向进程改写缓存填入旧改写，连续不清理缓存执行 /ask、/ask/stream、正式 C，
    三入口均绕过旧缓存、发出现场改写并得到完全一致的改写/首答请求体 SHA256 与有序证据，且不清空全局改写缓存。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "embedder", lambda: fake_emb)
    monkeypatch.setattr(main, "_index", None)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    q = "What is the CVEC fee?"
    item = {
        "id": "w1", "split": "dev", "type": "fact", "lang": "en",
        "question": q, "answerable": True,
        "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
        "answer_points": ["105"], "author": "t", "reviewed": True, "private": False,
    }
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(item)])

    # 先预热一条旧改写进全局进程缓存 _LLM_VARIANTS_CACHE
    rw_mod.llm_variants.cache_clear()
    _install_http_capture(monkeypatch, ['{"queries": [{"en": "stale heading"}]}'])
    assert rw_mod.rewrite(q).variants == ["stale heading"]

    rw_new = '{"queries": [{"en": "current heading"}]}'
    c_ans = '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [2]."}'

    client = TestClient(main.app)
    # 1) /ask?engine=graph（不清缓存）
    cap_sync = _install_http_capture(monkeypatch, [rw_new, c_ans])
    d_sync = client.get("/ask", params={"q": q, "engine": "graph"}).json()
    assert len(cap_sync) == 2
    assert "current heading" in d_sync["rewrite"]["queries"] and "stale heading" not in d_sync["rewrite"]["queries"]

    # 2) /ask/stream?engine=graph（不清缓存）
    cap_stream = _install_http_capture(monkeypatch, [rw_new, c_ans])
    ev_stream = _parse_sse(client.get("/ask/stream", params={"q": q, "engine": "graph"}).text)
    d_stream = next(d for name, d in ev_stream if name == "done")
    assert len(cap_stream) == 2
    assert "current heading" in d_stream["rewrite"]["queries"] and "stale heading" not in d_stream["rewrite"]["queries"]

    # 3) 正式评测 --single-turn C（不清缓存）
    cap_eval = _install_http_capture(monkeypatch, [rw_new, c_ans])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                      "--index-digest", meta["digest"][:16], "--yes"])
    ra.main()
    assert len(cap_eval) == 2
    d_eval = json.loads((tmp_path / "pub" / "answer-dev-single-turn-C.json").read_text(encoding="utf-8"))

    # 三入口改写请求、首答请求 SHA256 与最终来源完全一致
    assert [c["sha256"] for c in cap_sync] == [c["sha256"] for c in cap_stream] == [c["sha256"] for c in cap_eval]
    assert d_sync["sources"] == d_stream["sources"] == d_eval["rows"]["w1"]["sources"]
    # 全局进程缓存未被清空或覆写（供普通非单轮入口继续使用）
    assert rw_mod.rewrite(q).variants == ["stale heading"]


def test_review_group5_global_settings_restored_after_conflict_error_and_normal_run(test_db, monkeypatch, tmp_path):  # noqa: F811
    """组 5：同进程连续执行参数冲突退出、运行时异常退出与正常完成后，settings.llm_preset 与 common.REWRITE_PROFILE 均完整恢复。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "qwen_api_key", "test-qwen-key")
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(common, "REWRITE_PROFILE", None)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    item = {
        "id": "g1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True,
        "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
        "answer_points": ["105"], "author": "t", "reviewed": True, "private": False,
    }
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(item)])

    # 1) 参数冲突退出（--llm dev --private）
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A", "--llm", "dev", "--private", "--yes"])
    with pytest.raises(SystemExit):
        ra.main()
    assert settings.llm_preset == "formal" and common.REWRITE_PROFILE is None

    # 2) 普通开发 --llm dev --rewrite-cache legacy 运行中异常退出
    with monkeypatch.context() as mp:
        mp.setattr(ra, "run_generation", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        mp.setattr(sys, "argv", ["run_answer", "dev", "--llm", "dev", "--rewrite-cache", "legacy", "--no-judge", "--yes"])
        with pytest.raises(RuntimeError, match="boom"):
            ra.main()
    assert settings.llm_preset == "formal" and common.REWRITE_PROFILE is None

    # 3) 普通开发 --llm dev --no-judge 正常完成后同样恢复 formal
    _install_http_capture(monkeypatch, ['{"found": true, "answer": "105 [1]."}'])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--engine", "direct", "--llm", "dev", "--no-judge", "--yes"])
    ra.main()
    assert settings.llm_preset == "formal" and common.REWRITE_PROFILE is None

    # 4) 紧接着同进程运行正式 --single-turn A 顺利通过（未被前序 dev 污染）
    cap_a = _install_http_capture(monkeypatch, ['{"found": true, "answer": "105 [1]."}'])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                      "--index-digest", meta["digest"][:16], "--yes"])
    ra.main()
    assert len(cap_a) == 1 and cap_a[0]["body"]["model"] == "deepseek-flash"
    assert settings.llm_preset == "formal" and common.REWRITE_PROFILE is None


# ---------- 8. 二审返修与发布前离线联调回归测试 ----------

def test_r2_group1_generation_failure_latency_invalidation_and_valid_controls(test_db, monkeypatch, tmp_path, capsys):  # noqa: F811
    """二审组 1（P0）：单题/混批生成失败（缺密钥、超时、格式重试最终失败）必须令批次 latency_valid=False 且清空全部延迟统计，
    保留逐题原始耗时/错误/调用/用量；正常无证据拒答、格式重试成功与全成功批次保持有效延迟，且终端与落盘一致。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))

    it_ok = {
        "id": "q1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True,
        "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
        "answer_points": ["105"], "author": "t", "reviewed": True, "private": False,
    }
    it_ok2 = {
        "id": "q2", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the dormitory rent?", "answerable": True,
        "evidence": [[{"doc_id": "pub-02", "quote": "420 euros"}]],
        "answer_points": ["420"], "author": "t", "reviewed": True, "private": False,
    }
    it_unans = {
        "id": "q_none", "split": "dev", "type": "unanswerable", "lang": "en",
        "question": "What is the moon shuttle schedule?", "answerable": False,
        "evidence": [], "answer_points": [], "author": "t", "reviewed": True, "private": False,
    }
    rw_ok = '{"queries": [{"en": "CVEC student contribution fee"}]}'
    a_ok = '{"found": true, "answer": "CVEC is 105 euros [1]."}'
    c_ok = '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [1]."}'
    c_ok_fb = '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [2]."}'
    c_refuse = '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": false, "answer": "Not found in the documents."}'

    # 1) 正式 A 缺密钥：在生成前明确拒绝（0 次调用、不写结果文件）
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(it_ok)])
    with monkeypatch.context() as mp:
        mp.setattr(settings, "deepseek_api_key", "")
        cap_nk = _install_http_capture(monkeypatch, [a_ok])
        mp.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                 "--index-digest", meta["digest"][:16], "--tag", "a-nokey", "--yes"])
        with pytest.raises(SystemExit):
            ra.main()
        assert cap_nk == []
        assert not (tmp_path / "pub" / "answer-dev-single-turn-A-a-nokey.json").exists()

        # 非严格 --engine direct --no-judge 缺密钥：落盘但延迟标无效且清空分位数，逐题原始耗时与错误保留
        mp.setattr(sys, "argv", ["run_answer", "dev", "--engine", "direct", "--no-judge", "--tag", "d-nokey", "--yes"])
        ra.main()
        d_nk = json.loads((tmp_path / "pub" / "answer-dev-direct-d-nokey-nojudge.json").read_text(encoding="utf-8"))
        assert d_nk["summary"]["n_generation_errors"] == 1
        assert d_nk["summary"]["latency_valid"] is False
        assert d_nk["summary"]["latency_mode"] == "generation_incomplete"
        for k in ("latency_p50", "latency_p95", "latency_mean", "latency_no_rewrite_p95"):
            assert d_nk["summary"][k] is None
        assert d_nk["rows"]["q1"]["error"] and "retrieve" in d_nk["rows"]["q1"]["latency"]

    # 2) 单题 A 生成超时：1 次调用，延迟无效且分位数清空，逐题耗时/错误/用量保留，终端与 JSON 一致
    cap_ato = _install_http_capture(monkeypatch, [httpx.ReadTimeout("a timeout")])
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                      "--index-digest", meta["digest"][:16], "--tag", "a-to", "--yes"])
    ra.main()
    out_ato = capsys.readouterr().out
    assert len(cap_ato) == 1
    d_ato = json.loads((tmp_path / "pub" / "answer-dev-single-turn-A-a-to.json").read_text(encoding="utf-8"))
    assert d_ato["summary"]["n_generation_errors"] == 1
    assert d_ato["summary"]["latency_valid"] is False
    assert d_ato["summary"]["latency_mode"] == "generation_incomplete"
    for k in ("latency_p50", "latency_p95", "latency_mean", "latency_no_rewrite_p95"):
        assert d_ato["summary"][k] is None
    assert d_ato["rows"]["q1"]["llm_calls"] == 1 and d_ato["rows"]["q1"]["error"]
    assert "retrieve" in d_ato["rows"]["q1"]["latency"] and "generate" in d_ato["rows"]["q1"]["latency"]
    assert d_ato["summary"]["cost"]["total"]["cost_complete"] is False
    assert d_ato["summary"]["audit_status"] == "needs_review"
    assert "latency_valid       False" in out_ato and "generation_incomplete" in out_ato
    assert "模型与用量复核：待核" in out_ato

    # 3) 单题 C 改写成功 + 生成超时：2 次调用，延迟无效且清空分位数，逐题 rewrite/retrieve/generate 均保留
    cap_cto = _install_http_capture(monkeypatch, [rw_ok, httpx.ReadTimeout("c gen timeout")])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                      "--index-digest", meta["digest"][:16], "--tag", "c-to", "--yes"])
    ra.main()
    assert len(cap_cto) == 2
    d_cto = json.loads((tmp_path / "pub" / "answer-dev-single-turn-C-c-to.json").read_text(encoding="utf-8"))
    assert d_cto["summary"]["n_generation_errors"] == 1
    assert d_cto["summary"]["latency_valid"] is False
    assert d_cto["summary"]["latency_mode"] == "generation_incomplete"
    for k in ("latency_p50", "latency_p95", "latency_mean", "latency_no_rewrite_p95"):
        assert d_cto["summary"][k] is None
    assert "rewrite" in d_cto["rows"]["q1"]["latency"] and len(d_cto["rows"]["q1"]["usage_rewrite"]) == 1
    assert len(d_cto["rows"]["q1"]["usage_answer"]) == 1

    # 4) 混批（1 成功 + 1 失败）：A 与 C 均不得发布完整批次延迟，两条逐题原始数据完整保留
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(it_ok), dict(it_ok2)])
    _install_http_capture(monkeypatch, [a_ok, httpx.ReadTimeout("mix a fail")])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                      "--index-digest", meta["digest"][:16], "--tag", "a-mix", "--yes"])
    ra.main()
    d_amix = json.loads((tmp_path / "pub" / "answer-dev-single-turn-A-a-mix.json").read_text(encoding="utf-8"))
    assert d_amix["summary"]["n_found"] == 1 and d_amix["summary"]["n_generation_errors"] == 1
    assert d_amix["summary"]["latency_valid"] is False
    for k in ("latency_p50", "latency_p95", "latency_mean", "latency_no_rewrite_p95"):
        assert d_amix["summary"][k] is None
    assert d_amix["rows"]["q1"]["found"] is True and "generate" in d_amix["rows"]["q1"]["latency"]
    assert d_amix["rows"]["q2"]["error"] and "generate" in d_amix["rows"]["q2"]["latency"]

    # 5) C 改写超时回退（生成仍成功）：不标 generation_error，但 latency_mode=rewrite_incomplete 且 latency_valid=False
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(it_ok)])
    _install_http_capture(monkeypatch, [httpx.ReadTimeout("rw fail"), c_ok_fb])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                      "--index-digest", meta["digest"][:16], "--tag", "c-rwfb", "--yes"])
    ra.main()
    d_rwfb = json.loads((tmp_path / "pub" / "answer-dev-single-turn-C-c-rwfb.json").read_text(encoding="utf-8"))
    assert d_rwfb["summary"]["n_generation_errors"] == 0 and d_rwfb["summary"]["n_found"] == 1
    assert d_rwfb["summary"]["latency_mode"] == "rewrite_incomplete"
    assert d_rwfb["summary"]["latency_valid"] is False
    for k in ("latency_p50", "latency_p95", "latency_mean", "latency_no_rewrite_p95"):
        assert d_rwfb["summary"][k] is None

    # 6) 格式重试成功（第 1 次坏 JSON -> 第 2 次成功）：仍为有效样本，latency_valid=True，2 次均计调用与用量
    _install_http_capture(monkeypatch, ["not valid json", a_ok])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                      "--index-digest", meta["digest"][:16], "--tag", "a-retry-ok", "--yes"])
    ra.main()
    d_rok = json.loads((tmp_path / "pub" / "answer-dev-single-turn-A-a-retry-ok.json").read_text(encoding="utf-8"))
    assert d_rok["summary"]["n_generation_errors"] == 0 and d_rok["summary"]["n_found"] == 1
    assert d_rok["summary"]["latency_valid"] is True and d_rok["summary"]["latency_p50"] is not None
    assert d_rok["rows"]["q1"]["llm_calls"] == 2 and len(d_rok["rows"]["q1"]["usage_answer"]) == 2

    # 7) 格式重试最终失败（两次坏 JSON）：generation_error=1，latency_valid=False，分位数为 None
    _install_http_capture(monkeypatch, ["bad json 1", "bad json 2"])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                      "--index-digest", meta["digest"][:16], "--tag", "a-retry-fail", "--yes"])
    ra.main()
    d_rf = json.loads((tmp_path / "pub" / "answer-dev-single-turn-A-a-retry-fail.json").read_text(encoding="utf-8"))
    assert d_rf["summary"]["n_generation_errors"] == 1 and d_rf["summary"]["latency_valid"] is False
    for k in ("latency_p50", "latency_p95", "latency_mean", "latency_no_rewrite_p95"):
        assert d_rf["summary"][k] is None
    assert d_rf["rows"]["q1"]["llm_calls"] == 2 and len(d_rf["rows"]["q1"]["usage_answer"]) == 2

    # 8) 正常无证据拒答（found=False, error=None）：与失败分开，latency_valid=True 且 n_refused=1
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(it_unans)])
    _install_http_capture(monkeypatch, ['{"found": false, "answer": "资料中未提及月球班车时刻表。"}'])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                      "--index-digest", meta["digest"][:16], "--tag", "a-refuse", "--yes"])
    ra.main()
    d_ref = json.loads((tmp_path / "pub" / "answer-dev-single-turn-A-a-refuse.json").read_text(encoding="utf-8"))
    assert d_ref["summary"]["n_generation_errors"] == 0 and d_ref["summary"]["n_refused"] == 1
    assert d_ref["summary"]["refusal_rate"] == 1.0
    assert d_ref["summary"]["latency_valid"] is True and d_ref["summary"]["latency_p50"] is not None

    # 9) 全成功对照（2 题 A + 2 题 C）：latency_valid=True、audit_status=ok，终端与结果文件完全一致
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(it_ok), dict(it_unans)])
    _install_http_capture(monkeypatch, [rw_ok, c_ok, rw_ok, c_refuse])
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                      "--index-digest", meta["digest"][:16], "--tag", "c-full-ok", "--yes"])
    ra.main()
    out_cok = capsys.readouterr().out
    d_cok = json.loads((tmp_path / "pub" / "answer-dev-single-turn-C-c-full-ok.json").read_text(encoding="utf-8"))
    assert d_cok["summary"]["n_generation_errors"] == 0
    assert d_cok["summary"]["n_found"] == 1 and d_cok["summary"]["n_refused"] == 1
    assert d_cok["summary"]["latency_valid"] is True and d_cok["summary"]["latency_mode"] == "live_rewrite_end_to_end"
    assert d_cok["summary"]["latency_p50"] is not None and d_cok["summary"]["latency_p95"] is not None
    assert d_cok["summary"]["audit_status"] == "ok"
    assert "latency_valid       True" in out_cok and "模型与用量复核：通过" in out_cok


def test_r2_group2_strict_flags_rejected_on_legacy_and_judge_only_and_process_recovers(test_db, monkeypatch, tmp_path):  # noqa: F811
    """二审组 2（P1）：未传 --single-turn 的默认引擎、显式旧引擎（graph/legacy/agent）及 --judge-only 附加
    --strict-profile 或 --index-digest 时，必须在读题、读缓存和发请求前明确拒绝并提示正确入口，不污染全局配置。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "qwen_api_key", "test-qwen-key")
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(common, "REWRITE_PROFILE", None)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))

    touched = []
    monkeypatch.setattr(ra, "load", lambda *a, **kw: touched.append("load") or [])
    monkeypatch.setattr(ra, "load_cache", lambda *a, **kw: touched.append("load_cache") or {})
    cap = _install_http_capture(monkeypatch, ['{"queries":[{"en":"x"}]}', '{"found":true,"answer":"x [1]."}'])

    bad_invocations = [
        # Codex 二审精确反例
        ["run_answer", "dev", "--engine", "graph", "--no-judge", "--llm", "dev", "--yes", "--strict-profile"],
        ["run_answer", "dev", "--engine", "graph", "--no-judge", "--llm", "dev", "--yes", "--index-digest", "bogus"],
        ["run_answer", "dev", "--engine", "graph", "--no-judge", "--llm", "dev", "--yes", "--index-digest", meta["digest"][:16]],
        # 默认引擎（未传 --engine）
        ["run_answer", "dev", "--no-judge", "--llm", "dev", "--yes", "--strict-profile"],
        ["run_answer", "dev", "--no-judge", "--llm", "dev", "--yes", "--index-digest", meta["digest"][:16]],
        # 显式旧引擎 legacy / agent
        ["run_answer", "dev", "--engine", "legacy", "--no-judge", "--yes", "--strict-profile"],
        ["run_answer", "dev", "--engine", "agent", "--no-judge", "--yes", "--index-digest", meta["digest"][:16]],
        # --judge-only（即使默认引擎为 direct 也不能带生成索引校验参数）
        ["run_answer", "dev", "--judge-only", "--yes", "--strict-profile"],
        ["run_answer", "dev", "--judge-only", "--yes", "--index-digest", meta["digest"][:16]],
    ]
    for argv in bad_invocations:
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc_info:
            ra.main()
        msg = str(exc_info.value)
        assert "--single-turn" in msg or "--judge-only" in msg, f"错误提示缺少入口指引：{msg}"
        assert touched == [], f"{argv} 不应在拒绝前读取题集或缓存：{touched}"
        assert cap == [], f"{argv} 不应发出任何模型请求"
        assert settings.llm_preset == "formal" and common.REWRITE_PROFILE is None

    # 即使 AGENT_ENGINE=direct，--judge-only 附带 --index-digest 仍拒绝
    with monkeypatch.context() as mp:
        mp.setattr(settings, "agent_engine", "direct")
        mp.setattr(sys, "argv", ["run_answer", "dev", "--judge-only", "--yes", "--index-digest", meta["digest"][:16]])
        with pytest.raises(SystemExit):
            ra.main()
        assert touched == [] and cap == []

    # 失败后同进程继续执行：1) 普通开发旧 graph 命令仍保持兼容（不自动变为正式 C）；2) 正式 A 正常通过
    item = {
        "id": "r2g2", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True,
        "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
        "answer_points": ["105"], "author": "t", "reviewed": True, "private": False,
    }
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(item)])
    monkeypatch.setattr(ra, "load_cache", lambda priv: {})
    monkeypatch.setattr(ra, "save_cache", lambda cache, priv: None)
    monkeypatch.setattr(runopts, "LLM_CACHE_DIR", tmp_path / "llm_cache")
    cap_dev = _install_http_capture(monkeypatch, [
        '{"queries": [{"en": "CVEC fee"}]}',
        '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "105 euros [1]."}',
    ])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--engine", "graph", "--llm", "dev", "--no-judge", "--yes"])
    ra.main()
    assert len(cap_dev) == 2 and all(c["body"]["model"] == "qwen3.7-flash" for c in cap_dev)
    assert settings.llm_preset == "formal" and common.REWRITE_PROFILE is None

    cap_formal = _install_http_capture(monkeypatch, ['{"found": true, "answer": "105 euros [1]."}'])
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                      "--index-digest", meta["digest"][:16], "--yes"])
    ra.main()
    assert len(cap_formal) == 1 and cap_formal[0]["body"]["model"] == "deepseek-flash"
    assert settings.llm_preset == "formal"


def test_r2_group3_model_return_audit_and_independent_cost_recalculation(test_db, monkeypatch, tmp_path):  # noqa: F811
    """二审组 3a：核查异名模型、别名模型、缺失返回名、未知用量、零用量、改写/首答/补检再答/格式重试/超时/异常，
    确认不擅自判答案错误或认可别名，且独立按 evals/pricing.json 逐条复算请求数与已知费用完全一致。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    # 固定非高峰时段，保证独立复算单价确定
    monkeypatch.setattr(llm, "is_peak", lambda provider, now=None: False)

    items = [
        {"id": "m_other", "split": "dev", "type": "fact", "lang": "en", "question": "What is the CVEC fee?",
         "answerable": True, "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
         "answer_points": ["105"], "author": "t", "reviewed": True, "private": False},
        {"id": "m_alias", "split": "dev", "type": "fact", "lang": "en", "question": "What is the CVEC fee?",
         "answerable": True, "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
         "answer_points": ["105"], "author": "t", "reviewed": True, "private": False},
        {"id": "m_nousage", "split": "dev", "type": "fact", "lang": "en", "question": "What is the CVEC fee?",
         "answerable": True, "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
         "answer_points": ["105"], "author": "t", "reviewed": True, "private": False},
        {"id": "m_nomodel", "split": "dev", "type": "fact", "lang": "en", "question": "What is the CVEC fee?",
         "answerable": True, "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
         "answer_points": ["105"], "author": "t", "reviewed": True, "private": False},
        {"id": "m_zero", "split": "dev", "type": "fact", "lang": "en", "question": "What is the CVEC fee?",
         "answerable": True, "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
         "answer_points": ["105"], "author": "t", "reviewed": True, "private": False},
    ]
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(i) for i in items])

    ok_content = '{"found": true, "answer": "CVEC is 105 euros [1]."}'
    responses = [
        # m_other: 异名模型（仍记成功，但标待核 model_mismatch）
        {"model": "unexpected-model", "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 400, "completion_tokens": 200},
         "choices": [{"finish_reason": "stop", "message": {"content": ok_content}}]},
        # m_alias: 同族别名（不擅自认可别名，同样标待核 model_mismatch）
        {"model": "deepseek-v4-flash", "usage": {"prompt_tokens": 800, "prompt_cache_hit_tokens": 0, "completion_tokens": 100},
         "choices": [{"finish_reason": "stop", "message": {"content": ok_content}}]},
        # m_nousage: 缺 usage（仍记成功，cost_complete=False 且标待核 unknown_usage）
        {"model": "deepseek-flash",
         "choices": [{"finish_reason": "stop", "message": {"content": ok_content}}]},
        # m_nomodel: 缺返回模型名（仍记成功，标待核 missing_served_model）
        {"usage": {"prompt_tokens": 500, "prompt_cache_hit_tokens": 100, "completion_tokens": 50},
         "choices": [{"finish_reason": "stop", "message": {"content": ok_content}}]},
        # m_zero: 明确返回 0 token 用量（与未知用量区分，audit 为 ok）
        {"model": "deepseek-flash", "usage": {"prompt_tokens": 0, "prompt_cache_hit_tokens": 0, "completion_tokens": 0},
         "choices": [{"finish_reason": "stop", "message": {"content": ok_content}}]},
    ]
    cap_a = _install_http_capture(monkeypatch, responses)
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "A",
                                      "--index-digest", meta["digest"][:16], "--tag", "audit-a", "--yes"])
    ra.main()
    assert len(cap_a) == 5
    d_a = json.loads((tmp_path / "pub" / "answer-dev-single-turn-A-audit-a.json").read_text(encoding="utf-8"))
    s_a = d_a["summary"]

    # 不擅自将任何一题判生成错误
    assert s_a["n_generation_errors"] == 0 and s_a["n_found"] == 5
    assert s_a["audit_status"] == "needs_review"
    aud = s_a["model_usage_audit"]
    assert aud["needs_review"] is True
    assert aud["total_real_calls"] == 5
    assert aud["model_mismatch_calls"] == 2
    assert aud["missing_served_model_calls"] == 1
    assert aud["unknown_usage_calls"] == 1
    assert aud["affected_item_ids"] == ["m_other", "m_alias", "m_nousage", "m_nomodel"]
    assert d_a["rows"]["m_other"]["audit"]["model_mismatch_calls"] == 1
    assert d_a["rows"]["m_alias"]["audit"]["model_mismatch_calls"] == 1
    assert d_a["rows"]["m_nousage"]["audit"]["unknown_usage_calls"] == 1
    assert d_a["rows"]["m_nomodel"]["audit"]["missing_served_model_calls"] == 1
    assert d_a["rows"]["m_zero"]["audit"]["needs_review"] is False

    # 覆盖 C 多阶段（改写 + 首答 partial 补检再答 + 格式重试 + 超时 + 中途 ConnectError）并独立复算费用
    c_items = [
        {"id": "c_supp", "split": "dev", "type": "fact", "lang": "en", "question": "What is the CVEC fee?",
         "answerable": True, "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
         "answer_points": ["105"], "author": "t", "reviewed": True, "private": False},
        {"id": "c_err", "split": "dev", "type": "fact", "lang": "en", "question": "What is the dormitory rent?",
         "answerable": True, "evidence": [[{"doc_id": "pub-02", "quote": "420 euros"}]],
         "answer_points": ["420"], "author": "t", "reviewed": True, "private": False},
    ]
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(i) for i in c_items])
    c_resps = [
        # c_supp 改写（正常）
        {"model": "deepseek-flash", "usage": {"prompt_tokens": 500, "prompt_cache_hit_tokens": 200, "completion_tokens": 100},
         "choices": [{"finish_reason": "stop", "message": {"content": '{"queries": [{"en": "CVEC fee"}]}'}}]},
        # c_supp 首答：格式错一次（仍返回用量）-> 重试返回 partial 触发补检
        {"model": "deepseek-flash", "usage": {"prompt_tokens": 1200, "prompt_cache_hit_tokens": 300, "completion_tokens": 60},
         "choices": [{"finish_reason": "stop", "message": {"content": "BROKEN JSON"}}]},
        {"model": "deepseek-flash", "usage": {"prompt_tokens": 1200, "prompt_cache_hit_tokens": 300, "completion_tokens": 150},
         "choices": [{"finish_reason": "stop", "message": {"content": '{"sufficiency":"partial","missing":["campus"],"missing_core":false,"missing_queries":["dormitory rent"],"found":true,"answer":"CVEC is 105 euros [1]."}'}}]},
        # c_supp 补检后再答（返回异名模型）
        {"model": "deepseek-flash-shadow", "usage": {"prompt_tokens": 2000, "prompt_cache_hit_tokens": 500, "completion_tokens": 250},
         "choices": [{"finish_reason": "stop", "message": {"content": '{"sufficiency":"full","missing":[],"missing_core":false,"missing_queries":[],"found":true,"answer":"CVEC is 105 euros [1]."}'}}]},
        # c_err 改写成功 + 首答 ConnectError 中途异常（无用量、无返回模型名）
        {"model": "deepseek-flash", "usage": {"prompt_tokens": 400, "prompt_cache_hit_tokens": 100, "completion_tokens": 80},
         "choices": [{"finish_reason": "stop", "message": {"content": '{"queries": [{"en": "dormitory rent"}]}'}}]},
        httpx.ConnectError("simulated mid-run disconnect"),
    ]
    cap_c = _install_http_capture(monkeypatch, c_resps)
    monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", "C",
                                      "--index-digest", meta["digest"][:16], "--tag", "audit-c", "--yes"])
    ra.main()
    assert len(cap_c) == 6
    d_c = json.loads((tmp_path / "pub" / "answer-dev-single-turn-C-audit-c.json").read_text(encoding="utf-8"))

    # 独立直接读取 evals/pricing.json 逐条复算，核对 cost.report 与实际流水一致
    pricing = json.loads((Path(__file__).resolve().parent.parent / "evals" / "pricing.json").read_text(encoding="utf-8"))
    off = pricing["deepseek"]["models"]["deepseek-flash"]["offpeak"]
    calc = lambda p, h, o: (h * off["hit"] + (p - h) * off["miss"] + o * off["output"]) / 1e6

    exp_rw_cost = round(calc(500, 200, 100) + calc(400, 100, 80), 4)
    exp_ans_cost = round(calc(1200, 300, 60) + calc(1200, 300, 150) + calc(2000, 500, 250), 4)
    exp_tot_cost = round(exp_rw_cost + exp_ans_cost, 4)

    rep_c = d_c["summary"]["cost"]
    assert rep_c["rewrite"]["calls"] == 2 and rep_c["rewrite"]["known_usage_calls"] == 2
    assert rep_c["rewrite"]["known_cost"] == exp_rw_cost and rep_c["rewrite"]["cost_complete"] is True
    assert rep_c["answer"]["calls"] == 4 and rep_c["answer"]["known_usage_calls"] == 3
    assert rep_c["answer"]["unknown_usage_calls"] == 1 and rep_c["answer"]["failed"] == 2
    assert rep_c["answer"]["known_cost"] == exp_ans_cost and rep_c["answer"]["cost_complete"] is False
    assert rep_c["total"]["calls"] == 6 and rep_c["total"]["unknown_usage_calls"] == 1
    assert rep_c["total"]["known_cost"] == exp_tot_cost and rep_c["total"]["cost_complete"] is False
    # 核查审计同时检出 c_supp 的返回模型不一致与 c_err 的返回名缺失/用量未知
    aud_c = d_c["summary"]["model_usage_audit"]
    assert aud_c["needs_review"] is True
    assert aud_c["model_mismatch_calls"] == 1
    assert aud_c["missing_served_model_calls"] == 1
    assert aud_c["unknown_usage_calls"] == 1
    assert aud_c["affected_item_ids"] == ["c_supp", "c_err"]


def test_r2_group3_synthetic_budget_stop_drill_and_completed_preservation(test_db, monkeypatch, tmp_path):  # noqa: F811
    """二审组 3b / 三审收尾（仅测试内演练，不新增生产调度）：
    在模拟发送边界逐次检查请求次数、金额预留与未知用量熔断，覆盖同题格式重试与 C 改写后生成，
    保留此前已完成记录、本题已发请求与停止原因（未完成题不计入完成），并核对既有 --budget/--yes 边界。"""
    meta = _seed_synthetic_public_db(test_db)
    fake_emb = _FakeEmbedder()
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(llm, "is_peak", lambda provider, now=None: False)

    questions = [
        ("b1", "What is the CVEC fee?"),
        ("b2", "What is the dormitory rent?"),
        ("b3", "What is the printing fee?"),
        ("b4", "What is the library hours?"),
    ]
    cfg = st.direct_single_turn_config(
        k=6, include_private=False, expected_index_digest=meta["digest"][:16], strict_profile=True
    )

    def run_drill(*, max_calls: int | None, max_cost: float | None, reserve_per_call: float,
                  stop_on_unknown: bool, responses: list, mode: str = "A", index=None):
        """离线演练用按请求预算守卫：在每次实际模拟 HTTP 发送前校验次数、金额预留与未知用量状态。

        覆盖单题多调用（同题格式重试、C 改写后生成/补检）：
        - 任意一次模拟请求发送前若触及上限或此前已收到未知用量，立即抛 _BudgetStopError 阻断发送；
        - 已完成题目增量落盘到 JSONL 并记入 completed；
        - 因停发或异常未完成的当前题不记入 completed / saved_lines，另在 stopped_item 保留已发请求与停止原因；
        - 使用独立于 collect() 的 transport 计数器 actual_sent 校验真实发送次数。
        """
        class _BudgetStopError(RuntimeError):
            pass

        cap = _install_http_capture(monkeypatch, responses)
        raw_post = llm.httpx.post
        ledger = tmp_path / f"ledger-{mode}-{max_calls}-{max_cost}-{stop_on_unknown}.jsonl"
        ledger.unlink(missing_ok=True)
        spent = 0.0
        unknown_reserved = 0.0
        calls_used = 0
        actual_sent = 0
        unknown_hit = False
        completed: dict[str, dict] = {}
        stopped_item: dict | None = None
        stop_reason: str | None = None
        current_iid = ""
        current_item_sent: list[dict] = []

        def guarded_post(url, headers=None, json=None, timeout=None):  # noqa: A002
            nonlocal spent, unknown_reserved, calls_used, actual_sent, unknown_hit, stop_reason
            if stop_on_unknown and unknown_hit:
                stop_reason = stop_reason or f"unknown_usage_at:{current_iid}"
                raise _BudgetStopError(stop_reason)
            if max_calls is not None and calls_used + 1 > max_calls:
                stop_reason = f"max_calls_reached:{calls_used}/{max_calls}"
                raise _BudgetStopError(stop_reason)
            if max_cost is not None and (spent + unknown_reserved + reserve_per_call) > max_cost + 1e-12:
                stop_reason = (
                    f"max_cost_reserve_exceeded:{spent + unknown_reserved:.6f}"
                    f"+{reserve_per_call:.6f}>{max_cost:.6f}"
                )
                raise _BudgetStopError(stop_reason)

            actual_sent += 1
            calls_used += 1
            req_model = (json or {}).get("model") or "deepseek-flash"
            provider = "qwen" if "qianwenaiapi" in str(url) else "deepseek"
            peak = llm.is_peak(provider)
            try:
                resp_obj = raw_post(url, headers=headers, json=json, timeout=timeout)
            except Exception as exc:
                unknown_reserved += reserve_per_call
                unknown_hit = True
                current_item_sent.append({
                    "request_model": req_model,
                    "usage_known": False,
                    "error": type(exc).__name__,
                })
                if stop_on_unknown and not stop_reason:
                    stop_reason = f"unknown_usage_at:{current_iid}"
                raise

            body = resp_obj.json()
            entry = {"provider": provider, "request_model": req_model, "peak": peak} | llm.usage_entry(body, 0.0)
            known = cost.has_known_usage(entry)
            if known:
                call_cost = cost.raw_cost(entry)
                spent += call_cost
            else:
                call_cost = 0.0
                unknown_reserved += reserve_per_call
                unknown_hit = True
                if stop_on_unknown and not stop_reason:
                    stop_reason = f"unknown_usage_at:{current_iid}"
            current_item_sent.append({
                "request_model": req_model,
                "served_model": entry.get("model"),
                "usage_known": known,
                "cost": call_cost,
            })
            return resp_obj

        monkeypatch.setattr(llm.httpx, "post", guarded_post)

        for iid, q in questions:
            if stop_on_unknown and unknown_hit:
                stop_reason = stop_reason or f"unknown_usage_at:{iid}"
                break
            if max_calls is not None and calls_used + 1 > max_calls:
                stop_reason = f"max_calls_reached:{calls_used}/{max_calls}"
                break
            if max_cost is not None and (spent + unknown_reserved + reserve_per_call) > max_cost + 1e-12:
                stop_reason = (
                    f"max_cost_reserve_exceeded:{spent + unknown_reserved:.6f}"
                    f"+{reserve_per_call:.6f}>{max_cost:.6f}"
                )
                break

            current_iid = iid
            current_item_sent = []
            try:
                if mode == "C":
                    from app.agent.run import AskOptions, answer_question
                    from app.retrieval.rewrite import rewrite_uncached

                    with llm.bypass_cache(), llm.collect() as all_calls:
                        live_rw = rewrite_uncached(q, use_llm=True, private=False)
                        opts_c = AskOptions(
                            k=cfg.k,
                            include_private=False,
                            has_vectors=True,
                            mode="hybrid",
                            use_rewrite=True,
                            dedupe=True,
                            versions=False,
                            as_of=cfg.as_of,
                            v1=True,
                            v23=True,
                            retry="all",
                            short_retry=True,
                            engine="graph",
                            condition_align=False,
                            function_calling=False,
                        )
                        r = answer_question(
                            test_db, index, lambda: fake_emb, settings.embedding_model, q, opts_c, rw=live_rw
                        )
                else:
                    with llm.bypass_cache(), llm.collect() as all_calls:
                        r = st.answer_direct(test_db, lambda: fake_emb, settings.embedding_model, q, cfg, has_vectors=True)
            except _BudgetStopError:
                stopped_item = {
                    "id": iid,
                    "completed": False,
                    "stop_reason": stop_reason,
                    "sent_calls": list(current_item_sent),
                }
                break

            real = [c for c in all_calls if not c.get("cached")]
            if r.answer.error:
                stopped_item = {
                    "id": iid,
                    "completed": False,
                    "error": r.answer.error,
                    "stop_reason": stop_reason,
                    "sent_calls": list(current_item_sent),
                }
                if stop_on_unknown and unknown_hit:
                    stop_reason = stop_reason or f"unknown_usage_at:{iid}"
                    stopped_item["stop_reason"] = stop_reason
                    break
                continue

            rec = {
                "id": iid,
                "found": r.answer.found,
                "error": r.answer.error,
                "calls": real,
                "usage_unknown": any(not cost.has_known_usage(c) for c in real),
            }
            completed[iid] = rec
            with ledger.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if stop_on_unknown and unknown_hit:
                stop_reason = stop_reason or f"unknown_usage_at:{iid}"
                break

        saved_lines = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
        assert actual_sent == len(cap) == calls_used
        return {
            "stop_reason": stop_reason,
            "sent": actual_sent,
            "actual_sent": actual_sent,
            "captured": len(cap),
            "completed": completed,
            "stopped_item": stopped_item,
            "saved_lines": saved_lines,
            "spent": round(spent, 6),
            "unknown_reserved": round(unknown_reserved, 6),
        }

    def mk_resp(content: str, *, usage: bool = True) -> dict:
        d: dict = {
            "model": "deepseek-flash",
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        }
        if usage:
            d["usage"] = {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 0, "completion_tokens": 100}
        return d

    # 单次 offpeak 费用 = (1000*1.0 + 100*4.0) / 1e6 = 0.0014 元
    ok_a = mk_resp('{"found": true, "answer": "OK [1]."}', usage=True)
    ok_a_nousage = mk_resp('{"found": true, "answer": "OK [1]."}', usage=False)
    broken_with_usage = mk_resp("broken json", usage=True)
    broken_no_usage = mk_resp("broken json", usage=False)
    rw_c = mk_resp('{"queries": [{"en": "CVEC student fee"}]}', usage=True)
    rw_c_nousage = mk_resp('{"queries": [{"en": "CVEC student fee"}]}', usage=False)
    ok_c = mk_resp(
        '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], '
        '"found": true, "answer": "CVEC is 105 euros [1]."}',
        usage=True,
    )

    # 1) 跨题基础演练：请求数硬上限 = 2 -> 完成 b1、b2 后停发，b3/b4 零外发
    d_calls = run_drill(max_calls=2, max_cost=None, reserve_per_call=0.0, stop_on_unknown=True,
                        responses=[ok_a, ok_a, ok_a, ok_a])
    assert d_calls["stop_reason"] == "max_calls_reached:2/2"
    assert d_calls["sent"] == d_calls["actual_sent"] == 2
    assert [x["id"] for x in d_calls["saved_lines"]] == ["b1", "b2"] and d_calls["stopped_item"] is None

    # 2) 跨题基础演练：金额预留上限 = 0.0030 元（单次预留 0.0015、单次实花 0.0014）-> 2 次后停发零超支
    d_cost = run_drill(max_calls=None, max_cost=0.0030, reserve_per_call=0.0015, stop_on_unknown=True,
                       responses=[ok_a, ok_a, ok_a, ok_a])
    assert d_cost["stop_reason"] and d_cost["stop_reason"].startswith("max_cost_reserve_exceeded")
    assert d_cost["sent"] == 2 and d_cost["spent"] == pytest.approx(0.0028) and d_cost["spent"] <= 0.0030
    assert [x["id"] for x in d_cost["saved_lines"]] == ["b1", "b2"]

    # 3) 跨题基础演练：b2 正常作答但缺 usage -> b1、b2 落盘后立即停发，b3/b4 零外发
    d_unk = run_drill(max_calls=10, max_cost=1.0, reserve_per_call=0.0050, stop_on_unknown=True,
                      responses=[ok_a, ok_a_nousage, ok_a, ok_a])
    assert d_unk["stop_reason"] == "unknown_usage_at:b2"
    assert d_unk["sent"] == 2 and d_unk["unknown_reserved"] == pytest.approx(0.0050)
    assert [x["id"] for x in d_unk["saved_lines"]] == ["b1", "b2"]

    # 4) 三审反例 1（同题格式重试-请求次数超限）：max_calls=1 且首次返回坏 JSON -> 第 2 次重试被发送前阻断，仅发 1 次，b1 不计入完成
    d_retry_cnt = run_drill(max_calls=1, max_cost=None, reserve_per_call=0.0015, stop_on_unknown=True,
                            responses=[broken_with_usage, ok_a])
    assert d_retry_cnt["sent"] == d_retry_cnt["actual_sent"] == 1
    assert d_retry_cnt["spent"] == pytest.approx(0.0014)
    assert d_retry_cnt["stop_reason"] == "max_calls_reached:1/1"
    assert d_retry_cnt["completed"] == {} and d_retry_cnt["saved_lines"] == []
    assert d_retry_cnt["stopped_item"]["id"] == "b1" and len(d_retry_cnt["stopped_item"]["sent_calls"]) == 1

    # 5) 三审反例 2（同题格式重试-金额超限）：max_cost=0.0015、reserve=0.0015 且首次坏 JSON -> 0.0014+0.0015>0.0015 阻断重试，仅发 1 次
    d_retry_money = run_drill(max_calls=None, max_cost=0.0015, reserve_per_call=0.0015, stop_on_unknown=True,
                              responses=[broken_with_usage, ok_a])
    assert d_retry_money["sent"] == d_retry_money["actual_sent"] == 1
    assert d_retry_money["spent"] == pytest.approx(0.0014) and d_retry_money["spent"] <= 0.0015
    assert d_retry_money["stop_reason"] and d_retry_money["stop_reason"].startswith("max_cost_reserve_exceeded")
    assert d_retry_money["completed"] == {} and d_retry_money["stopped_item"]["id"] == "b1"

    # 6) 三审反例 3（同题格式重试-首次缺 usage）：首次坏 JSON 且缺 usage -> 立即阻断第 2 次重试，仅发 1 次，b1 不计入完成
    d_retry_unk = run_drill(max_calls=10, max_cost=1.0, reserve_per_call=0.0015, stop_on_unknown=True,
                            responses=[broken_no_usage, ok_a])
    assert d_retry_unk["sent"] == d_retry_unk["actual_sent"] == 1
    assert d_retry_unk["spent"] == 0.0 and d_retry_unk["unknown_reserved"] == pytest.approx(0.0015)
    assert d_retry_unk["stop_reason"] == "unknown_usage_at:b1"
    assert d_retry_unk["completed"] == {} and d_retry_unk["stopped_item"]["id"] == "b1"

    # 7) 正例对照（额度充足时保留原始格式重试策略，且前序已完成题不受后续停发影响）：
    #    max_calls=3、max_cost=0.0045：b1（坏 JSON + 重试成功 = 2 次，完成落盘）；b2（首次坏 JSON = 第 3 次，重试被阻断 -> b1 仍完整保留，b2 不计完成）
    d_retry_ok = run_drill(max_calls=3, max_cost=0.0045, reserve_per_call=0.0015, stop_on_unknown=True,
                           responses=[broken_with_usage, ok_a, broken_with_usage, ok_a])
    assert d_retry_ok["sent"] == d_retry_ok["actual_sent"] == 3
    assert d_retry_ok["spent"] == pytest.approx(0.0042)
    assert [x["id"] for x in d_retry_ok["saved_lines"]] == ["b1"]
    assert d_retry_ok["completed"]["b1"]["found"] is True and len(d_retry_ok["completed"]["b1"]["calls"]) == 2
    assert "b2" not in d_retry_ok["completed"]
    assert d_retry_ok["stopped_item"]["id"] == "b2" and d_retry_ok["stop_reason"] == "max_calls_reached:3/3"

    # 8) C 跨阶段用例（改写 -> 生成）：分别验证次数、金额预留、改写缺 usage 均在生成发送前阻断，以及额度充足时正常完成
    idx = bm25_mod.build_index(test_db, include_private=False)

    d_c_cnt = run_drill(max_calls=1, max_cost=None, reserve_per_call=0.0015, stop_on_unknown=True,
                        responses=[rw_c, ok_c], mode="C", index=idx)
    assert d_c_cnt["sent"] == d_c_cnt["actual_sent"] == 1
    assert d_c_cnt["stop_reason"] == "max_calls_reached:1/1"
    assert d_c_cnt["completed"] == {} and d_c_cnt["stopped_item"]["id"] == "b1"
    assert len(d_c_cnt["stopped_item"]["sent_calls"]) == 1

    d_c_money = run_drill(max_calls=None, max_cost=0.0015, reserve_per_call=0.0015, stop_on_unknown=True,
                          responses=[rw_c, ok_c], mode="C", index=idx)
    assert d_c_money["sent"] == d_c_money["actual_sent"] == 1
    assert d_c_money["spent"] == pytest.approx(0.0014)
    assert d_c_money["stop_reason"] and d_c_money["stop_reason"].startswith("max_cost_reserve_exceeded")
    assert d_c_money["completed"] == {} and d_c_money["stopped_item"]["id"] == "b1"

    d_c_unk = run_drill(max_calls=10, max_cost=1.0, reserve_per_call=0.0015, stop_on_unknown=True,
                        responses=[rw_c_nousage, ok_c], mode="C", index=idx)
    assert d_c_unk["sent"] == d_c_unk["actual_sent"] == 1
    assert d_c_unk["stop_reason"] == "unknown_usage_at:b1"
    assert d_c_unk["completed"] == {} and d_c_unk["stopped_item"]["id"] == "b1"

    # C 额度充足：b1（改写 + 生成 = 2 次，完成落盘），b2（改写 = 第 3 次，生成被阻断 -> 保留 b1，b2 不计完成）
    d_c_ok = run_drill(max_calls=3, max_cost=0.0050, reserve_per_call=0.0015, stop_on_unknown=True,
                       responses=[rw_c, ok_c, rw_c, ok_c], mode="C", index=idx)
    assert d_c_ok["sent"] == d_c_ok["actual_sent"] == 3
    assert d_c_ok["spent"] == pytest.approx(0.0042)
    assert [x["id"] for x in d_c_ok["saved_lines"]] == ["b1"]
    assert d_c_ok["completed"]["b1"]["found"] is True and len(d_c_ok["completed"]["b1"]["calls"]) == 2
    assert "b2" not in d_c_ok["completed"] and d_c_ok["stopped_item"]["id"] == "b2"

    # 9) 核实既有 runopts.confirm_budget 行为边界：--budget 仅为运行前估价确认，--yes 会绕过
    args_bypass = SimpleNamespace(budget=0.0001, yes=True)
    runopts.confirm_budget(9.99, args_bypass)  # 不抛异常（证实 --yes 绕过估价确认）
    args_block = SimpleNamespace(budget=0.0001, yes=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit, match="超过预算"):
        runopts.confirm_budget(0.5, args_block)


def test_r2_group4_temp_db_wrong_index_source_model_visibility_zero_calls(test_db, monkeypatch, tmp_path):  # noqa: F811
    """二审组 4a（真实临时 PostgreSQL）：固定合成公开摘要后分别改变索引、来源、向量模型与可见性，
    严格模式下 /ask、/ask/stream 与正式评测 --single-turn A/C 均在首次模型请求前停止（0 次外发）。"""
    meta = _seed_synthetic_public_db(test_db)
    base_digest = meta["digest"]
    fake_emb = _FakeEmbedder()

    @contextmanager
    def fake_connect():
        yield test_db

    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "single_turn_strict_profile", True)
    monkeypatch.setattr(settings, "single_turn_index_digest", base_digest[:16])
    monkeypatch.setattr(main, "connect", fake_connect)
    monkeypatch.setattr(main, "embedder", lambda: fake_emb)
    monkeypatch.setattr(main, "_index", None)
    monkeypatch.setattr(ra, "connect", fake_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    item = {
        "id": "wdb1", "split": "dev", "type": "fact", "lang": "en",
        "question": "What is the CVEC fee?", "answerable": True,
        "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
        "answer_points": ["105"], "author": "t", "reviewed": True, "private": False,
    }
    monkeypatch.setattr(ra, "load", lambda split, priv: [dict(item)])
    cap = _install_http_capture(monkeypatch, ['{"found": true, "answer": "should never be called"}'])
    client = TestClient(main.app)

    def assert_all_blocked(expected_web_status: int):
        for eng, path in (("direct", "A"), ("graph", "C")):
            r_ask = client.get("/ask", params={"q": "What is the CVEC fee?", "engine": eng})
            assert r_ask.status_code == expected_web_status, (eng, r_ask.status_code, r_ask.text)
            r_stream = client.get("/ask/stream", params={"q": "What is the CVEC fee?", "engine": eng})
            if expected_web_status == 400:
                assert r_stream.status_code == 400
            else:
                errs = [d for name, d in _parse_sse(r_stream.text) if name == "error"]
                assert len(errs) == 1 and errs[0]["code"] == "DirectUnavailableError"
            monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", path,
                                              "--index-digest", base_digest[:16], "--yes"])
            with pytest.raises(SystemExit):
                ra.main()
        assert cap == []

    # 1) 索引变动（块正文与向量改变）-> 503 / DirectUnavailableError / CLI SystemExit，0 次请求
    for sql in (
        "UPDATE chunk SET text = text || ' altered' WHERE chunk_id = 'pub-01#h1:0'",
        f"UPDATE embedding SET vector = '{to_pgvector(_vec({9: 1.0}))}'::vector WHERE chunk_id = 'pub-01#h1:0'",
    ):
        test_db.execute("SAVEPOINT sp_idx")
        test_db.execute(sql)
        assert_all_blocked(503)
        test_db.execute("ROLLBACK TO SAVEPOINT sp_idx")
        test_db.execute("RELEASE SAVEPOINT sp_idx")

    # 2) 来源元数据变动（source_url / family.title / page_start）-> 503 / 0 次请求
    for sql in (
        "UPDATE document_version SET source_url = 'https://other.example/doc.pdf' WHERE doc_id = 'pub-01'",
        "UPDATE document_family SET title = 'Altered Family' WHERE family_id = 'fam-labs'",
    ):
        test_db.execute("SAVEPOINT sp_src")
        test_db.execute(sql)
        assert_all_blocked(503)
        test_db.execute("ROLLBACK TO SAVEPOINT sp_src")
        test_db.execute("RELEASE SAVEPOINT sp_src")

    # 3) 向量模型不符 -> 503 / 0 次请求
    wrong_emb = _FakeEmbedder(name="sentence-transformers/wrong-model")
    with monkeypatch.context() as mp:
        mp.setattr(main, "embedder", lambda: wrong_emb)
        mp.setattr(ra, "get_embedder", lambda m: wrong_emb)
        assert_all_blocked(503)

    # 4) 可见性违规：开启 INCLUDE_PRIVATE=true 在严格模式下 -> Web 400，CLI --private 拒绝，0 次请求
    with monkeypatch.context() as mp:
        mp.setattr(settings, "include_private", True)
        for eng in ("direct", "graph"):
            assert client.get("/ask", params={"q": "What is the CVEC fee?", "engine": eng}).status_code == 400
            assert client.get("/ask/stream", params={"q": "What is the CVEC fee?", "engine": eng}).status_code == 400
        for path in ("A", "C"):
            mp.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", path, "--private",
                                     "--index-digest", base_digest[:16], "--yes"])
            with pytest.raises(SystemExit):
                ra.main()
        assert cap == []

    # 5) 仅保留非公开向量（删除全部公开向量）-> 503 / 0 次请求
    test_db.execute("SAVEPOINT sp_vis")
    test_db.execute(
        "DELETE FROM embedding WHERE chunk_id IN ("
        "SELECT c.chunk_id FROM chunk c JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id WHERE v.access = 'public')"
    )
    assert_all_blocked(503)
    test_db.execute("ROLLBACK TO SAVEPOINT sp_vis")
    test_db.execute("RELEASE SAVEPOINT sp_vis")


def test_r2_group4_temp_db_continuous_warm_cache_cross_matrix_and_concurrency(test_db, monkeypatch, tmp_path):  # noqa: F811
    """二审组 4b（真实临时 PostgreSQL 多连接并发）：热改写缓存 + 交叉日期/校区/公开范围/并发混合请求与旧客户端，
    验证三入口请求体与有序证据一致、零私有泄露、全局配置与进程缓存互不污染。"""
    meta = _seed_synthetic_public_db(test_db)
    test_db.commit()  # 令独立并发连接可见全部合成表数据
    db_url = settings.database_url.rsplit("/", 1)[0] + "/" + test_db.info.dbname

    @contextmanager
    def multi_connect():
        with psycopg.connect(db_url) as c:
            yield c

    fake_emb = _FakeEmbedder()
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "single_turn_strict_profile", False)
    monkeypatch.setattr(settings, "single_turn_index_digest", "")
    monkeypatch.setattr(main, "connect", multi_connect)
    monkeypatch.setattr(main, "embedder", lambda: fake_emb)
    monkeypatch.setattr(main, "_index", None)
    monkeypatch.setattr(ra, "connect", multi_connect)
    monkeypatch.setattr(ra, "get_embedder", lambda m: fake_emb)
    monkeypatch.setattr(ra, "results_dir", lambda priv: tmp_path / ("priv" if priv else "pub"))
    monkeypatch.setattr(main, "chat_service", main.ChatService())

    q_cvec = "What is the CVEC fee?"
    q_lens = "Lens campus exam rules?"
    # 预先向进程内存改写缓存灌入旧改写（不清空，贯穿全过程）
    rw_mod.llm_variants.cache_clear()
    _install_http_capture(monkeypatch, ['{"queries": [{"en": "stale cached rewrite"}]}'])
    assert rw_mod.rewrite(q_cvec).variants == ["stale cached rewrite"]

    # 1) 交叉显式日期与校区：A/C 同步、流式、评测连续同问不清缓存
    rw_live = '{"queries": [{"en": "fresh live rewrite CVEC"}]}'
    ans_a = '{"found": true, "answer": "CVEC is 105 euros [1]."}'
    ans_c = '{"sufficiency": "full", "missing": [], "missing_core": false, "missing_queries": [], "found": true, "answer": "CVEC is 105 euros [1]."}'
    client = TestClient(main.app)

    for eng, path, as_of_val, replies in (
        ("direct", "A", "2025-10-01", [ans_a]),
        ("graph", "C", "2025-10-01", [rw_live, ans_c]),
    ):
        item = {
            "id": f"x_{path}", "split": "dev", "type": "fact", "lang": "en",
            "question": q_cvec, "as_of": as_of_val, "answerable": True,
            "evidence": [[{"doc_id": "pub-01", "quote": "105 euros"}]],
            "answer_points": ["105"], "author": "t", "reviewed": True, "private": False,
        }
        monkeypatch.setattr(ra, "load", lambda split, priv, it=item: [dict(it)])
        shas = []
        src_ids = []
        for entry in ("/ask", "/ask/stream", "eval"):
            cap = _install_http_capture(monkeypatch, list(replies))
            if entry == "/ask":
                d = client.get("/ask", params={"q": q_cvec, "engine": eng, "as_of": as_of_val}).json()
                assert d["as_of"] == as_of_val and d["engine"] == eng
                src_ids.append([s["doc_id"] for s in d["sources"]])
            elif entry == "/ask/stream":
                ev = _parse_sse(client.get("/ask/stream", params={"q": q_cvec, "engine": eng, "as_of": as_of_val}).text)
                d = next(p for name, p in ev if name == "done")
                assert d["as_of"] == as_of_val and d["engine"] == eng
                src_ids.append([s["doc_id"] for s in d["sources"]])
            else:
                monkeypatch.setattr(sys, "argv", ["run_answer", "dev", "--single-turn", path,
                                                  "--index-digest", meta["digest"][:16], "--tag", f"x{path}", "--yes"])
                ra.main()
                d_eval = json.loads((tmp_path / "pub" / f"answer-dev-single-turn-{path}-x{path}.json").read_text(encoding="utf-8"))
                row = d_eval["rows"][item["id"]]
                assert row["as_of"] == as_of_val and row["as_of_source"] == "explicit"
                assert "priv-99" not in [h["doc_id"] for h in row["first_hits_meta"]]
                src_ids.append([s["doc_id"] for s in row["sources"]])
            assert "PRIVATE_CANARY_T16_DO_NOT_LEAK" not in str(cap) and "priv-99" not in str(cap)
            shas.append([c["sha256"] for c in cap])
        assert shas[0] == shas[1] == shas[2]
        assert src_ids[0] == src_ids[1] == src_ids[2] == ["pub-01"]
        # 进程内存改写缓存未被单轮清空或覆写
        assert rw_mod.rewrite(q_cvec).variants == ["stale cached rewrite"]

    # 2) 并发混合请求：A(direct)、C(graph 显式日期)、Lens 校区 A、旧客户端(不传 engine 命中旧缓存)、多轮 /chat
    def mock_post_concurrent(url, headers=None, json=None, timeout=None):  # noqa: A002
        msgs = json.get("messages") or []
        sys_msg = msgs[0]["content"] if msgs and msgs[0].get("role") == "system" else ""
        user_msg = msgs[-1]["content"] if msgs else ""
        assert "PRIVATE_CANARY_T16_DO_NOT_LEAK" not in user_msg and "priv-99" not in user_msg
        if not sys_msg:
            content = rw_live
        elif "sufficiency" in sys_msg:
            content = ans_c
        else:
            content = ans_a
        body = {
            "model": json.get("model"),
            "usage": {"prompt_tokens": 120, "prompt_cache_hit_tokens": 20, "completion_tokens": 30},
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        }
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda b=body: b)

    monkeypatch.setattr(llm.httpx, "post", mock_post_concurrent)

    def call_a_default():
        r = TestClient(main.app).get("/ask", params={"q": q_cvec, "engine": "direct"})
        return ("a_def", r.status_code, r.json())

    def call_c_stream():
        r = TestClient(main.app).get("/ask/stream", params={"q": q_cvec, "engine": "graph", "as_of": "2025-10-01"})
        done = next(p for name, p in _parse_sse(r.text) if name == "done")
        return ("c_stream", r.status_code, done)

    def call_a_lens():
        r = TestClient(main.app).get("/ask", params={"q": q_lens, "engine": "direct"})
        return ("a_lens", r.status_code, r.json())

    def call_legacy_client():
        r = TestClient(main.app).get("/ask", params={"q": q_cvec})
        return ("legacy", r.status_code, r.json())

    def call_chat():
        r = TestClient(main.app).post("/chat", json={"message": q_cvec})
        return ("chat", r.status_code, r.headers.get("cache-control"), r.json())

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(fn) for fn in (call_a_default, call_c_stream, call_a_lens, call_legacy_client, call_chat)]
        results = {res[0]: res for res in (f.result() for f in futs)}

    # 校验并发结果彼此完全隔离
    assert results["a_def"][1] == 200 and results["a_def"][2]["engine"] == "direct"
    assert results["a_def"][2]["as_of"] == "2026-12-11" and results["a_def"][2]["rewrite"]["source"] == "none"

    assert results["c_stream"][1] == 200 and results["c_stream"][2]["engine"] == "graph"
    assert results["c_stream"][2]["as_of"] == "2025-10-01"
    assert "fresh live rewrite CVEC" in results["c_stream"][2]["rewrite"]["queries"]
    assert "stale cached rewrite" not in results["c_stream"][2]["rewrite"]["queries"]

    assert results["a_lens"][1] == 200 and results["a_lens"][2]["engine"] == "direct"
    assert "pub-lille" not in [s["doc_id"] for s in results["a_lens"][2]["sources"]]

    assert results["legacy"][1] == 200 and results["legacy"][2]["engine"] == "graph"
    # 旧客户端（未传 engine）继续复用进程内存改写缓存，不受并发显式 graph 的 bypass_rewrite_cache 干扰
    assert "stale cached rewrite" in results["legacy"][2]["rewrite"]["queries"]

    assert results["chat"][1] == 200 and results["chat"][2] == "no-store"
    assert results["chat"][3]["engine"] == "graph" and results["chat"][3]["status"] == "completed"

    # 全局配置与改写缓存保持未污染
    assert settings.llm_preset == "formal" and settings.agent_engine == "graph"
    assert settings.version_rules is False and settings.include_private is False
    assert rw_mod.rewrite(q_cvec).variants == ["stale cached rewrite"]
