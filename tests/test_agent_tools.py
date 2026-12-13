"""S3 Agent 只读工具层测试（app/agent/tools.py）：参数校验、三个只读工具、临时库集成与权限隔离。"""
from dataclasses import replace
from datetime import date
import json

import pytest

import app.agent.tools as tools
from app.agent.run import AskOptions
from app.agent.tools import (Call, ToolCtx, ToolResult, execute_call, is_valid_academic_year, read_section,
                             search_more, seed_used, validate_need, versions_for)
from app.ingest.chunker import Chunk
from app.ingest.models import Section
from app.ingest.store import write_document
from app.retrieval.bm25 import build_index
from app.retrieval.hits import Hit, fetch_hits
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite
from tests.test_versioning import TODAY, _family, _hit, _put, fam_db, vec  # noqa: F401
from tests.test_versions import _doc, test_db  # noqa: F401


def _make_hit(
    cid: str = "cl-001#h1:0",
    doc_id: str = "cl-001",
    section_id: str = "cl-001#h1",
    score: float = 1.0,
    text: str = "[Doc › H1] sample text",
    lang: str = "en",
    access: str = "public",
    chunk_ids: list[str] | None = None,
    version_code: str = "",
    version_note: str = "",
) -> Hit:
    return Hit(
        chunk_id=cid,
        score=score,
        text=text,
        lang=lang,
        doc_id=doc_id,
        title=doc_id,
        path=[doc_id, "H1"],
        page=None,
        version=None,
        effective_from=None,
        validity="active",
        access=access,
        source_url="https://example.org",
        section_id=section_id,
        seq=0,
        chunk_ids=chunk_ids if chunk_ids is not None else [cid],
        version_code=version_code,
        version_note=version_note,
    )


def _mock_ctx(context: list[Hit], *, include_private: bool = False, has_vectors: bool = True,
              versions: bool = False, as_of: date | None = TODAY, conn=None, index=None) -> ToolCtx:
    return ToolCtx(
        conn=conn,
        index=index,
        get_embedder=lambda: None,
        model="m",
        question="test question",
        rewrite=Rewrite("test question", ["test question", "question fr"], "llm"),
        context=context,
        include_private=include_private,
        has_vectors=has_vectors,
        versions=versions,
        as_of=as_of,
    )


# ---------- 1. 学年与 validate_need 单元测试 ----------

@pytest.mark.parametrize("val,ok", [
    ("2025-26", True),
    ("2026-27", True),
    ("2099-00", True),
    (" 2025-26 ", True),
    ("2025-27", False),       # 非相邻两年
    ("2025-25", False),       # 同一年
    ("2025-24", False),       # 倒序
    ("2025/26", False),       # 格式不符
    ("2025-2026", False),
    ("2025", False),
    ("", False),
    (None, False),
    (2025, False),
])
def test_is_valid_academic_year(val, ok):
    assert is_valid_academic_year(val) is ok


def test_validate_need_accepts_valid_tools_and_enforces_round_limit():
    ctx_hits = [_make_hit("cl-001#h1:0", "cl-001", "cl-001#h1"),
                _make_hit("cl-002#h2:0", "cl-002", "cl-002#h2")]
    used: set[tuple[str, ...]] = set()
    need = [
        {"tool": "read_section", "source": 1},
        {"tool": "lookup_versions", "source": 2, "academic_year": "2025-26"},
        {"tool": "search_more", "query": "scholarship deadline"},     # 第 3 个超每轮上限
    ]
    calls, rejected = validate_need(need, ctx_hits, used)
    assert len(calls) == 2
    assert calls[0].tool == "read_section" and calls[0].hit is ctx_hits[0] and calls[0].source == 1
    assert calls[1].tool == "lookup_versions" and calls[1].hit is ctx_hits[1] and calls[1].academic_year == "2025-26"
    assert rejected == [{"index": 2, "tool": "search_more", "status": "invalid", "reason": "exceeded_round_limit"}]
    assert used == set()                                               # validate_need 不原地修改 used


def test_validate_need_rejects_out_of_context_and_ignores_model_doc_id():
    ctx_hits = [_make_hit("cl-001#h1:0", "cl-001", "cl-001#h1")]
    need = [
        {"tool": "read_section", "doc_id": "cl-999", "section_id": "cl-999#h1"},  # 企图绕过 source 直接查库
        {"tool": "read_section", "source": 0},
        {"tool": "read_section", "source": 2},
        {"tool": "read_section", "source": True},                                  # bool 不能当作 int(1)
        {"tool": "lookup_versions", "source": "1"},                                # 字符串编号拒绝
        {"tool": "lookup_versions", "source": 1, "doc_id": "cl-999"},              # 附带 doc_id 必须忽略，只认 context[0]
    ]
    calls, rejected = validate_need(need, ctx_hits, set())
    assert len(calls) == 1
    assert calls[0].tool == "lookup_versions" and calls[0].hit.doc_id == "cl-001"
    assert [r["reason"] for r in rejected] == ["invalid_source"] * 5


def test_validate_need_query_length_fallback_and_dedupe():
    ctx_hits = [_make_hit()]
    used = seed_used(Rewrite("CVEC fee", ["CVEC fee", "CVEC montant"], "llm"))
    need = [
        {"tool": "search_more", "query": "  cvec   montant "},          # 与首轮改写重复
        {"tool": "search_more", "query": "x" * 81},                     # 超过 80 字
        {"tool": "search_more", "query": ""},                           # 空词回退到 fallback_queries
        {"tool": "search_more", "query": "housing  deadline"},          # 与刚回退的词重复
    ]
    calls, rejected = validate_need(
        need, ctx_hits, used,
        fallback_queries=["cvec fee", "x" * 90, "Housing Deadline", "backup query"],
    )
    assert len(calls) == 1 and calls[0].query == "Housing Deadline"
    assert [(r["index"], r["status"], r["reason"]) for r in rejected] == [
        (0, "duplicate", "duplicate_call"),
        (1, "invalid", "query_too_long"),
        (3, "duplicate", "duplicate_call"),
    ]


def test_validate_need_dedupes_same_section_and_same_version_query():
    # context[0] 和 context[1] 指向同一节：第二次 read_section 应按 section_id 判重复
    h1 = _make_hit("cl-001#h1:0", "cl-001", "cl-001#h1")
    h2 = _make_hit("cl-001#h1:1", "cl-001", "cl-001#h1")
    used = {("lookup_versions", "cl-001", "2025-26")}
    need = [
        {"tool": "read_section", "source": 1},
        {"tool": "read_section", "source": 2},
        {"tool": "lookup_versions", "source": 1, "academic_year": "2025-26"},  # 已查过同 doc + 同年
        {"tool": "lookup_versions", "source": 1, "academic_year": "2026-27"},  # 不同学年允许
    ]
    calls, rejected = validate_need(need, [h1, h2], used)
    assert [(c.tool, c.academic_year) for c in calls] == [("read_section", None), ("lookup_versions", "2026-27")]
    assert [(r["index"], r["status"]) for r in rejected] == [(1, "duplicate"), (2, "duplicate")]


def test_validate_need_distinguishes_stop_from_tools():
    ctx_hits = [_make_hit()]
    # 合法 stop 放前面：返回 [stop]，忽略后续工具
    calls, rej = validate_need([
        {"tool": "stop", "reason": "out_of_scope"},
        {"tool": "search_more", "query": "hotpot"},
    ], ctx_hits, set())
    assert len(calls) == 1 and calls[0].is_stop and calls[0].reason == "out_of_scope"
    assert rej == [{"index": 1, "tool": "search_more", "status": "invalid", "reason": "ignored_after_stop"}]

    # 已有合法工具后再给 stop：拒绝矛盾的 stop
    calls2, rej2 = validate_need([
        {"tool": "search_more", "query": "visa renewal"},
        {"tool": "stop", "reason": "not_in_documents"},
    ], ctx_hits, set())
    assert len(calls2) == 1 and calls2[0].tool == "search_more"
    assert rej2 == [{"index": 1, "tool": "stop", "status": "invalid", "reason": "stop_mixed_with_tools"}]

    # 非法结构、未知工具、非法 stop 原因、非法学年
    calls3, rej3 = validate_need([
        "bad",
        {"tool": "delete_db"},
        {"tool": "stop", "reason": "tired"},
        {"tool": "lookup_versions", "source": 1, "academic_year": "2025-28"},
    ], ctx_hits, set())
    assert calls3 == []
    assert [r["reason"] for r in rej3] == [
        "item_not_dict", "unknown_tool", "invalid_stop_reason", "invalid_academic_year"
    ]
    assert validate_need("not-a-list", ctx_hits, set())[1][0]["reason"] == "need_not_list"
    assert validate_need(None, ctx_hits, set()) == ([], [])


# ---------- 2. 三个工具与 execute_call 的模拟单元测试 ----------

def test_search_more_normal_no_new_invalid_and_error(monkeypatch):
    old = _make_hit("cl-001#h1:0", "cl-001", "cl-001#h1")
    fresh = _make_hit("cl-002#h2:0", "cl-002", "cl-002#h2")
    ctx = _mock_ctx([old], include_private=False, versions=True, as_of=date(2026, 3, 1))
    seen = {}

    def fake_retrieve_more(conn, idx, emb, model, q, rw, queries, include_private, has_vectors, **kw):
        seen["base"] = (queries, include_private, has_vectors, kw)
        return [old, fresh]                                        # 即使底层混入旧块，工具层仍二次去重

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rw, include_private, has_vectors, **kw):
        seen.setdefault("queries", []).append((q, include_private, has_vectors, kw))
        return Result([], "hybrid", Rewrite(q))

    monkeypatch.setattr(tools, "retrieve_more", fake_retrieve_more)
    monkeypatch.setattr(tools, "retrieve", fake_retrieve)
    r = search_more(ctx, ["  visa  ", "VISA"], limit=4)
    assert r.status == "ok" and r.hits == [fresh] and r.error is None
    assert r.info["added"] == 1 and r.info["tool"] == "search_more"
    assert r.info["from_base"] == 1 and r.info["from_query"] == 0
    assert seen["base"][0] == [] and seen["base"][1] is False
    assert seen["base"][3]["versions"] is True and seen["base"][3]["as_of"] == date(2026, 3, 1)
    assert len(seen["queries"]) == 1 and seen["queries"][0][0] == "visa" and seen["queries"][0][1] is False

    # 无新资料
    monkeypatch.setattr(tools, "retrieve_more", lambda *a, **kw: [old])
    r_none = search_more(ctx, ["visa"], limit=4)
    assert r_none.status == "no_new" and r_none.hits == [] and r_none.info["added"] == 0

    # 参数错误
    assert search_more(ctx, ["visa"], limit=0).status == "invalid"
    assert search_more(ctx, ["x" * 81], limit=4).status == "invalid"
    assert search_more(ctx, "not-a-list", limit=4).status == "invalid"  # type: ignore[arg-type]


def test_search_more_reserves_slots_for_explicit_queries_and_keeps_empty_behavior(monkeypatch):
    """P1：原查询占满名额时，显式新检索词的独有证据能进入结果；无新词或无独有结果时保留原查询顺序。"""
    old = _make_hit("old#h0:0", "old", "old#h0")
    b = [_make_hit(f"b{i}#h1:0", f"b{i}", f"b{i}#h1") for i in range(1, 5)]
    q1 = _make_hit("q1#h1:0", "q1", "q1#h1")
    q2 = _make_hit("q2#h1:0", "q2", "q2#h1")
    ctx = _mock_ctx([old], include_private=False)

    monkeypatch.setattr(tools, "retrieve_more", lambda *a, **kw: list(b))
    called_q: list[str] = []

    def fake_retrieve(conn, idx, emb, model, q, *a, **kw):
        called_q.append(q)
        if q == "gap one":
            return Result([b[0], q1], "hybrid", Rewrite(q))        # b[0] 与原查询重合，q1 才是新词独有
        if q == "gap two":
            return Result([q2], "hybrid", Rewrite(q))
        return Result([b[0], b[1]], "hybrid", Rewrite(q))          # 全部与原查询重合

    monkeypatch.setattr(tools, "retrieve", fake_retrieve)

    # 1) 无新词：不触发单独 retrieve，保持原查询 4 条顺序
    r_empty = search_more(ctx, [], limit=4)
    assert [h.doc_id for h in r_empty.hits] == ["b1", "b2", "b3", "b4"]
    assert called_q == [] and r_empty.info["from_base"] == 4 and r_empty.info["from_query"] == 0

    # 2) 1 个显式新词：原查询占 3 席，新词独有 q1 占第 4 席（跳过与原查询重复的 b1）
    r_one = search_more(ctx, ["gap one"], limit=4)
    assert [h.doc_id for h in r_one.hits] == ["b1", "b2", "b3", "q1"]
    assert r_one.info["from_base"] == 3 and r_one.info["from_query"] == 1

    # 3) 2 个显式新词：原查询占 2 席，两个新词独有结果占 2 席
    r_two = search_more(ctx, ["gap one", "gap two"], limit=4)
    assert [h.doc_id for h in r_two.hits] == ["b1", "b2", "q1", "q2"]
    assert r_two.info["from_base"] == 2 and r_two.info["from_query"] == 2

    # 4) 新词没有独有结果：由原查询第 4 条自动补满
    r_dup = search_more(ctx, ["overlap only"], limit=4)
    assert [h.doc_id for h in r_dup.hits] == ["b1", "b2", "b3", "b4"]
    assert r_dup.info["from_base"] == 4 and r_dup.info["from_query"] == 0

    # 5) 原查询不足（仅 1 条）：剩余名额由新词独有结果补满
    monkeypatch.setattr(tools, "retrieve_more", lambda *a, **kw: [b[0]])
    r_short = search_more(ctx, ["gap one", "gap two"], limit=4)
    assert [h.doc_id for h in r_short.hits] == ["b1", "q1", "q2"]
    assert r_short.info["from_base"] == 1 and r_short.info["from_query"] == 2


def test_tool_errors_never_leak_sensitive_exception_message(monkeypatch):
    """P0：三个工具捕获异常时只保留异常类型，不把原始异常消息写入 error 或 trace info。"""
    marker = "SENSITIVE_PRIVATE_EXCERPT_999"
    good_hit = _make_hit()

    class BrokenConn:
        def execute(self, *a, **kw):
            raise RuntimeError(f"SQL failed near: {marker}")

    ctx = _mock_ctx([good_hit], conn=BrokenConn())

    # 1) search_more
    monkeypatch.setattr(tools, "retrieve_more", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(f"boom {marker}")))
    r_sm = search_more(ctx, ["visa"], limit=4)
    assert r_sm.status == "error" and r_sm.error == "RuntimeError" and r_sm.info["error"] == "RuntimeError"
    assert marker not in (r_sm.error or "") and marker not in json.dumps(r_sm.info, ensure_ascii=False)

    # 2) read_section
    r_rs = read_section(ctx, good_hit)
    assert r_rs.status == "error" and r_rs.error == "RuntimeError" and r_rs.info["error"] == "RuntimeError"
    assert marker not in (r_rs.error or "") and marker not in json.dumps(r_rs.info, ensure_ascii=False)

    # 3) versions_for
    monkeypatch.setattr(tools, "lookup_versions", lambda *a, **kw: (_ for _ in ()).throw(ValueError(f"leak {marker}")))
    r_vf = versions_for(ctx, good_hit, "2025-26")
    assert r_vf.status == "error" and r_vf.error == "ValueError" and r_vf.info["error"] == "ValueError"
    assert marker not in (r_vf.error or "") and marker not in json.dumps(r_vf.info, ensure_ascii=False)


def test_read_section_and_versions_for_invalid_inputs():
    bad_hit = _make_hit(cid="", doc_id="", section_id="", chunk_ids=[])
    good_hit = _make_hit()
    ctx = _mock_ctx([good_hit])
    assert read_section(ctx, bad_hit).status == "invalid"
    assert read_section(ctx, good_hit, max_chars=0).status == "invalid"
    assert versions_for(ctx, bad_hit).status == "invalid"
    assert versions_for(ctx, good_hit, "2025-27").status == "invalid"


def test_execute_call_and_from_options(monkeypatch):
    h = _make_hit()
    opts = AskOptions(k=6, include_private=False, has_vectors=True, versions=True, as_of=date(2026, 3, 1))
    ctx = ToolCtx.from_options("c", "i", lambda: None, "m", "q", Rewrite("q"), [h], opts)
    assert (ctx.include_private, ctx.versions, ctx.as_of) == (False, True, date(2026, 3, 1))

    stop_res = execute_call(ctx, Call(tool="stop", reason="out_of_scope"))
    assert stop_res.status == "ok" and stop_res.info["tool"] == "stop"

    monkeypatch.setattr(tools, "search_more", lambda c, qs, limit: ToolResult(status="ok", info={"qs": qs, "limit": limit}))
    assert execute_call(ctx, Call(tool="search_more", query="CVEC"), search_limit=3).info == {"qs": ["CVEC"], "limit": 3}

    assert execute_call(ctx, Call(tool="read_section", source=1, hit=None)).status == "invalid"
    assert execute_call(ctx, Call(tool="lookup_versions", source=1, hit=None)).status == "invalid"


# ---------- 3. 临时 PostgreSQL 集成测试（真实 SQL、长章节补读、版本链、公开/非公开隔离） ----------

def _insert_multi_chunk_doc(conn, doc_id: str, access: str, section_chunks: dict[str, list[str]]) -> None:
    """往临时库写入含多个章节、每节多块正文的文档。"""
    rec, _, _ = _doc(doc_id, "en", "root")
    rec = replace(rec, access=access)
    secs = [Section(f"{doc_id}#root", doc_id, None, 0, "root", doc_id, [doc_id])]
    chunks: list[Chunk] = []
    for sec_name, texts in section_chunks.items():
        sid = f"{doc_id}#{sec_name}"
        secs.append(Section(sid, doc_id, f"{doc_id}#root", 1, "heading", sec_name, [doc_id, sec_name]))
        for seq, t in enumerate(texts):
            full = f"[{doc_id} › {sec_name}] {t}"
            chunks.append(Chunk(f"{sid}:{seq}", sid, seq, full, "en", len(full)))
    write_document(conn, rec, secs, chunks)
    conn.commit()


def test_read_section_db_expands_short_section_and_stops_when_complete(test_db):
    _insert_multi_chunk_doc(test_db, "pub1", "public", {
        "h1": ["Part zero intro.", "Part one core rule.", "Part two exception."],
        "h2": ["Sibling section should not be read."],
    })
    # 上下文仅命中 h1:1（带版本标注）
    seed = fetch_hits(test_db, [("pub1#h1:1", 0.88)], include_private=False)[0]
    seed.version_code, seed.version_note = "other_year", "｜版本：2025-26 学年"
    ctx = _mock_ctx([seed], conn=test_db, include_private=False)

    res = read_section(ctx, seed)
    assert res.status == "ok" and len(res.hits) == 1
    expanded = res.hits[0]
    assert expanded.section_id == "pub1#h1"
    assert expanded.text == "[pub1 › h1] Part zero intro. … Part one core rule. … Part two exception."
    assert set(expanded.chunk_ids) == {"pub1#h1:0", "pub1#h1:1", "pub1#h1:2"}
    assert "Sibling section" not in expanded.text                   # 不跨节读取兄弟节
    assert expanded.version_code == "other_year" and expanded.version_note == "｜版本：2025-26 学年"
    assert res.info["added_chunks"] == 2 and res.info["truncated"] is False

    # 上下文已含整节：再读必须返回 no_new，避免重复返回旧证据
    ctx2 = _mock_ctx([expanded], conn=test_db, include_private=False)
    res2 = read_section(ctx2, expanded)
    assert res2.status == "no_new" and res2.hits == [] and res2.info["reason"] == "already_complete"


def test_read_section_db_long_section_preserves_anchor_and_adds_adjacent(test_db):
    # 5 块长章节，每块 ~520 字，总长 > 2600 字；原命中在 seq=3，max_chars=1700 时应保 seq=3 并补紧邻的 4、2
    _insert_multi_chunk_doc(test_db, "long1", "public", {
        "h1": [f"CHUNK_{i} " + ("a" * 500) for i in range(5)],
    })
    anchor = fetch_hits(test_db, [("long1#h1:3", 0.9)], include_private=False)[0]
    ctx = _mock_ctx([anchor], conn=test_db, include_private=False)

    res = read_section(ctx, anchor, max_chars=1700)
    assert res.status == "ok" and len(res.hits) == 1
    merged = res.hits[0]
    assert "CHUNK_3" in merged.text                                 # 必须保留已命中核心块
    assert "CHUNK_4" in merged.text and "CHUNK_2" in merged.text    # 补紧邻后块与前块
    assert "CHUNK_0" not in merged.text                             # 远端块不抢占核心与相邻块名额
    assert merged.text.index("CHUNK_2") < merged.text.index("CHUNK_3") < merged.text.index("CHUNK_4")
    assert len(merged.text) <= 1700 and res.info["truncated"] is True

    # 核心块本身已占满 max_chars 时，放不下任何相邻块 → 应判 no_new（不伪造新证据）
    res_tight = read_section(ctx, anchor, max_chars=len(anchor.text) + 10)
    assert res_tight.status == "no_new" and res_tight.hits == [] and res_tight.info["reason"] == "max_chars_full"


def test_read_section_db_public_isolation(test_db):
    _insert_multi_chunk_doc(test_db, "priv1", "private", {
        "h1": ["Secret part 0.", "Secret part 1."],
    })
    priv_hit = fetch_hits(test_db, [("priv1#h1:0", 0.9)], include_private=True)[0]

    # 公开实例：即使被传入指向非公开节的 Hit，也必须返回 no_new，和不存在的节表现一致
    pub_ctx = _mock_ctx([priv_hit], conn=test_db, include_private=False)
    r_priv = read_section(pub_ctx, priv_hit)
    missing_hit = _make_hit("ghost#h1:0", "ghost", "ghost#h1")
    r_missing = read_section(pub_ctx, missing_hit)
    assert r_priv.status == "no_new" and r_priv.hits == []
    assert r_priv.info["reason"] == r_missing.info["reason"]

    # 非公开实例：可正常补读整节
    priv_ctx = _mock_ctx([priv_hit], conn=test_db, include_private=True)
    r_ok = read_section(priv_ctx, priv_hit)
    assert r_ok.status == "ok" and "Secret part 1." in r_ok.hits[0].text


def test_versions_for_db_adds_applicable_hit_and_separates_note(fam_db):
    old_hit = _hit(fam_db, "old")
    ctx = _mock_ctx([old_hit], conn=fam_db, include_private=False, has_vectors=True, as_of=TODAY)

    res = versions_for(ctx, old_hit, None)
    assert res.status == "ok" and not res.needs_clarification
    assert "适用版本：new" in res.note and "old" in res.note
    assert "secret" not in res.note                                 # 公开实例绝不泄露非公开文档
    assert [h.doc_id for h in res.hits] == ["new"]                  # 适用版本段落作为可引用出处单独返回
    assert res.hits[0].added_by_version and res.hits[0].version_code == "current"

    # 若适用版本段落已在上下文里：不再重复返回 hits，但仍保留版本对照 note
    ctx_both = _mock_ctx([old_hit, res.hits[0]], conn=fam_db, include_private=False, has_vectors=True, as_of=TODAY)
    res2 = versions_for(ctx_both, old_hit, None)
    assert res2.status == "ok" and res2.hits == [] and "适用版本：new" in res2.note


def test_versions_for_db_academic_year_and_historical_as_of(fam_db):
    new_hit = _hit(fam_db, "new")
    # 明确问 2025-26 学年：应从 new 指向并补回 old 的对应段落
    ctx = _mock_ctx([new_hit], conn=fam_db, include_private=False, has_vectors=True, as_of=TODAY)
    res = versions_for(ctx, new_hit, "2025-26")
    assert res.status == "ok" and [h.doc_id for h in res.hits] == ["old"]
    assert "适用版本：old" in res.note

    # 历史 as_of（2025-10-01）+ 2026-09 才发布的新版：不能指向未发布的版本
    fam_db.execute("UPDATE document_version SET issued_on = '2026-09' WHERE doc_id = 'new'")
    fam_db.commit()
    old_hit = _hit(fam_db, "old")
    ctx_past = _mock_ctx([old_hit], conn=fam_db, include_private=False, has_vectors=True, as_of=date(2025, 10, 1))
    res_past = versions_for(ctx_past, old_hit, None)
    assert res_past.status == "ok" and res_past.hits == []
    assert "unpublished" in res_past.note and "适用版本：old" in res_past.note


def test_versions_for_db_parallel_sets_needs_clarification(test_db):
    _put(test_db, "c26", "public", vec(0), text="Cohort 2026-27 rules")
    _put(test_db, "c27", "public", vec(1), text="Cohort 2027-28 rules")
    _family(test_db, "cohort", {
        "c26": {"academic_year": "2026-27", "validity": "active"},
        "c27": {"academic_year": "2027-28", "validity": "active"},
    })
    h26 = _hit(test_db, "c26")
    ctx = _mock_ctx([h26], conn=test_db, include_private=False, has_vectors=True, as_of=TODAY)

    res = versions_for(ctx, h26, None)
    assert res.status == "ok" and res.needs_clarification is True
    assert "确认" in res.note and [h.doc_id for h in res.hits] == ["c27"]

    # 指定学年后不再需要追问
    res_explicit = versions_for(ctx, h26, "2026-27")
    assert res_explicit.status == "ok" and res_explicit.needs_clarification is False and res_explicit.hits == []


def test_versions_for_db_public_isolation_matches_missing(fam_db):
    secret_hit = _hit(fam_db, "secret")
    missing_hit = _make_hit("ghost#root:0", "ghost", "ghost#root")
    pub_ctx = _mock_ctx([secret_hit], conn=fam_db, include_private=False, has_vectors=True, as_of=TODAY)

    r_secret = versions_for(pub_ctx, secret_hit, None)
    r_missing = versions_for(pub_ctx, missing_hit, None)
    assert r_secret.status == "no_new" and r_secret.hits == [] and r_secret.note == ""
    assert r_secret.info["found"] is False and r_missing.info["found"] is False
    assert (r_secret.status, r_secret.hits, r_secret.note, r_secret.needs_clarification) == (
        r_missing.status, r_missing.hits, r_missing.note, r_missing.needs_clarification
    )

    # 非公开实例可看到 secret 及其取代关系
    priv_ctx = _mock_ctx([_hit(fam_db, "new")], conn=fam_db, include_private=True, has_vectors=True, as_of=TODAY)
    r_priv = versions_for(priv_ctx, _hit(fam_db, "new"), None)
    assert r_priv.status == "ok" and "secret" in r_priv.note


def test_search_more_db_public_isolation(test_db):
    _insert_multi_chunk_doc(test_db, "pub_s", "public", {"h1": ["Public scholarship alpha guide."]})
    _insert_multi_chunk_doc(test_db, "priv_s", "private", {"h1": ["Private scholarship alpha memo."]})
    pub_idx = build_index(test_db, include_private=False)
    seed = fetch_hits(test_db, [("pub_s#h1:0", 1.0)], include_private=False)[0]
    ctx = _mock_ctx([seed], conn=test_db, index=pub_idx, include_private=False, has_vectors=False)

    res = search_more(ctx, ["scholarship alpha"], limit=4)
    assert all(h.access == "public" for h in res.hits)
    assert res.status == "no_new" and res.hits == []               # 唯一公开块已在上下文，非公开块不可见
