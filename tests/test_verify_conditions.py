"""T12 通用表格条件与版本对齐核验测试（零外部模型调用）。

覆盖：
1. 默认开关与旧版回滚；
2. 名称变化与行列顺序变化（纵表）；
3. 真实横向键值表格（一行多项目、单单元格多年级、同节 ` … ` 合并、换行拼接、虚构学院改名）；
4. 学年/版本错配与双学年对比保护；
5. 校历多分组头（无管道符项目符号、跨学期切换、无冒号短日期行、S5/S6）；
6. 近似日期与中英文紧邻边界；
7. 跨语言非数值意译保护（英法互译、中文意译）与严格 indeterminate / supported 状态判定；
8. 零新增模型调用对照（模拟 chat_json，覆盖 legacy / graph / agent 三条路径，含原规则触发重写复用预算）；
9. 多轮首问与追问恢复的 condition_align 开关传播（开启/关闭）及 AskOptions 位置参数兼容性。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from app.agent.chat import ChatService
from app.agent.graph import answer_agent, answer_graph
from app.agent.run import AskOptions, Prepared
from app.agent.tools import ToolCtx
from app.answer import Answer, answer_verified
from app.config import settings
from app.retrieval.hits import Hit
from app.retrieval.rewrite import Rewrite
from app.verify import check
from app.verify_conditions import check_conditions


def _src(n: int, text: str, citation: str = "[xx-901 · Calendar 2026-27 · p.1]", validity: str = "unknown") -> dict:
    return {"n": n, "text": text, "citation": citation, "validity": validity}


def _make_hit(text: str, title: str = "Fact Sheet 2026-27") -> Hit:
    return Hit(
        chunk_id="c-1",
        score=1.0,
        text=text,
        lang="en",
        doc_id="custom-001",
        title=title,
        path=["Academic Calendar"],
        page=3,
        version="2026-27",
        effective_from=None,
        validity="current",
        access="public",
        source_url="",
        section_id="sec-1",
    )


# ---------- 1. 默认开关与旧版回滚 ----------

def test_default_flag_is_off_and_preserves_legacy_behavior():
    assert settings.verify_condition_align is False
    table = (
        "SPRING SEMESTER | Start of the semester | AlphaSchool | Year 4 | February 3, 2027\n"
        "SPRING SEMESTER | Start of the semester | BetaSchool | Year 4 | February 1, 2027"
    )
    q = "2026-27 学年春季 AlphaSchool 4年级的开学日期是什么？"
    wrong = "春季 AlphaSchool 4年级的开学日期是 February 1, 2027 [1]。"
    assert check(wrong, [_src(1, table)], question=q) == []
    issues = check(wrong, [_src(1, table)], question=q, condition_align=True)
    assert [i.kind for i in issues] == ["condition_mismatch"]


# ---------- 2. 名称变化与行列顺序变化（纵表） ----------

def test_renamed_schools_and_shuffled_rows_and_columns():
    table_reordered = (
        "Programme | Event | Date | Term | Level\n"
        "ZetaDept | End of semester | July 9, 2028 | SPRING SEMESTER | Year 4\n"
        "OmegaDept | Start of semester | February 11, 2028 | SPRING SEMESTER | Year 4\n"
        "ZetaDept | Start of semester | February 14, 2028 | SPRING SEMESTER | Year 4\n"
        "ZetaDept | Start of semester | January 20, 2028 | SPRING SEMESTER | Year 3"
    )
    src = [_src(1, table_reordered, citation="[custom-999 · Fact Sheet 2027-28 · p.2]")]
    q = "2027-28 学年春季 ZetaDept 4年级的开学日期是什么？"

    ok = "2027-28 学年春季 ZetaDept 4年级的开学日期是February 14, 2028 [1]。"
    assert check(ok, src, question=q, condition_align=True) == []
    assert check_conditions(ok, src, question=q).status == "supported"

    bad_school = "2027-28 学年春季 ZetaDept 4年级的开学日期是February 11, 2028 [1]。"
    assert [i.kind for i in check(bad_school, src, question=q, condition_align=True)] == ["condition_mismatch"]

    bad_grade = "2027-28 学年春季 ZetaDept 4年级的开学日期是January 20, 2028 [1]。"
    assert [i.kind for i in check(bad_grade, src, question=q, condition_align=True)] == ["condition_mismatch"]

    bad_event = "2027-28 学年春季 ZetaDept 4年级的开学日期是July 9, 2028 [1]。"
    assert [i.kind for i in check(bad_event, src, question=q, condition_align=True)] == ["condition_mismatch"]


# ---------- 3. 真实横向键值表格（一行多项目、多年级、同节合并、换行拼接） ----------

def test_wide_table_single_chunk_merged_and_newline_with_renamed_schools():
    row1 = (
        "[ACADEMIC INFO › Tableau : 列1 / AlphaSchool / BetaSchool / GammaSchool] "
        "列1: Start of the semester | "
        "AlphaSchool: February 15, 2027 (Year 1 & 2) March 30, 2027 (Year 3) | "
        "BetaSchool: January 25, 2027 (Year 3) February 3, 2027 (Year 4) February 8, 2027 (Year 5) | "
        "GammaSchool: February 1, 2027 (Year 3, 4 & 5)"
    )
    row2 = (
        "列1: End of the semester | "
        "AlphaSchool: June 25, 2027 (Year 1 & 2) | "
        "BetaSchool: May 14, 2027 (Year 3) July 2, 2027 (Year 4) | "
        "GammaSchool: June 25, 2027 (Year 4)"
    )
    q = "按 2026-27 学年简章，春季 BetaSchool 4年级的开学日期是什么？"
    ok = "按 2026-27 学年简章，春季 BetaSchool 4年级的开学日期是February 3, 2027 [1]。"
    bad_other_school = "按 2026-27 学年简章，春季 BetaSchool 4年级的开学日期是February 1, 2027 [1]。"
    bad_other_grade = "按 2026-27 学年简章，春季 BetaSchool 4年级的开学日期是January 25, 2027 [1]。"
    bad_other_event = "按 2026-27 学年简章，春季 BetaSchool 4年级的开学日期是July 2, 2027 [1]。"

    for variant in (row1, f"{row1} … {row2}", f"{row1}\n{row2}"):
        src = [_src(1, variant, citation="[custom-777 · Guide 2026-27 · Calendar · p.3]")]
        assert check(ok, src, question=q, condition_align=True) == []
        assert check_conditions(ok, src, question=q).status == "supported"
        assert [i.kind for i in check(bad_other_school, src, question=q, condition_align=True)] == ["condition_mismatch"]
        assert [i.kind for i in check(bad_other_grade, src, question=q, condition_align=True)] == ["condition_mismatch"]
        if row2 in variant:
            assert [i.kind for i in check(bad_other_event, src, question=q, condition_align=True)] == ["condition_mismatch"]

    # 同时验证多年级列表 "(Year 3, 4 & 5)" 正确匹配 Year 4
    q_gamma = "按 2026-27 学年简章，春季 GammaSchool 4年级的开学日期是什么？"
    ok_gamma = "春季 GammaSchool 4年级的开学日期是February 1, 2027 [1]。"
    bad_gamma = "春季 GammaSchool 4年级的开学日期是February 3, 2027 [1]。"
    src1 = [_src(1, row1, citation="[custom-777 · Guide 2026-27 · Calendar · p.3]")]
    assert check(ok_gamma, src1, question=q_gamma, condition_align=True) == []
    assert [i.kind for i in check(bad_gamma, src1, question=q_gamma, condition_align=True)] == ["condition_mismatch"]


def test_review_wide_diagnostic_fixture_if_present():
    p = Path("out/t12-dev/review-wide.json")
    if not p.exists():
        return
    pairs = json.loads(p.read_text())
    for pair in pairs:
        c, w = pair["correct"], pair["wrong"]
        assert check(c["answer"], c["sources"], question=c["question"], condition_align=True) == []
        assert check_conditions(c["answer"], c["sources"], question=c["question"]).status == "supported"
        wi = check(w["answer"], w["sources"], question=w["question"], condition_align=True)
        assert [i.kind for i in wi] == ["condition_mismatch"]


# ---------- 4. 学年/版本错配与双学年对比保护 ----------

def test_academic_year_version_mismatch_and_comparison_protection():
    s1 = _src(
        1,
        "AUTUMN SEMESTER | AlphaDept | Application deadline | April 30, 2026",
        citation="[doc-101 · Guide 2026-27 · p.3]",
    )
    s2 = _src(
        2,
        "AUTUMN SEMESTER | AlphaDept | Application deadline | April 30, 2025",
        citation="[doc-100 · Guide 2025-26 · p.3]",
    )
    q = "按 2026-27 学年简章，秋季 AlphaDept 申请截止日期是什么？"

    ok = "2026-27 学年秋季 AlphaDept 申请截止日期是 April 30, 2026 [1][2]。"
    assert check(ok, [s1, s2], question=q, condition_align=True) == []
    assert check_conditions(ok, [s1, s2], question=q).status == "supported"

    wrong = "2026-27 学年秋季 AlphaDept 申请截止日期是 April 30, 2025 [1][2]。"
    issues = check(wrong, [s1, s2], question=q, condition_align=True)
    assert any(i.kind == "version_mismatch" for i in issues)

    compare_ok = "2025-26 学年截止为 April 30, 2025 [2]，而 2026-27 学年截止为 April 30, 2026 [1]。"
    assert check(compare_ok, [s1, s2], question=q, condition_align=True) == []


# ---------- 5. 校历多分组头（无管道符项目符号 + 跨学期切换 + 无冒号短行） ----------

def test_bullet_calendar_semester_header_switching():
    cal = (
        "[AlphaDept / Year 2]\n"
        "Semestre d'automne / Autumn Semester\n"
        "• Début des cours / Classes start: 07/09/2026\n"
        "• Vacances de la Toussaint: 26/10/2026\n"
        "• Vacances de Noël: 21/12/2026\n"
        "• Fin des cours / Classes end: 15/01/2027\n"
        "Semestre de printemps / Spring Semester\n"
        "• Début des cours / Classes start: 01/02/2027\n"
        "• Fin des cours / Classes end: 25/06/2027"
    )
    src = [_src(1, cal, citation="[cal-2026 · Academic Calendar 2026-27 · p.2]")]

    q_spring = "AlphaDept 二年级春季学期什么时候开学？"
    assert check("春季学期于 2027 年 2 月 1 日开学 [1]。", src, question=q_spring, condition_align=True) == []
    issues = check("春季学期于 2026 年 9 月 7 日开学 [1]。", src, question=q_spring, condition_align=True)
    assert [i.kind for i in issues] == ["condition_mismatch"]

    q_xmas = "AlphaDept 二年级圣诞假期什么时候开始？"
    assert check("圣诞假期从 2026 年 12 月 21 日开始 [1]。", src, question=q_xmas, condition_align=True) == []
    issues_hol = check("圣诞假期从 2026 年 10 月 26 日开始 [1]。", src, question=q_xmas, condition_align=True)
    assert [i.kind for i in issues_hol] == ["condition_mismatch"]


def test_colonless_calendar_lines_and_semester_numbers():
    cal = (
        "BetaSchool - Year 1\n"
        "S5\n"
        "Rentrée 04/09/2026\n"
        "Examens 12/01/2027\n"
        "S6\n"
        "Rentrée 08/02/2027\n"
        "Examens 18/06/2027"
    )
    src = [_src(1, cal, citation="[cal-902 · Calendar 2026-27 · p.4]")]
    q = "BetaSchool 一年级 S6 考试是什么时候？"
    assert check("S6 考试日期是 18/06/2027 [1]。", src, question=q, condition_align=True) == []
    issues = check("S6 考试日期是 12/01/2027 [1]。", src, question=q, condition_align=True)
    assert [i.kind for i in issues] == ["condition_mismatch"]


# ---------- 6. 近似日期与中英文紧邻边界 ----------

def test_near_date_with_cjk_adjacent_english_month():
    table = (
        "SPRING SEMESTER | End of the semester | AlphaSchool | Year 1 | June 25, 2027\n"
        "SPRING SEMESTER | Start of the semester | AlphaSchool | Year 1 | February 15, 2027"
    )
    src = [_src(1, table)]
    q = "春季 AlphaSchool 1年级的结束日期是什么？"
    assert check("春季 AlphaSchool 1年级的结束日期是June 25, 2027 [1]。", src, question=q, condition_align=True) == []
    issues = check("春季 AlphaSchool 1年级的结束日期是June 28, 2027 [1]。", src, question=q, condition_align=True)
    assert any(i.kind == "not_in_cited" for i in issues)


# ---------- 7. 跨语言非数值保护与严格 indeterminate 状态 ----------

def test_cross_lingual_translation_protected_and_marked_indeterminate():
    # Codex 反例：法语证据 + 英语正确翻译回答，绝不误报，且状态为 indeterminate
    kv_fr = _src(1, "Library | rez-de-chaussée", citation="[doc-lib · Guide · p.1]")
    res = check_conditions("It is on the ground floor [1].", [kv_fr], question="Where is the library?")
    assert res.issues == []
    assert res.status == "indeterminate"
    assert check("It is on the ground floor [1].", [kv_fr], question="Where is the library?", condition_align=True) == []

    # 法语证据 + 中文意译，不误报且为 indeterminate
    kv_sec = _src(1, "Défibrillateur | près de la cafétéria étudiants", citation="[sec-1 · Safety – NorthCampus · p.1]")
    q_zh = "NorthCampus 校区除颤器在哪里？"
    res_zh = check_conditions("NorthCampus 校区的除颤器位于学生食堂附近 [1]。", [kv_sec], question=q_zh)
    assert res_zh.issues == []
    assert res_zh.status == "indeterminate"

    # 同语言（法语证据 + 法语原文一致）：supported
    res_same_ok = check_conditions("NorthCampus 校区的除颤器位于 près de la cafétéria étudiants [1]。", [kv_sec], question=q_zh)
    assert res_same_ok.issues == []
    assert res_same_ok.status == "supported"

    # 同语言（法语证据 + 法语明显另一地点）：mismatch
    res_same_bad = check_conditions("NorthCampus 校区的除颤器位于 au bât. F de la résidence de Vinci [1]。", [kv_sec], question=q_zh)
    assert [i.kind for i in res_same_bad.issues] == ["condition_mismatch"]
    assert res_same_bad.status == "mismatch"


def test_unstructured_prose_and_incomplete_evidence_are_indeterminate():
    prose = _src(1, "The registration fee is 105 euros for the 2025-26 academic year. Exchange students are exempt.")
    res_prose = check_conditions("2025-26 学年注册费为 105 欧元 [1]。", [prose], question="注册费多少钱？")
    assert res_prose.issues == []
    assert res_prose.status == "indeterminate"

    table = (
        "SPRING SEMESTER | Start of the semester | BetaSchool | Year 4 | February 1, 2027\n"
        "SPRING SEMESTER | End of the semester | BetaSchool | Year 4 | June 20, 2027"
    )
    q = "春季 GammaSchool 4年级的开学日期是什么？"
    ans = "资料中未写明 GammaSchool 的开学日期，仅列出了 BetaSchool 的安排为 February 1, 2027 [1]。"
    assert check(ans, [_src(1, table)], question=q, condition_align=True) == []


def test_multi_clause_answer_with_background_clause_protected():
    cal = (
        "[G1 / Year 1] Semestre d'automne / Autumn Semester "
        "• Début des cours / Classes start: 07/09/2026 "
        "• Fin des cours / Classes end: 13/01/2027 "
        "• Contrôles bloqués tronc commun / Core curriculum fixed exams: 14 & 15/01/2027"
    )
    src = [_src(1, cal, citation="[cal-1 · Academic Calendar 2026-27 · G1 / Year 1 · p.1]")]
    q = "G1 的核心课程统考是哪两天？"
    ans = (
        "G1 核心课程统考在 2027 年 1 月 14 日和 15 日 [1]。"
        "秋季学期课程于 2027 年 1 月 13 日结束，统考紧接着在 14、15 日进行 [1]。"
    )
    assert check(ans, src, question=q, condition_align=True) == []


# ---------- 8. 零新增模型调用对照（模拟 chat_json，覆盖 legacy / graph / agent） ----------

def test_zero_extra_llm_calls_across_legacy_graph_agent(monkeypatch):
    hit = _make_hit(
        "SPRING SEMESTER | Start of the semester | AlphaSchool | Year 4 | February 3, 2027\n"
        "SPRING SEMESTER | Start of the semester | BetaSchool | Year 4 | February 1, 2027"
    )
    q = "2026-27 学年春季 AlphaSchool 4年级的开学日期是什么？"
    monkeypatch.setattr("app.answer.has_key", lambda role="answer": True)
    monkeypatch.setattr("app.agent.graph.has_key", lambda role="answer": True)

    def run_all_engines(answer_text: str, *, cond: bool, expect_calls: int):
        counts = {}
        outputs = {}
        for engine in ("legacy", "graph", "agent"):
            call_count = 0

            def fake_chat_json(prompt, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    return {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [], "found": True, "answer": answer_text}
                # 仅在原规则本就要触发重写时才会走到第 2 次
                return {"sufficiency": "full", "missing": [], "missing_core": False, "missing_queries": [], "need": [], "found": True, "answer": "春季 AlphaSchool 4年级的开学日期是 February 3, 2027 [1]。"}

            monkeypatch.setattr("app.answer.chat_json", fake_chat_json)
            if engine == "legacy":
                ans = answer_verified(q, [hit], v1=False, v23=True, condition_align=cond)
            elif engine == "graph":
                ans = answer_graph(q, [hit], v1=False, v23=True, condition_align=cond)
            else:
                tctx = ToolCtx(
                    conn=None,
                    index=None,
                    get_embedder=lambda: None,
                    model="m",
                    question=q,
                    rewrite=Rewrite(q, [], "none"),
                    context=[hit],
                    include_private=False,
                    has_vectors=False,
                    versions=False,
                    as_of=None,
                )
                ans = answer_agent(q, [hit], tctx, v1=False, v23=True, condition_align=cond)
            assert call_count == expect_calls, f"{engine} (cond={cond}) expected {expect_calls} calls, got {call_count}"
            counts[engine] = call_count
            outputs[engine] = ans
        return counts, outputs

    # 场景 A：仅新增规则报警（原规则无报警）-> 三条路径开关两侧均严格 1 次调用（0 新增调用），且开启后保留具体警告不拒答
    wrong_cond_only = "春季 AlphaSchool 4年级的开学日期是 February 1, 2027 [1]。"
    c_off, out_off = run_all_engines(wrong_cond_only, cond=False, expect_calls=1)
    c_on, out_on = run_all_engines(wrong_cond_only, cond=True, expect_calls=1)
    assert c_off == c_on == {"legacy": 1, "graph": 1, "agent": 1}
    for engine in ("legacy", "graph", "agent"):
        assert out_off[engine].verify["issues_left"] == []
        assert out_on[engine].found is True
        assert any(i["kind"] == "condition_mismatch" for i in out_on[engine].verify["issues_left"])
        assert any("可能与问题条件不符" in w for w in out_on[engine].warnings)

    # 场景 B：原规则本来就要重写（同时存在编造金额 999 欧元与条件错配）-> 复用原有 2 次预算，不新增额外调用
    wrong_both = "春季 AlphaSchool 4年级的开学日期是 February 1, 2027，报名费 999 欧元 [1]。"
    c_off2, _ = run_all_engines(wrong_both, cond=False, expect_calls=2)
    c_on2, out_on2 = run_all_engines(wrong_both, cond=True, expect_calls=2)
    assert c_off2 == c_on2 == {"legacy": 2, "graph": 2, "agent": 2}
    for engine in ("legacy", "graph", "agent"):
        assert out_on2[engine].verify.get("rewritten") is True
        assert out_on2[engine].verify["issues_left"] == []


# ---------- 9. AskOptions 位置兼容性与多轮首问/追问恢复配置传播 ----------

def test_ask_options_positional_compatibility():
    opts = AskOptions(6, False, True, "hybrid", True, True, False, date(2026, 3, 1), True, True, "all", True, "graph")
    assert opts.engine == "graph"
    assert opts.condition_align is False
    opts_on = AskOptions(6, False, True, "hybrid", True, True, False, date(2026, 3, 1), True, True, "all", True, "graph", True)
    assert opts_on.condition_align is True


def test_multiturn_first_turn_and_clarify_resume_propagate_condition_align(monkeypatch):
    from app.agent import chat as chat_mod

    seen_opts: list[tuple[str, bool]] = []
    hit = _make_hit("SPRING SEMESTER | Start of the semester | AlphaSchool | Year 4 | February 3, 2027")

    def fake_prepare(conn, index, get_embedder, model, q, opts, **kw):
        seen_opts.append(("prepare", opts.condition_align))
        return Prepared(question=q, rewrite=Rewrite(q, [], "none"), hits=[hit], mode="bm25", timing_retrieve=0.01)

    def fake_answer_prepared(conn, index, get_embedder, model, prepared, opts, **kw):
        from app.agent.run import AskResult
        seen_opts.append(("answer", opts.condition_align))
        ans = Answer(text="February 3, 2027 [1].", found=True, sources=[])
        return AskResult(ans, prepared.rewrite, prepared.hits, prepared.mode, {"retrieve": 0.01, "generate": 0.01})

    monkeypatch.setattr(chat_mod, "prepare_question", fake_prepare)
    monkeypatch.setattr(chat_mod, "answer_prepared", fake_answer_prepared)

    for flag in (False, True):
        seen_opts.clear()
        svc = ChatService()
        opts = AskOptions(k=6, include_private=False, has_vectors=False, condition_align=flag)

        # 1) 首问直接作答：验证开关传入 prepare 与 answer_prepared
        out1 = svc.send_message(
            None, None, lambda: None, "m",
            "AlphaSchool 4年级春季开学时间？",
            opts,
            index_epoch=1,
            enable_clarify=True,
            gate_fn=lambda *a, **k: None,
        )
        assert out1.status == "completed"
        assert ("prepare", flag) in seen_opts and ("answer", flag) in seen_opts

        # 2) 首问触发追问 + 恢复追问：验证恢复阶段同样传递 condition_align
        seen_opts.clear()
        svc2 = ChatService()
        gate_calls = {"n": 0}

        def gate_then_pass(*a, **k):
            gate_calls["n"] += 1
            if gate_calls["n"] == 1:
                return {
                    "slot": "school",
                    "question": "Which school?",
                    "options": [
                        {"value": "AlphaSchool", "label": "AlphaSchool"},
                        {"value": "all", "label": "All"},
                    ],
                }
            return None

        paused = svc2.send_message(
            None, None, lambda: None, "m",
            "春季开学时间是什么时候？",
            opts,
            index_epoch=1,
            enable_clarify=True,
            gate_fn=gate_then_pass,
        )
        assert paused.status == "clarify"
        assert paused.pending_id
        seen_opts.clear()
        resumed = svc2.resume_clarify(
            None, None, lambda: None, "m",
            session_id=paused.session_id,
            pending_id=paused.pending_id,
            choice="AlphaSchool",
            opts=opts,
            index_epoch=1,
            gate_fn=gate_then_pass,
        )
        assert resumed.status == "completed"
        assert ("answer", flag) in seen_opts


# ---------- 10. 离线回放误拒统计合成测试（新增误拒、原拒答恢复、相互抵消与未测单列） ----------

def test_replay_subset_false_refusal_summary_handles_offset_and_unmeasured():
    from evals.t12_replay import _summarize_public_subset

    per_q = {
        # q1: 新增误拒（旧 found=True -> 新 found=False）
        "q1": {
            "measured": True, "old_found": True, "new_found": False, "answer_changed": True,
            "old_alarm": False, "new_alarm": True, "old_llm_calls": 1, "new_llm_calls": 1,
            "align_status": "mismatch",
        },
        # q2: 原拒答恢复（旧 found=False -> 新 found=True），与 q1 净差为 0 但不得抵消新增误拒计数
        "q2": {
            "measured": True, "old_found": False, "new_found": True, "answer_changed": True,
            "old_alarm": True, "new_alarm": False, "old_llm_calls": 1, "new_llm_calls": 1,
            "align_status": "supported",
        },
        # q3: 正常作答不变
        "q3": {
            "measured": True, "old_found": True, "new_found": True, "answer_changed": False,
            "old_alarm": False, "new_alarm": False, "old_llm_calls": 1, "new_llm_calls": 1,
            "align_status": "indeterminate",
        },
        # q4: 无法测量（明确单列 unmeasured）
        "q4": {
            "measured": False, "unmeasured_reason": "empty_sources_or_answer",
            "align_status": "indeterminate",
        },
    }
    summary = _summarize_public_subset(["q1", "q2", "q3", "q4"], per_q)
    assert summary["denominator"] == 4
    assert summary["measured_count"] == 3
    assert summary["unmeasured_count"] == 1
    assert summary["unmeasured_qids"] == ["q4"]
    # 即使净差 net_refusal_delta == 0，逐题新增误拒与原拒答恢复均独立保留，绝不相互抵消
    assert summary["added_false_refusal_count"] == 1
    assert summary["added_false_refusal_qids"] == ["q1"]
    assert summary["recovered_refusal_count"] == 1
    assert summary["recovered_refusal_qids"] == ["q2"]
    assert summary["net_refusal_delta"] == 0
    assert summary["added_alarm_qids"] == ["q1"]
    assert summary["removed_alarm_qids"] == ["q2"]
    assert summary["old_llm_calls_total"] == 3
    assert summary["new_llm_calls_total"] == 3
    assert summary["extra_llm_calls_total"] == 0


# ---------- 11. T12 限时小修四项回归（多学院归属、模糊日期、部分核实、无猜测建议日期） ----------

def test_multi_school_shared_citation_does_not_mask_entity_attribution():
    # 引用标题和正文前缀同时列出多个学院名（完全使用虚构学院名），仍能准确区分目标学院归属
    text = (
        "[Tableau : 列1 / AlphaDept / BetaDept / GammaDept] "
        "列1: SPRING SEMESTER … "
        "列1: Start of the semester | "
        "AlphaDept: February 8, 2027 (Year 1) January 13, 2027 (Year 2) | "
        "BetaDept: January 25, 2027 (Year 3) February 3, 2027 (Year 4) | "
        "GammaDept: February 1, 2027 (Year 3, 4 & 5)"
    )
    src = [_src(1, text, citation="Guide · Tableau : 列1 / AlphaDept / BetaDept / GammaDept")]
    q = "BetaDept 四年级春季开学日？"

    res_bad = check_conditions("BetaDept 四年级春季开学日为 February 1, 2027 [1]。", src, question=q)
    assert res_bad.status == "mismatch"
    assert [i.kind for i in res_bad.issues] == ["condition_mismatch"]
    assert "February 3, 2027" in res_bad.issues[0].detail

    res_ok = check_conditions("BetaDept 四年级春季开学日为 February 3, 2027 [1]。", src, question=q)
    assert res_ok.status == "supported" and res_ok.issues == []


def test_fuzzy_dates_check_month_and_period_not_only_year():
    table = (
        "SPRING SEMESTER | End of the semester | AlphaDept | Year 5 | Early September, 2027\n"
        "SPRING SEMESTER | End of the semester | BetaDept | Year 3 | End of September, 2027"
    )
    src = [_src(1, table)]
    q = "AlphaDept 五年级春季结束时间？"

    # 月初 vs 月底：明确冲突，绝不因年份 2027 一致判支持
    res_bad = check_conditions("AlphaDept 五年级于 End of September, 2027 结束 [1]。", src, question=q)
    assert res_bad.status == "mismatch"
    assert [i.kind for i in res_bad.issues] == ["condition_mismatch"]
    assert "Early September, 2027" in res_bad.issues[0].detail

    # 中/法对应表达：9月初 / début septembre 2027 -> 支持；9月底 / fin septembre 2027 -> 冲突
    assert check_conditions("AlphaDept 五年级于 2027 年 9 月初结束 [1]。", src, question=q).status == "supported"
    assert check_conditions("AlphaDept 五年级于 début septembre 2027 结束 [1]。", src, question=q).status == "supported"
    assert check_conditions("AlphaDept 五年级于 fin septembre 2027 结束 [1]。", src, question=q).status == "mismatch"

    # 证据仅写月份无时段、回答写具体时段 -> 保守无法判断，不误判支持
    vague_src = [_src(1, "SPRING SEMESTER | End of the semester | AlphaDept | Year 5 | September, 2027\nSPRING SEMESTER | End of the semester | BetaDept | Year 3 | August, 2027")]
    res_vague = check_conditions("AlphaDept 五年级于 End of September, 2027 结束 [1]。", vague_src, question=q)
    assert res_vague.status == "indeterminate" and res_vague.issues == []


def test_partial_verification_distinguished_from_full_support_and_prose_ignored():
    s1 = _src(
        1,
        "SPRING SEMESTER | Start of the semester | AlphaDept | Year 4 | February 3, 2027\n"
        "SPRING SEMESTER | Start of the semester | BetaDept | Year 4 | February 1, 2027",
    )
    s2 = _src(2, "Registration notice: February 8, 2027.")
    q = "AlphaDept 四年级春季开学和报到日期？"

    # 第一句已核实，第二句无学院年级无法核实 -> partial（绝非 supported），且保留未核实明细
    res_part = check_conditions(
        "AlphaDept 四年级于 February 3, 2027 开学 [1]。报到日是 February 8, 2027 [2]。",
        [s1, s2],
        question=q,
    )
    assert res_part.status == "partial"
    assert res_part.issues == []
    assert res_part.verified_claims == 1
    assert len(res_part.unverified_claims) == 1
    assert res_part.unverified_claims[0]["value"] == "February 8, 2027"

    # 普通连接词/说明句不影响全部精确事实已核实的 supported 状态
    res_full = check_conditions(
        "根据当前资料说明如下：AlphaDept 四年级于 February 3, 2027 开学 [1]。",
        [s1],
        question="AlphaDept 四年级春季开学日？",
    )
    assert res_full.status == "supported" and res_full.unverified_claims == []


def test_conflict_without_matching_record_gives_no_guessed_suggestion_date():
    # AlphaDept 只有 Year 3/4，没有 Year 1；BetaDept 有 Year 1 (February 8, 2027)
    table = (
        "SPRING SEMESTER | Start of the semester | AlphaDept | Year 4 | February 3, 2027\n"
        "SPRING SEMESTER | Start of the semester | AlphaDept | Year 3 | January 25, 2027\n"
        "SPRING SEMESTER | Start of the semester | BetaDept | Year 1 | February 8, 2027"
    )
    q = "AlphaDept 一年级春季开学日？"
    res = check_conditions("AlphaDept 一年级于 January 25, 2027 开学 [1]。", [_src(1, table)], question=q)
    assert res.status == "mismatch"
    assert len(res.issues) == 1
    assert "February 8, 2027" not in res.issues[0].detail
    assert "未能唯一确认同时满足全部条件的适用记录" in res.issues[0].detail


def test_public_repair_examples_regression_if_present():
    p = Path("out/t12-public-repair/examples.json")
    if not p.exists():
        return
    examples = json.loads(p.read_text())["examples"]
    by_case = {ex["case"]: ex["input"] for ex in examples}

    # 跨列 & 跨列（横向合并） -> mismatch，不得支持
    for name in ("跨列", "跨列（横向合并）"):
        inp = by_case[name]
        res = check_conditions(inp["answer"], inp["sources"], question=inp["question"])
        assert res.status == "mismatch" and res.issues

    # 时段 -> mismatch，不得支持
    inp_t = by_case["时段"]
    res_t = check_conditions(inp_t["answer"], inp_t["sources"], question=inp_t["question"])
    assert res_t.status == "mismatch" and res_t.issues

    # 部分 -> partial，保留未核实项，不得标 supported
    inp_p = by_case["部分"]
    res_p = check_conditions(inp_p["answer"], inp_p["sources"], question=inp_p["question"])
    assert res_p.status == "partial" and not res_p.issues and len(res_p.unverified_claims) == 1

    # 建议 & 建议（横向合并） -> mismatch 且不得给出 ENSCL 的 February 8, 2027
    for name in ("建议", "建议（横向合并）"):
        inp = by_case[name]
        res = check_conditions(inp["answer"], inp["sources"], question=inp["question"])
        assert res.status == "mismatch" and res.issues
        assert all("February 8, 2027" not in iss.detail for iss in res.issues)

    # 正例 -> supported，无误报
    inp_ok = by_case["正例"]
    res_ok = check_conditions(inp_ok["answer"], inp_ok["sources"], question=inp_ok["question"])
    assert res_ok.status == "supported" and res_ok.issues == []


# ---------- 12. 复核返修回归：目标学院缺席、缺年级/歧义年级不误建议、真实入口保留 partial 明细 ----------

def test_missing_school_missing_grade_and_ambiguous_grade_guards():
    def run_tbl(school: str, grade: str, val: str, rows: list[str]):
        topic = f"{school} {grade}春季开学日"
        text = "\n".join("SPRING SEMESTER | Start of the semester | " + r for r in rows)
        return check_conditions(
            f"{topic}为 {val} [1]。",
            [_src(1, text, citation="公开简章")],
            question=f"{topic}？",
        )

    # 1) 目标学院完全缺席多学院表 -> 不得仅凭年级/日期判 supported
    r_miss = run_tbl("GAMMA", "三年级", "February 8, 2027", [
        "ALPHA | Year 2 | February 3, 2027",
        "BETA | Year 3 | February 8, 2027",
    ])
    assert r_miss.status != "supported"

    # 2) 问题明确指定年级，目标学院记录缺年级 -> 报冲突但不建议该缺年级日期
    r_no_grade = run_tbl("ALPHA", "三年级", "February 8, 2027", [
        "ALPHA | February 3, 2027",
        "BETA | Year 3 | February 8, 2027",
    ])
    assert r_no_grade.status == "mismatch" and r_no_grade.issues
    assert all("February 3, 2027" not in i.detail for i in r_no_grade.issues)

    # 3) 问题未指定年级，目标学院不同年级有多个日期 -> 报冲突但不给未经区分的多个建议日期
    r_ambig = run_tbl("ALPHA", "", "February 8, 2027", [
        "ALPHA | Year 2 | February 3, 2027",
        "ALPHA | Year 3 | February 5, 2027",
        "BETA | Year 3 | February 8, 2027",
    ])
    assert r_ambig.status == "mismatch" and r_ambig.issues
    assert all("February 3, 2027" not in i.detail and "February 5, 2027" not in i.detail for i in r_ambig.issues)

    # 4) 正例：学院、年级、事项、日期全部匹配 -> supported 且无报警
    r_ok = run_tbl("ALPHA", "三年级", "February 5, 2027", [
        "ALPHA | Year 2 | February 3, 2027",
        "ALPHA | Year 3 | February 5, 2027",
        "BETA | Year 3 | February 8, 2027",
    ])
    assert r_ok.status == "supported" and not r_ok.issues


def test_real_entry_preserves_partial_verification_details_without_extra_llm_call(monkeypatch):
    from app.agent.run import Prepared, answer_prepared

    h1 = _make_hit(
        "SPRING SEMESTER | Start of the semester | AlphaDept | Year 4 | February 3, 2027\n"
        "SPRING SEMESTER | Start of the semester | BetaDept | Year 4 | February 1, 2027"
    )
    h2 = Hit(
        chunk_id="c-2",
        score=0.9,
        text="Registration notice: February 8, 2027.",
        lang="en",
        doc_id="custom-002",
        title="Notice",
        path=["Notice"],
        page=1,
        version=None,
        effective_from=None,
        validity="current",
        access="public",
        source_url="",
        section_id="sec-2",
    )
    q = "AlphaDept 四年级春季开学和报到日期？"
    ans_text = "AlphaDept 四年级于 February 3, 2027 开学 [1]。报到日是 February 8, 2027 [2]。"

    monkeypatch.setattr("app.answer.has_key", lambda role="answer": True)
    calls = {"n": 0}

    def fake_chat_json(*a, **k):
        calls["n"] += 1
        return {"found": True, "answer": ans_text, "sufficiency": "full", "missing": []}

    monkeypatch.setattr("app.answer.chat_json", fake_chat_json)
    prepared = Prepared(question=q, rewrite=Rewrite(q, [q], "none"), hits=[h1, h2], mode="bm25", timing_retrieve=0.01)

    # 1) 默认关闭（condition_align=False）：不写入 condition_align，无新增警告
    calls["n"] = 0
    opts_off = AskOptions(k=6, include_private=False, has_vectors=False, v1=False, v23=True, engine="graph", condition_align=False)
    res_off = answer_prepared(None, None, lambda: None, "m", prepared, opts_off)
    assert calls["n"] == 1
    assert res_off.answer.found is True
    assert "condition_align" not in res_off.answer.verify
    assert res_off.answer.warnings == []

    # 2) 开启（condition_align=True）：保留 partial 状态与未核实明细，不计为冲突，不触发额外模型调用或拒答
    calls["n"] = 0
    opts_on = AskOptions(k=6, include_private=False, has_vectors=False, v1=False, v23=True, engine="graph", condition_align=True)
    res_on = answer_prepared(None, None, lambda: None, "m", prepared, opts_on)
    assert calls["n"] == 1
    assert res_on.answer.found is True
    assert res_on.answer.verify["issues_left"] == []
    align = res_on.answer.verify["condition_align"]
    assert align["status"] == "partial"
    assert align["verified_claims"] == 1 and align["checked_claims"] == 2
    assert len(align["unverified_claims"]) == 1
    assert align["unverified_claims"][0]["value"] == "February 8, 2027"
    assert any("待核实" in w and "February 8, 2027" in w for w in res_on.answer.warnings)


def test_ordinary_english_and_french_phrasing_not_flagged_as_missing_school():
    from app.verify import check_with_meta

    src = [
        _src(
            1,
            "SPRING SEMESTER | Nomination deadline | ALPHA | October 15, 2026\n"
            "SPRING SEMESTER | Nomination deadline | BETA | October 15, 2026",
            citation="Public exchange table",
        )
    ]
    cases = [
        ("When is the spring nomination deadline?", "The spring nomination deadline is October 15, 2026 [1]."),
        ("When is the spring nomination deadline?", "For the spring intake, the nomination deadline is October 15, 2026 [1]."),
        ("When is the spring nomination deadline?", "The published schedule confirms the spring nomination deadline is October 15, 2026 [1]."),
        ("Quelle est la date limite de nomination pour le semestre de printemps ?", "La date limite de nomination pour le semestre de printemps est le 15 octobre 2026 [1]."),
    ]
    for q, ans in cases:
        issues, meta = check_with_meta(ans, src, question=q, condition_align=True)
        assert not issues and meta is not None and meta["status"] != "mismatch", (q, ans, issues, meta)

    # 明确指定缺席专有学院时，仍不得误判为 supported（保守返回 indeterminate）
    issues_miss, meta_miss = check_with_meta(
        "GAMMA spring nomination deadline is October 15, 2026 [1].",
        src,
        question="When is the GAMMA spring nomination deadline?",
        condition_align=True,
    )
    assert meta_miss is not None and meta_miss["status"] == "indeterminate"
    assert not issues_miss
