"""评测工具的测试：证据片段匹配和分数计算（不连数据库）。"""
from types import SimpleNamespace as H

from evals.check import check
from evals.common import group_ranks, load, normalize, retrieval_scores

HITS = [H(doc_id="cl-071", text="[CVEC] For 2025/2026, the amount is €105."),
        H(doc_id="cl-030", text="Le  contrat de travail signé avec l’entreprise peut aller de 12 à 14 mois"),
        H(doc_id="cl-090", text="COMPOSEZ LE 333* ou (0) 03 20 33 53 53")]


def test_normalize_quotes_case_and_spaces():
    assert normalize("L’Entreprise   peut aller") == "l'entreprise peut aller"


def test_group_ranks_any_within_group_all_across_groups():
    ev = [[{"doc_id": "cl-070", "quote": "105 €"}, {"doc_id": "cl-071", "quote": "THE AMOUNT is €105"}],
          [{"doc_id": "cl-030", "quote": "contrat de travail signé avec l'entreprise"}],
          [{"doc_id": "cl-050", "quote": "333"}]]                       # 文档不对，即使文字相同也不算
    assert group_ranks(ev, HITS) == [1, 2, None]


def test_retrieval_scores():
    s = retrieval_scores([1, 5])
    assert s["hit@1"] == 0 and s["hit@6"] == 1 and s["recall@6"] == 1 and s["rr"] == 1
    s = retrieval_scores([2, None])
    assert s["hit@6"] == 0 and s["recall@6"] == 0.5 and s["rr"] == 0.5


def test_check_flags_bad_items():
    ed = {"family_id": "cvec", "academic_year": "2025-26", "issued_on": None}      # 同一版次的两份副本
    docs = {"cl-071": ed | {"access": "public", "sections": {"cl-071#a": normalize("the amount is €105")}},
            "cl-070": ed | {"access": "public", "sections": {"cl-070#a": normalize("le montant est de 105 €, the amount is €105")}},
            "cl-072": {"access": "public", "family_id": "other", "academic_year": "2025-26", "issued_on": None,
                       "sections": {"cl-072#a": normalize("the amount is €105")}},              # 别的文件写着同一句
            "cl-112": {"access": "private", "sections": {"cl-112#a": "x"}},
            "cl-030": {"access": "public", "sections": {"cl-030#a": "stage 36 semaines", "cl-030#b": "stage 22 semaines"}}}
    base = {"split": "dev", "type": "fact", "lang": "zh", "question": "q", "answerable": True,
            "answer_points": ["p"], "author": "a", "reviewed": False}
    items = [
        base | {"id": "x1", "evidence": [[{"doc_id": "cl-071", "quote": "€106"}]]},
        base | {"id": "x2", "evidence": [[{"doc_id": "cl-112", "quote": "x"}]]},
        base | {"id": "x3", "type": "unanswerable", "evidence": []},
        base | {"id": "x4", "evidence": [[{"doc_id": "cl-030", "quote": "stage"}]]},             # 命中两个章节
        base | {"id": "x5", "evidence": [[{"doc_id": "cl-071", "quote": "the amount is €105"}]]},  # cl-070 也有，没列
        base | {"id": "x6", "evidence": [[{"doc_id": "cl-071", "quote": "the amount is €105"},
                                          {"doc_id": "cl-070", "quote": "the amount is €105"}]]},  # 列全了，通过
    ]
    errs = check(items, "dev", docs)
    assert any("x1" in e and "找不到" in e for e in errs)
    assert any("x2" in e and "不是公开文档" in e for e in errs)
    assert any("x3" in e and "不一致" in e for e in errs)
    assert any("x4" in e and "2 个章节" in e for e in errs)
    assert any("x5" in e and "漏列" in e and "cl-070" in e for e in errs)
    assert not any("cl-072" in e for e in errs)          # 原文相同、但不是同一版次：不强制列
    assert not any(e.startswith("x6") for e in errs)


def test_dev_set_is_well_formed_offline():
    # 不连数据库也能检查的部分：字段、题型、answerable 一致
    items = load("dev")
    assert len({i["id"] for i in items}) == len(items)
    assert all((i["type"] == "unanswerable") != i["answerable"] for i in items)


# ---------- 回答评判（evals/run_answer.py）----------

from evals.run_answer import evidence_cited, judge_prompt, score_item, summarize  # noqa: E402

ITEM = {"id": "a", "answerable": True, "answer_points": ["105 欧元", "2025/26 学年"],
        "evidence": [[{"doc_id": "cl-071", "quote": "the amount is €105"}]]}
UNANS = {"id": "u", "answerable": False, "answer_points": [], "evidence": []}
SRC = [{"n": 1, "doc_id": "cl-071", "citation": "[cl-071 · Tuition fees]", "text": "[CVEC] For 2025/2026, the amount is €105."}]


def test_evidence_cited_needs_doc_and_quote():
    assert evidence_cited(ITEM["evidence"], SRC) == 1.0
    assert evidence_cited(ITEM["evidence"], [{"n": 1, "doc_id": "cl-070", "text": SRC[0]["text"]}]) == 0.0


def test_score_item_counts_supported_and_uncited_claims():
    judge = {"claims": [{"citations": [1], "supported": True}, {"citations": [1], "supported": False},
                        {"citations": [], "supported": None}],
             "points": [{"covered": True}, {"covered": False}]}
    s = score_item(ITEM, {"found": True, "sources": SRC, "judge": judge})
    assert (s["claims"], s["supported"], s["uncited"], s["points"]) == (2, 1, 1, 0.5)


def test_false_refusal_scores_zero_and_summary_rates():
    s_ref = score_item(ITEM, {"found": False, "sources": [], "judge": None})
    s_unans = score_item(UNANS, {"found": False, "sources": []})
    assert s_ref["refused"] and s_ref["points"] == 0
    summ = summarize([ITEM, UNANS], {"a": s_ref, "u": s_unans}, [1.0, 3.0])
    assert summ["refusal_rate"] == 1.0 and summ["false_refusal_rate"] == 1.0 and summ["citation_precision"] is None


def test_judge_prompt_lists_sources_and_points():
    p = judge_prompt("CVEC 多少钱", "105 欧元 [1]。", SRC, ITEM["answer_points"])
    # 评判要看到出处（文档标题），和生成时一致
    assert "[1] 出处：[cl-071 · Tuition fees]\n[CVEC]" in p and "- 105 欧元" in p


def test_judge_failure_left_out_of_averages():
    # 评判失败的题不算 0 分：从要点覆盖、引用正确率的平均里拿掉，单独报数量
    good = score_item(ITEM, {"found": True, "sources": SRC,
                             "judge": {"claims": [{"citations": [1], "supported": True}], "points": [{"covered": True}] * 2}})
    failed = score_item(dict(ITEM, id="b"), {"found": True, "sources": SRC, "judge_error": "截断"})
    assert failed["judge_failed"] and not failed["refused"]
    summ = summarize([ITEM, dict(ITEM, id="b")], {"a": good, "b": failed}, [1.0, 1.0])
    assert summ["n_judge_failed"] == 1 and summ["point_coverage"] == 1.0 and summ["false_refusal_rate"] == 0.0


def test_ungrounded_claims_counted_on_refusals_and_unanswerable():
    # 无依据断言率：拒答时给的背景、none 题的回答也算；和漏拒率（只看 found）分开
    ok = score_item(ITEM, {"found": True, "sources": SRC, "judge": {
        "claims": [{"citations": [1], "supported": True, "grounded": True}], "points": [{"covered": True}] * 2}})
    bg = score_item(UNANS, {"found": False, "sources": SRC, "judge": {
        "claims": [{"citations": [1], "supported": True, "grounded": True},
                   {"citations": [], "supported": None, "grounded": False}], "points": []}})
    assert (bg["ground_claims"], bg["ungrounded"]) == (2, 1) and not bg["leaked"]
    summ = summarize([ITEM, UNANS], {"a": ok, "u": bg}, [1.0, 2.0], [0.5, 1.5], [2, 3])
    assert summ["ungrounded_claim_rate"] == 1 / 3 and summ["ungrounded_claim_rate_unanswerable"] == 0.5
    assert summ["n_ungrounded_answers"] == 1 and summ["llm_calls_mean"] == 2.5
    assert summ["latency_no_rewrite_p95"] is not None and summ["latency_mean"] == 1.5


def test_judge_prompt_shows_uncited_context_separately():
    p = judge_prompt("q", "a [1]。", SRC, [], uncited=[{"doc_id": "cl-001", "citation": "[cl-001 · X]", "text": "背景"}])
    assert "【系统看到但没有引用的资料】\n[U1] 出处：[cl-001 · X]\n背景" in p


def test_historical_empty_found_row_counted_as_generation_error_not_refusal_or_judge_failed(monkeypatch):
    """历史 found=True 但无实质正文的坏行应单列生成异常，不误计正常拒答、误拒或评判失败。"""
    from evals import run_answer as ra

    it_ok = dict(ITEM, id="ok", question="CVEC 多少钱？")
    it_empty = dict(ITEM, id="bad-empty", question="CVEC 多少钱？")
    it_cite = dict(ITEM, id="bad-cite", question="CVEC 多少钱？")
    it_missing_field = dict(ITEM, id="bad-missing-field", question="CVEC 多少钱？")
    it_ins = {"id": "bad-ins", "question": "CVEC 多少钱以及能否退款？", "answerable": False,
              "refuse_kind": "insufficient", "answer_points": ["105 欧元"], "missing_point": ["是否可退"],
              "evidence": ITEM["evidence"]}
    it_none = dict(UNANS, id="none-ok", question="校外地铁票多少钱？")
    items = [it_ok, it_empty, it_cite, it_missing_field, it_ins, it_none]

    base_lat = {"retrieve": 0.1, "generate": 0.2}
    rows = {
        "ok": {"question": "q", "answer": "CVEC 为 105 欧元 [1]，2025/26 学年适用 [1]。",
               "found": True, "sources": SRC, "latency": base_lat, "llm_calls": 1},
        "bad-empty": {"question": "q", "answer": "", "found": True, "sources": [], "latency": base_lat, "llm_calls": 1},
        "bad-cite": {"question": "q", "answer": "（[1]）", "found": True, "sources": SRC, "latency": base_lat, "llm_calls": 1},
        "bad-missing-field": {"question": "q", "found": True, "sources": [], "latency": base_lat, "llm_calls": 1},
        "bad-ins": {"question": "q", "answer": "[99]", "found": True, "sources": [], "latency": base_lat, "llm_calls": 1},
        "none-ok": {"question": "q", "answer": "资料中未找到相关依据。", "found": False, "sources": [],
                    "latency": base_lat, "llm_calls": 1},
    }

    judged_qs = []

    def fake_judge(question, answer, sources, points, **kw):
        judged_qs.append(answer)
        if points:
            return {"claims": [{"citations": [1], "supported": True, "grounded": True}],
                    "points": [{"covered": True} for _ in points]}
        return {"claims": [], "points": []}

    monkeypatch.setattr(ra, "judge", fake_judge)
    scores, summ = ra.judge_and_score(items, rows)

    # 仅正常有正文行进入评判，4 条历史空正文/缺 answer 字段坏行均跳过评判并单列 generation_error
    assert len(judged_qs) == 2
    for bad_id in ("bad-empty", "bad-cite", "bad-missing-field", "bad-ins"):
        assert scores[bad_id] == {"refused": False, "generation_error": True, "empty_answer": True}
    assert summ["n_generation_errors"] == 4
    assert summ["n_judge_failed"] == 0
    assert summ["false_refusal_rate"] == 0.0
    assert summ["refusal_rate"] == 1.0
    assert summ["miss_refusal_rate"] == 0.0
    assert summ["point_coverage"] == 1.0
    assert summ["citation_precision"] == 1.0

    # 直接调用 score_item 仍兼容省略 answer 字段的精简单测输入
    compact = score_item(ITEM, {"found": True, "sources": SRC, "judge": {
        "claims": [{"citations": [1], "supported": True}], "points": [{"covered": True}] * 2}})
    assert not compact.get("generation_error") and compact["points"] == 1.0
