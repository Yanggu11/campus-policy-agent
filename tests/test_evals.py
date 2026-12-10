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
    docs = {"cl-071": {"access": "public", "sections": {"cl-071#a": normalize("the amount is €105")}},
            "cl-070": {"access": "public", "sections": {"cl-070#a": normalize("le montant est de 105 €, the amount is €105")}},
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
