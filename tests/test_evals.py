"""评测工具的测试：证据片段匹配和分数计算（不连数据库）。"""
from types import SimpleNamespace as H

import pytest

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


def test_judge_failure_counted_across_all_item_types_and_preserves_refusal_metrics(monkeypatch):
    """T16 二轮：无依据题拒答、有依据题误拒、有依据题正常作答各自评判失败，合计统计为 3；
    无需评判即可确定的拒答率/误拒率/误拒要点零分均保持正确，且四状态互斥完备。"""
    from app.llm import LLMError
    from evals import run_answer as ra

    base_lat = {"retrieve": 0.1, "generate": 0.2}
    insuf_item = {
        "id": "i-ref-fail",
        "question": "q",
        "answerable": False,
        "refuse_kind": "insufficient",
        "evidence": [[{"doc_id": "cl-001", "quote": "学费为 2000 欧元"}]],
        "answer_points": ["学费 2000"],
        "missing_point": ["缴费截止日期"],
    }
    insuf_ans_fail = dict(insuf_item, id="i-ans-fail")
    items = [
        dict(UNANS, id="n-ref-fail", question="q"),      # 无依据题拒答 + 评判失败
        dict(ITEM, id="a-ref-fail", question="q"),       # 有依据题误拒 + 评判失败（要点覆盖仍计 0）
        dict(ITEM, id="a-ans-fail", question="q"),       # 有依据题正常作答 + 评判失败
        dict(ITEM, id="a-ok", question="q"),             # 有依据题正常作答 + 评判成功
        dict(UNANS, id="n-not-run", question="q"),       # 无依据题拒答且空正文 -> 未执行评判
        dict(ITEM, id="g-err", question="q"),            # 生成失败
        insuf_item,                                      # insufficient 整题拒答 + 评判失败
        insuf_ans_fail,                                  # insufficient 作答 + 评判失败
    ]
    rows = {
        "n-ref-fail": {"question": "q", "answer": "资料中未找到相关规定。", "found": False, "sources": [],
                       "latency": base_lat, "llm_calls": 1},
        "a-ref-fail": {"question": "q", "answer": "资料不足，无法回答。", "found": False, "sources": [],
                       "latency": base_lat, "llm_calls": 1},
        "a-ans-fail": {"question": "q", "answer": "学费为 2000 欧元 [1]。", "found": True, "sources": SRC,
                       "latency": base_lat, "llm_calls": 1},
        "a-ok": {"question": "q", "answer": "学费 2000 且 10 月 1 日缴费 [1]。", "found": True, "sources": SRC,
                 "latency": base_lat, "llm_calls": 1},
        "n-not-run": {"question": "q", "answer": "", "found": False, "sources": [],
                      "latency": base_lat, "llm_calls": 1},
        "g-err": {"question": "q", "answer": "", "found": False, "error": "timeout", "sources": [],
                  "latency": base_lat, "llm_calls": 1},
        "i-ref-fail": {"question": "q", "answer": "资料不完整，拒答。", "found": False, "sources": [],
                       "latency": base_lat, "llm_calls": 1},
        "i-ans-fail": {"question": "q", "answer": "学费 2000 欧元 [1]。", "found": True, "sources": SRC,
                       "latency": base_lat, "llm_calls": 1},
    }

    # 先验证 Codex 复现的 3 题核心场景（1 无依据拒答 + 1 有依据误拒 + 1 有依据作答，全部评判失败）
    def always_fail(*args, **kwargs):
        raise LLMError("simulated judge failure")

    monkeypatch.setattr(ra, "judge", always_fail)
    core_items = items[:3]
    core_rows = {k: dict(rows[k]) for k in ("n-ref-fail", "a-ref-fail", "a-ans-fail")}
    core_scores, core_sum = ra.judge_and_score(core_items, core_rows)
    assert core_sum["n_judge_failed"] == 3
    assert core_sum["n_judge_succeeded"] == 0
    assert core_sum["n_judge_not_run"] == 0
    assert core_sum["n_generation_errors"] == 0
    assert core_sum["refusal_rate"] == 1.0          # n-ref-fail 正常拒答不受评判失败影响
    assert core_sum["miss_refusal_rate"] == 0.0
    assert core_sum["false_refusal_rate"] == 0.5    # a-ref-fail 误拒
    assert core_sum["point_coverage"] == 0.0        # a-ref-fail 误拒计 0，a-ans-fail 评判失败排除
    assert core_scores["a-ref-fail"]["points"] == 0.0 and core_scores["a-ref-fail"]["judge_failed"] is True
    assert "points" not in core_scores["a-ans-fail"] and core_scores["a-ans-fail"]["judge_failed"] is True

    # 再验证完整 8 题混合四状态场景
    def mixed_judge(question, answer, sources, points, **kw):
        if "10 月 1 日" in answer:
            return {"claims": [{"text": "t", "citations": [1], "supported": True, "grounded": True}],
                    "points": [{"point": p, "covered": True} for p in points]}
        raise LLMError("simulated judge failure")

    monkeypatch.setattr(ra, "judge", mixed_judge)
    full_rows = {k: dict(v) for k, v in rows.items()}
    scores, summ = ra.judge_and_score(items, full_rows)

    assert summ["n_generation_errors"] == 1         # g-err
    assert summ["n_judge_not_run"] == 1             # n-not-run
    assert summ["n_judge_succeeded"] == 1           # a-ok
    assert summ["n_judge_failed"] == 5              # n-ref-fail, a-ref-fail, a-ans-fail, i-ref-fail, i-ans-fail
    assert (summ["n_generation_errors"] + summ["n_judge_not_run"]
            + summ["n_judge_succeeded"] + summ["n_judge_failed"]) == len(items)
    assert summ["refusal_rate"] == 1.0              # n-ref-fail + n-not-run 全部正确拒答
    assert summ["miss_refusal_rate"] == 0.0         # leak_pool: n-ref-fail, n-not-run, i-ref-fail（i-ans-fail 评判失败排除）
    assert summ["false_refusal_rate"] == 2 / 5      # ans(5): a-ref-fail, a-ans-fail, a-ok, i-ref-fail, i-ans-fail；误拒 2 题
    assert summ["point_coverage"] == pytest.approx(1 / 3)  # point_pool(3): a-ref-fail(0) + a-ok(1) + i-ref-fail(0)
    assert scores["i-ref-fail"]["leaked"] is False and scores["i-ref-fail"]["points"] == 0.0
    assert "leaked" not in scores["i-ans-fail"] and "points" not in scores["i-ans-fail"]


def test_judge_checker_validates_claims_and_missing_strictly():
    """T16 二轮：judge_checker 严格校验 claims、citations、grounded、supported 和 missing。"""
    from evals.run_answer import judge_checker

    chk = judge_checker(["p1"], ["m1", "m2"])
    ok_pts = [{"point": "p1", "covered": True}]
    ok_miss = [{"point": "m1", "status": "stated_missing"}, {"point": "m2", "status": "not_mentioned"}]
    ok_claim = {"text": "c", "citations": [1], "supported": True, "grounded": True}

    # 合法：有引用 supported=bool、无引用 supported=None、空 claims、合法 missing
    assert chk({"claims": [ok_claim], "points": ok_pts, "missing": ok_miss}) is None
    assert chk({"claims": [{"text": "c", "citations": [], "supported": None, "grounded": False}],
                "points": ok_pts, "missing": ok_miss}) is None
    assert chk({"claims": [], "points": ok_pts, "missing": ok_miss}) is None
    assert judge_checker([], None)({"claims": []}) is None

    # 非法 claims 元素
    for bad_claims in ([42], ["x"], [None], "not-a-list"):
        assert chk({"claims": bad_claims, "points": ok_pts, "missing": ok_miss}), bad_claims

    # 非法 citations（非列表、字符串、布尔、0、负数、浮点）
    for bad_cits in ("1", 1, ["1"], [True], [False], [0], [-1], [1.5], None):
        c = dict(ok_claim, citations=bad_cits)
        assert chk({"claims": [c], "points": ok_pts, "missing": ok_miss}), bad_cits

    # 非法 grounded（缺失、字符串、整数、None）
    for bad_g in ("true", "false", 1, 0, None):
        c = dict(ok_claim, grounded=bad_g)
        assert chk({"claims": [c], "points": ok_pts, "missing": ok_miss}), bad_g
    no_g = {k: v for k, v in ok_claim.items() if k != "grounded"}
    assert chk({"claims": [no_g], "points": ok_pts, "missing": ok_miss})

    # 非法 supported：有引用时不得为 null / 非布尔；无引用时不得为非 null 非布尔
    for bad_sup in (None, "true", 1, 0):
        c = dict(ok_claim, supported=bad_sup)
        assert chk({"claims": [c], "points": ok_pts, "missing": ok_miss}), bad_sup
    for bad_uncited_sup in ("null", "false", 1):
        c = {"text": "c", "citations": [], "supported": bad_uncited_sup, "grounded": True}
        assert chk({"claims": [c], "points": ok_pts, "missing": ok_miss}), bad_uncited_sup

    # 非法 missing：数量不对、元素非对象、status 非法枚举/不可哈希类型、重复同一缺失点、缺失/非字符串 point
    for bad_miss in (
        [],
        [{"point": "m1", "status": "stated_missing"}],
        ok_miss + [{"point": "m3", "status": "fabricated"}],
        ["stated_missing", "not_mentioned"],
        [{"point": "m1", "status": "unknown"}, {"point": "m2", "status": "stated_missing"}],
        [{"point": "m1"}, {"point": "m2", "status": "fabricated"}],
        [{"point": "m1", "status": True}, {"point": "m2", "status": "fabricated"}],
        [{"point": "m1", "status": []}, {"point": "m2", "status": "fabricated"}],
        [{"point": "m1", "status": {}}, {"point": "m2", "status": "fabricated"}],
        [{"point": ["m1"], "status": "stated_missing"}, {"point": "m2", "status": "fabricated"}],
        [{"point": "m1", "status": "stated_missing"}, {"point": "m1", "status": "stated_missing"}],
        [{"point": "m1", "status": "stated_missing"}, {"point": "m3", "status": "not_mentioned"}],
    ):
        assert chk({"claims": [], "points": ok_pts, "missing": bad_miss}), bad_miss

    # 合法 missing：顺序互换、大小写/空格/标点/列表前缀差异、合理扩写均应兼容
    assert chk({
        "claims": [],
        "points": ok_pts,
        "missing": [
            {"point": " - M2。 ", "status": "not_mentioned"},
            {"point": "m1", "status": "stated_missing"},
        ],
    }) is None
    chk_cn = judge_checker([], ["补考费用", "补考截止日期"])
    assert chk_cn({
        "claims": [],
        "missing": [
            {"point": "1. 补考费用（欧元）", "status": "stated_missing"},
            {"point": "补考截止日期：", "status": "not_mentioned"},
        ],
    }) is None
    # 中文参考缺失点同样拦截重复凑数
    assert chk_cn({
        "claims": [],
        "missing": [
            {"point": "补考费用", "status": "stated_missing"},
            {"point": "补考费用", "status": "not_mentioned"},
        ],
    })

    # 无参考要点的题：points=None 或非对象列表必须拦截；省略 points 或空列表合法
    chk_no_pts = judge_checker([], None)
    assert chk_no_pts({"claims": [], "points": []}) is None
    for bad_pts in (None, "none", 0, {}, [42]):
        assert chk_no_pts({"claims": [], "points": bad_pts}), bad_pts

    # valid_citations：仅允许当前实际提供的来源编号，拦截越界/不存在编号
    chk_cit = judge_checker(["p1"], None, valid_citations={1, 3})
    assert chk_cit({"claims": [{"text": "c", "citations": [1, 3], "supported": True, "grounded": True}],
                    "points": ok_pts}) is None
    assert chk_cit({"claims": [{"text": "c", "citations": [], "supported": None, "grounded": True}],
                    "points": ok_pts}) is None
    assert chk_cit({"claims": [{"text": "c", "citations": [2], "supported": True, "grounded": True}],
                    "points": ok_pts})
    assert chk_cit({"claims": [{"text": "c", "citations": [99], "supported": True, "grounded": True}],
                    "points": ok_pts})
    # 无任何来源时，返回非空引用编号必须拦截
    chk_empty_src = judge_checker([], None, valid_citations=set())
    assert chk_empty_src({"claims": [{"text": "c", "citations": [1], "supported": True, "grounded": True}]})
    assert chk_empty_src({"claims": [{"text": "c", "citations": [], "supported": None, "grounded": False}]}) is None


def test_missing_point_identity_preserves_conditions_and_numbers():
    """T16 二轮收尾：missing 匹配不得丢弃限定条件、不得破坏小数/日期/数值范围、不得用轻微扩写冒充另一缺失点。"""
    from evals.run_answer import judge_checker

    def run(expected, actual):
        return judge_checker([], expected)({
            "claims": [],
            "missing": [{"point": p, "status": "stated_missing"} for p in actual],
        })

    # 反例：丢弃项目/学期限定条件、小数/日期/范围被破坏、轻微扩写冒充另一点、非单位括号限定词
    for expected, actual in [
        (["Alpha 申请截止日期"], ["申请截止日期"]),
        (["S8 申请截止日期", "S9 申请截止日期"], ["S8 申请截止日期", "申请截止日期"]),
        (["1.5 学分"], ["2.5 学分"]),
        (["1.5 学分"], ["15 学分"]),
        (["1.5-2.5 学分"], ["1.5 学分"]),
        (["1-2 月费用"], ["12 月费用"]),
        (["2026.03 截止日期"], ["2027.03 截止日期"]),
        (["住宿费用", "费用"], ["住宿费用", "住宿费用（欧元）"]),
        (["补考费用"], ["补考费用（S8）"]),
        (["补考费用（欧元）"], ["补考费用"]),
    ]:
        assert run(expected, actual) is not None, (expected, actual)

    # 正例：大小写/全半角、合法列表前缀、首尾空白标点、顺序交换、末尾纯单位括号补充
    for expected, actual in [
        (["S8 申请截止日期", "S9 申请截止日期"], ["1. Ｓ９ 申请截止日期：", "2. S8 申请截止日期"]),
        (["补考费用", "补考截止日期"], ["1. 补考费用（欧元）", "补考截止日期："]),
        (["补考费用"], ["(1) 补考费用 (EUR/年)"]),
        (["1.5 学分", "2.5 学分"], ["2、2.5 学分。", "1、1.5 学分"]),
    ]:
        assert run(expected, actual) is None, (expected, actual)
