"""evals/check_multiturn.py：多轮开发集的结构校验、证据校验和统计（不连库、不调模型）。"""
import copy

import pytest

from evals import check_multiturn as cm
from evals.common import normalize


def turn(t, user, **kw):
    base = {"t": t, "user": user, "action": "ask", "tags": [], "slots": {}, "standalone_must": [["x"]],
            "must_not_carry": [], "clarify": {}, "expect": "answer",
            "evidence": [[{"doc_id": "cl-002", "quote": "april 15, 2026"}]], "points": ["p"], "must_not_say": [],
            "scope": "core", "basis": "b"}
    return base | kw


def good() -> dict:
    """暂停追问 → 点选项恢复 → 用户纠正 → 换话题，覆盖主要字段。"""
    return {"id": "mt-01", "lang": "zh", "as_of": "2026-12-11", "private": False, "turns": [
        turn(1, "交换生春季学期什么时候开学？", slots={"semester": {"value": "spring", "source": "question"}},
             clarify={"slot": "school", "options_must": ["ENSCL", "ITEEM", "IG2I", "Master"]}, expect="clarify", points=[]),
        turn(2, "ITEEM", action="choose", pending="resume", choice="ITEEM",
             slots={"school": {"value": "ITEEM", "source": "clarify"}, "semester": {"value": "spring", "source": "question"}}),
        turn(3, "不是 ITEEM，是 IG2I", tags=["用户纠正"], slots={"school": {"value": "IG2I", "source": "correction"}},
             must_not_carry=[{"slot": "school", "value": "ITEEM"}]),
        turn(4, "宿舍离学校多远？", tags=["跨话题污染"], must_not_carry=[{"slot": "semester", "value": "spring"}]),
    ]}


def errs(d) -> list[str]:
    return cm.check_structure([d])


def test_good_dialogue_passes():
    assert errs(good()) == []


def test_duplicate_id_and_bad_format():
    d = good()
    out = cm.check_structure([d, copy.deepcopy(d)])
    assert any("编号重复" in e for e in out)
    d2 = good() | {"id": "dialog-1"}
    assert any("编号格式" in e for e in errs(d2))
    assert any("编号格式" in e for e in errs(good() | {"private": True}))     # 非公开文件要用 mtp-NN


def test_turns_must_be_consecutive():
    d = good()
    d["turns"][2]["t"] = 5
    assert any("轮次应为 3" in e for e in errs(d))


def test_illegal_slot_value_and_missing_field():
    d = good()
    d["turns"][0]["slots"]["year_of_study"] = {"value": "6", "source": "question"}
    del d["turns"][3]["basis"]
    out = errs(d)
    assert any("year_of_study='6'" in e for e in out)
    assert any("缺字段" in e for e in out)


def test_academic_year_must_be_consecutive_years():
    assert cm.legal_slot("academic_year", "2025-26")
    assert not cm.legal_slot("academic_year", "2025-27")


def test_slot_must_come_from_user_words():
    d = good()
    d["turns"][3]["slots"] = {"campus": {"value": "Lens", "source": "question"}}
    assert any("找不到" in e for e in errs(d))


def test_clarify_source_requires_a_choice():
    d = good()
    d["turns"][3]["slots"] = {"school": {"value": "ENSCL", "source": "clarify"}}
    assert any("前面没有选过" in e for e in errs(d))


def test_correction_needs_an_earlier_different_value():
    d = good()
    d["turns"][1]["slots"]["semester"]["source"] = "correction"
    assert any("纠正的槽位 semester" in e for e in errs(d))


def test_dangling_clarify_and_unpaired_resume():
    d = good()
    d["turns"] = d["turns"][:1]
    d["turns"].append(turn(2, "x", expect="clarify", points=[],
                           clarify={"slot": "school", "options_must": ["ENSCL", "ITEEM"]}))
    out = errs(d)
    assert any("必须标 pending" in e for e in out)
    assert any("最后一轮还在等追问" in e for e in out)
    d2 = good()
    d2["turns"][3] |= {"action": "choose", "pending": "resume", "choice": "ITEEM"}
    assert any("上一轮没有追问" in e for e in errs(d2))


def test_choice_must_be_an_offered_option():
    d = good()
    d["turns"][1]["choice"] = "EC-Lille"
    assert any("不在上一轮的选项里" in e for e in errs(d))


def test_typed_reply_must_equal_a_single_option():
    """A.5 第 1 条：打字回复必须能完整识别为单个合法选项。"""
    d = good()
    d["turns"][1] |= {"action": "type", "user": "IG2I 在 Lens 的地址是什么？", "choice": "IG2I",
                      "slots": {"school": {"value": "IG2I", "source": "clarify"}}}
    assert any("完整等于单个合法选项" in e for e in errs(d))
    d["turns"][1]["user"] = "IG2I。"
    assert not any("完整等于单个合法选项" in e for e in errs(d))


def test_cancel_cannot_be_an_exact_option():
    d = good()
    d["turns"][1] = turn(2, "ITEEM", action="type", pending="cancel")
    assert any("应该是 resume" in e for e in errs(d))


def test_no_second_clarify_after_resume():
    d = good()
    d["turns"][1] |= {"expect": "clarify", "points": [], "clarify": {"slot": "year_of_study", "options_must": ["1", "2"]}}
    assert any("最多追问一次" in e for e in errs(d))


def test_must_not_carry_needs_earlier_value_and_no_conflict():
    d = good()
    d["turns"][3]["must_not_carry"] = [{"slot": "campus", "value": "Lens"}]
    assert any("前面没有出现过" in e for e in errs(d))
    d = good()
    d["turns"][3]["slots"] = {"semester": {"value": "spring", "source": "question"}}   # 既要用又禁止继承：自相矛盾
    assert any("同时在 slots" in e for e in errs(d))


def test_scope_and_expect_consistency():
    d = good()
    d["turns"][3]["scope"] = "out_v1"
    assert any("out_v1" in e for e in errs(d))
    d = good()
    d["turns"][3] |= {"expect": "insufficient", "must_not_say": []}
    assert any("must_not_say" in e for e in errs(d))
    d = good()
    d["turns"][3]["points"] = []
    assert any("证据和要点" in e for e in errs(d))


def test_unknown_tag_rejected():
    d = good()
    d["turns"][3]["tags"] = ["随便"]
    assert any("类型不在" in e for e in errs(d))


def test_single_option_matching():
    opts = ["ENSCL", "ITEEM", "IG2I", "Master"]
    assert cm.single_option("ig2i", "school", opts) == "IG2I"
    assert cm.single_option("硕士", "school", opts) == "Master"
    assert cm.single_option("全部列出", "school", opts) == "all"
    assert cm.single_option("IG2I 的地址", "school", opts) is None


# ---------- 证据（用假文档，不连库） ----------

def fake_docs():
    return {
        "cl-002": {"access": "public", "translation_of": None, "family_id": "fs", "academic_year": "2026-27",
                   "issued_on": "2026-09", "sections": {"cl-002#a": normalize("Nomination deadline | ENSCL: April 15, 2026")}},
        "cl-041": {"access": "public", "translation_of": None, "family_id": "dd", "academic_year": "2026-27",
                   "issued_on": None, "sections": {"cl-041#a": normalize("Minor Course (1 ECTS")}},
        "cl-129": {"access": "private", "translation_of": None, "family_id": "x", "academic_year": None,
                   "issued_on": None, "sections": {"cl-129#a": normalize("secret text")}},
    }


def ev_dialogue(evidence):
    d = good()
    for t in d["turns"]:
        t["evidence"] = []
    d["turns"][3]["evidence"] = evidence
    return d


def test_evidence_found_and_pool_overlap_detected():
    docs = fake_docs()
    ok = ev_dialogue([[{"doc_id": "cl-002", "quote": "April 15, 2026"}]])
    assert cm.check_evidence_db([ok], docs, {}, set(), {}, private=False) == []
    missing = ev_dialogue([[{"doc_id": "cl-002", "quote": "October 15, 2026"}]])
    assert any("找不到片段" in e for e in cm.check_evidence_db([missing], docs, {}, set(), {}, private=False))
    pooled = ev_dialogue([[{"doc_id": "cl-002", "quote": "April 15, 2026"}]])
    out = cm.check_evidence_db([pooled], docs, {}, {"cl-153"}, {"cl-002": {"cl-002", "cl-153"}}, private=False)
    assert any("测试集候选池" in e for e in out)


def test_private_doc_not_allowed_in_public_file():
    docs = fake_docs()
    d = ev_dialogue([[{"doc_id": "cl-129", "quote": "secret text"}]])
    assert any("不是公开文档" in e for e in cm.check_evidence_db([d], docs, {}, set(), {}, private=True))


# ---------- 统计和真实文件 ----------

def test_stats_counts_turns_once_and_excludes_out_v1():
    d = good()
    d["turns"].append(turn(5, "你刚才说的是什么？", expect="observe", scope="out_v1", evidence=[], points=[]))
    s = cm.stats([d])
    assert s["turns"] == 5 and s["scored_turns"] == 4
    assert s["pending"] == {"resume": 1}
    assert s["expect_core"] == {"clarify": 1, "answer": 3}


def test_public_file_structure_is_valid():
    """仓库里的公开多轮开发集本身要能通过结构校验（证据部分要连库，另跑 python -m evals.check_multiturn）。"""
    dialogues = cm.load_dialogues(private=False)
    assert dialogues, "evals/multiturn-dev.jsonl 为空"
    assert cm.check_structure(dialogues) == []
    docs = {ev["doc_id"] for d in dialogues for t in d["turns"] for g in t["evidence"] for ev in g}
    assert not docs & {"cl-041", "cl-158", "cl-128", "cl-129"}     # 测试集候选池里的文档（2026-12-14 核对）


@pytest.mark.parametrize("text", ["IG2I", " ig2i ", "IG2I？"])
def test_typed_option_variants(text):
    assert cm.single_option(text, "school", ["ENSCL", "ITEEM", "IG2I"]) == "IG2I"
