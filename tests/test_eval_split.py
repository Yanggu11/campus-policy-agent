"""测试集方案（docs/eval-design.md 第 6 节）落到评测脚本上的规则：不连数据库、不调大模型。"""
import json

import pytest

from evals import common
from evals.ablation import group_table
from evals.check import (TEST_EXCLUDED, check, check_evidence_leak, check_quote_leak, check_source,
                         dev_used_docs, leak_groups, pool)
from evals.common import load, load_cache, normalize, save_cache
from evals.run_answer import judge_prompt, score_item, summarize
from evals.run_retrieval import summarize_groups

DOCS = {
    "cl-022": {"access": "public", "translation_of": "cl-023", "sections": {"cl-022#a": "exchange"}},
    "cl-023": {"access": "public", "translation_of": "cl-022", "sections": {"cl-023#a": "échange"}},
    "cl-071": {"access": "public", "translation_of": None, "sections": {"cl-071#a": normalize("the amount is €105")}},
    "cl-112": {"access": "private", "translation_of": None,
               "sections": {"cl-112#a": normalize("la session de rattrapage a lieu en juin")}},
    "cl-128": {"access": "private", "translation_of": None,
               "sections": {"cl-128#a": normalize("date limite : 1er mars 2026")}},
    "cl-056": {"access": "private", "translation_of": None, "sections": {"cl-056#a": "map"}},
}
BASE = {"type": "fact", "lang": "zh", "question": "q", "answerable": True, "answer_points": ["p"],
        "author": "a", "reviewed": False, "private": False}


def ev(doc, quote):
    return {"doc_id": doc, "quote": quote}


def errs_for(item, split="test", private=False, dev_docs=frozenset()):
    return check([{"split": split, "source_doc": "cl-128"} | item], split, DOCS, private, set(dev_docs))


# ---------- 字段规则 ----------

def test_insufficient_needs_evidence_points_and_missing_point():
    ok = BASE | {"id": "t1", "type": "unanswerable", "answerable": False, "refuse_kind": "insufficient",
                 "evidence": [[ev("cl-112", "session de rattrapage")]], "private": True,
                 "missing_point": ["补考费用"]}
    assert errs_for(ok) == []
    assert any("missing_point" in e for e in errs_for(ok | {"missing_point": []}))
    assert any("能答的那部分" in e for e in errs_for(ok | {"evidence": []}))


def test_none_refusal_has_no_evidence_and_test_split_needs_refuse_kind():
    none = BASE | {"id": "t2", "type": "unanswerable", "answerable": False, "evidence": [], "answer_points": []}
    assert any("refuse_kind" in e for e in errs_for(none))                 # 测试集必须写
    assert errs_for(none | {"refuse_kind": "none"}) == []
    assert check([none | {"split": "dev"}], "dev", DOCS) == []             # 开发集早期的拒答题没写，按 none 算
    bad = none | {"refuse_kind": "none", "evidence": [[ev("cl-071", "the amount is €105")]]}
    assert any("不一致" in e for e in errs_for(bad))


def test_version_needs_as_of_and_tags_are_checked():
    v = BASE | {"id": "t3", "type": "version", "private": True, "evidence": [[ev("cl-128", "date limite : 1er mars")]]}
    assert any("as_of" in e for e in errs_for(v))
    assert errs_for(v | {"as_of": "2027-01-05", "tags": ["exact"]}) == []
    assert any("YYYY-MM-DD" in e for e in errs_for(v | {"as_of": "2027/01/05"}))
    assert any("tags" in e for e in errs_for(v | {"as_of": "2027-01-05", "tags": ["precise"]}))


def test_test_items_need_source_doc():
    it = BASE | {"id": "t4", "split": "test", "evidence": [[ev("cl-071", "the amount is €105")]]}
    assert any("source_doc" in e for e in check([it], "test", DOCS))


# ---------- 出题文档防泄漏 ----------

def test_source_doc_rejects_excluded_and_dev_docs_with_translations():
    dev = [BASE | {"id": "d1", "split": "dev", "evidence": [[ev("cl-022", "exchange"),
                                                             ev("cl-112", "x") | {"_extra": True}]]}]
    used = dev_used_docs(dev, DOCS)
    assert used == {"cl-022", "cl-023"}                       # 翻译版一起排除；全量索引补的来源不算
    it = lambda src: {"id": "t", "source_doc": src}
    assert "泄漏组" in check_source(it("cl-023"), DOCS, used)[0]
    assert "cl-050" in check_source(it("cl-056"), DOCS, used)[0]   # TEST_EXCLUDED
    assert check_source(it("cl-112"), DOCS, used) == []


def test_leak_groups_follow_family_and_one_hop_overlap():
    """同族的新旧版本整组排除；和开发集文档正文高度重合的独立文档也排除（连同它的同族），但重合不传递。"""
    docs = {d: {"access": "public", "translation_of": None, "family_id": f, "sections": {f"{d}#a": d}}
            for d, f in [("old", "fam"), ("new", "fam"), ("subset", "subset"), ("full", "full"),
                         ("full-old", "full"), ("far", "far"), ("alone", "alone")]}
    assert leak_groups(docs)["old"] == {"old", "new"}
    overlaps = {("full", "subset"): 0.6, ("far", "full"): 0.5}
    dev = [BASE | {"id": "d1", "split": "dev", "evidence": [[ev("new", "x")], [ev("subset", "y")]]}]
    used = dev_used_docs(dev, docs, overlaps)
    assert used == {"old", "new", "subset", "full", "full-old"}       # far 只和 full 重合：不排除
    assert pool(docs, used) == {"public": ["alone", "far"], "private": []}


def test_test_quote_must_not_appear_in_dev_docs():
    it = {"id": "t", "evidence": [[ev("cl-128", "date limite : 1er mars 2026")]]}
    assert check_quote_leak(it, DOCS, {"cl-128"})
    assert check_quote_leak(it, DOCS, {"cl-112"}) == []


def test_evidence_doc_id_isolation_catches_excluded_and_dev_docs():
    """T16 二轮：完全合成文档与题目验证——合法 source_doc 搭配非法附加/第二组证据不得放行，正常多证据组不被误拦截。"""
    excluded_id = next(iter(TEST_EXCLUDED))
    syn_docs = {
        "syn-src": {"access": "public", "translation_of": None, "family_id": "fam-src",
                    "sections": {"syn-src#s1": normalize("synthetic alpha policy rule 2027")}},
        "syn-ok2": {"access": "public", "translation_of": None, "family_id": "fam-ok2",
                    "sections": {"syn-ok2#s1": normalize("synthetic beta calendar date 15 march")}},
        "syn-dev-en": {"access": "public", "translation_of": "syn-dev-fr", "family_id": "fam-dev",
                       "sections": {"syn-dev-en#s1": normalize("english dev handbook clause")}},
        "syn-dev-fr": {"access": "public", "translation_of": "syn-dev-en", "family_id": "fam-dev",
                       "sections": {"syn-dev-fr#s1": normalize("clause francaise distincte")}},
        excluded_id: {"access": "public", "translation_of": None, "family_id": "fam-excl",
                      "sections": {f"{excluded_id}#s1": normalize("excluded catalog unique sentence")}},
    }
    dev_items = [BASE | {"id": "d-syn", "split": "dev",
                         "evidence": [[ev("syn-dev-en", "english dev handbook clause")]]}]
    dev_docs = dev_used_docs(dev_items, syn_docs)
    assert dev_docs == {"syn-dev-en", "syn-dev-fr"}

    # 1. 合法出题文档 + 合法第一组证据 + 非法第二组证据（TEST_EXCLUDED）-> 必须拦截
    item_excl = BASE | {
        "id": "t-syn-excl",
        "split": "test",
        "source_doc": "syn-src",
        "evidence": [
            [ev("syn-src", "synthetic alpha policy rule 2027")],
            [ev(excluded_id, "excluded catalog unique sentence")],
        ],
    }
    errs_excl = check([item_excl], "test", syn_docs, dev_docs=dev_docs)
    assert any(excluded_id in e and "第 2 组" in e for e in errs_excl)

    # 2. 合法出题文档 + 合法第一组证据 + 非法第二组证据（开发集泄漏组中的翻译文档，原文不重合）-> 必须拦截
    item_dev_leak = BASE | {
        "id": "t-syn-dev",
        "split": "test",
        "source_doc": "syn-src",
        "evidence": [
            [ev("syn-src", "synthetic alpha policy rule 2027")],
            [ev("syn-dev-fr", "clause francaise distincte")],
        ],
    }
    errs_dev = check([item_dev_leak], "test", syn_docs, dev_docs=dev_docs)
    assert any("syn-dev-fr" in e and "泄漏组" in e and "第 2 组" in e for e in errs_dev)

    # 3. 附加证据（_extra=True）落在排除名单或开发集泄漏组 -> 同样拦截
    item_extra = BASE | {
        "id": "t-syn-extra",
        "split": "test",
        "source_doc": "syn-src",
        "evidence": [[
            ev("syn-src", "synthetic alpha policy rule 2027"),
            ev(excluded_id, "excluded catalog unique sentence") | {"_extra": True},
        ]],
    }
    assert any(excluded_id in e for e in check_evidence_leak(item_extra, dev_docs))
    assert any(excluded_id in e for e in check([item_extra], "test", syn_docs, private=True, dev_docs=dev_docs))

    # 4. 合法出题文档 + 多组合法证据 -> 0 错误，不被误拦截
    item_clean = BASE | {
        "id": "t-syn-ok",
        "split": "test",
        "source_doc": "syn-src",
        "evidence": [
            [ev("syn-src", "synthetic alpha policy rule 2027")],
            [ev("syn-ok2", "synthetic beta calendar date 15 march")],
        ],
    }
    assert check([item_clean], "test", syn_docs, dev_docs=dev_docs) == []


# ---------- 公开题和非公开证据 ----------

def test_public_item_may_use_private_doc_only_via_extra_evidence():
    q = "la session de rattrapage"
    plain = BASE | {"id": "p1", "split": "dev", "evidence": [[ev("cl-112", q)]]}
    assert any("不是公开文档" in e for e in check([plain], "dev", DOCS, private=True))
    extra = BASE | {"id": "p2", "split": "dev", "evidence": [[ev("cl-112", q) | {"_extra": True}]]}
    assert check([extra], "dev", DOCS, private=True) == []


def test_missing_private_source_reported_only_in_private_mode():
    same = {"family_id": "f", "academic_year": None, "issued_on": None}
    docs = DOCS | {"cl-071": DOCS["cl-071"] | same,
                   "cl-060": same | {"access": "private", "translation_of": None,
                                     "sections": {"cl-060#a": normalize("the amount is €105 for all")}}}
    it = BASE | {"id": "p3", "split": "dev", "evidence": [[ev("cl-071", "the amount is €105")]]}
    assert check([it], "dev", docs) == []
    errs = check([it], "dev", docs, private=True)
    assert any("漏列" in e and "cl-060" in e and "extra-evidence" in e for e in errs)


# ---------- 读题和缓存 ----------

@pytest.fixture
def evals_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "EVALS_DIR", tmp_path)
    monkeypatch.setattr(common, "PRIVATE_DIR", tmp_path / "private")
    (tmp_path / "private").mkdir()
    pub = BASE | {"id": "dev-001", "split": "dev", "evidence": [[ev("cl-071", "the amount is €105")]]}
    pub.pop("private")
    (tmp_path / "dev.jsonl").write_text(json.dumps(pub) + "\n", encoding="utf-8")
    priv = pub | {"id": "dev-p01", "type": "version", "as_of": "2026-12-01"}
    (tmp_path / "private" / "dev.jsonl").write_text(json.dumps(priv) + "\n", encoding="utf-8")
    extra = {"dev-001": {"0": [ev("cl-060", "the amount is €105")]}}
    (tmp_path / "private" / "dev-extra-evidence.json").write_text(json.dumps(extra), encoding="utf-8")
    return tmp_path


def test_load_merges_private_items_and_extra_evidence(evals_tmp):
    pub_only = load("dev")
    assert [i["id"] for i in pub_only] == ["dev-001"] and not pub_only[0]["private"]
    assert len(pub_only[0]["evidence"][0]) == 1
    both = load("dev", private=True)
    assert [(i["id"], i["private"]) for i in both] == [("dev-001", False), ("dev-p01", True)]
    group = both[0]["evidence"][0]
    assert [e["doc_id"] for e in group] == ["cl-071", "cl-060"] and group[1]["_extra"]


def test_private_cache_never_written_to_public_file(evals_tmp):
    save_cache({"公开问题": {"variants": [], "source": "llm"}}, private=False)
    cache = load_cache(private=True)
    cache["非公开问题"] = {"variants": [], "source": "llm"}
    save_cache(cache, private=True)
    assert "非公开问题" not in load_cache(private=False)
    assert set(load_cache(private=True)) == {"公开问题", "非公开问题"}


# ---------- 判分 ----------

INSUF = {"answerable": False, "refuse_kind": "insufficient", "evidence": [[ev("cl-112", "x")]],
         "answer_points": ["p"], "missing_point": ["费用", "截止日期"]}


def _row(found, missing=None):
    j = {"claims": [{"text": "c", "citations": [1], "supported": True}], "points": [{"point": "p", "covered": True}]}
    if missing is not None:
        j["missing"] = [{"point": p, "status": s} for p, s in missing]
    return {"found": found, "sources": [{"doc_id": "cl-112", "text": "x"}], "judge": j}


def test_insufficient_scoring():
    stated = score_item(INSUF, _row(True, [("费用", "stated_missing"), ("截止日期", "stated_missing")]))
    assert not stated["leaked"] and not stated["unstated"] and stated["points"] == 1.0
    made_up = score_item(INSUF, _row(True, [("费用", "fabricated"), ("截止日期", "stated_missing")]))
    assert made_up["leaked"]
    silent = score_item(INSUF, _row(True, [("费用", "stated_missing")]))       # 少报一点按没提到算
    assert not silent["leaked"] and silent["unstated"]
    refused = score_item(INSUF, _row(False))
    assert refused["refused"] and not refused["leaked"]                        # 整题拒答：误拒，不是漏拒


def test_summarize_rates_and_dev_compatibility():
    ans = {"answerable": True, "evidence": [[ev("cl-071", "x")]], "answer_points": ["p"]}
    none = {"answerable": False, "evidence": [], "answer_points": []}          # 开发集写法：没有 refuse_kind
    items = [ans | {"id": "a1"}, ans | {"id": "a2"}, none | {"id": "n1"}, none | {"id": "n2"},
             INSUF | {"id": "i1"}, INSUF | {"id": "i2"}]
    scores = {"a1": score_item(items[0], _row(True)), "a2": score_item(items[1], _row(False)),
              "n1": score_item(items[2], _row(False)), "n2": score_item(items[3], _row(True)),
              "i1": score_item(items[4], _row(True, [("费用", "fabricated")])),
              "i2": score_item(items[5], _row(False))}
    s = summarize(items, scores, [1.0] * 6)
    assert s["refusal_rate"] == 0.5                         # none 里拒了 1/2
    assert s["miss_refusal_rate"] == 2 / 4                  # n2 作答 + i1 编造，分母 none 2 + insufficient 2
    assert s["false_refusal_rate"] == 2 / 4                 # a2 + i2，分母 有依据 2 + insufficient 2
    assert s["n_insufficient"] == 2 and s["n_answerable"] == 2 and s["n_unanswerable"] == 4


def test_judge_sees_archived_status_like_generation():
    src = [{"n": 1, "doc_id": "cl-109", "citation": "cl-109 · x", "validity": "archived", "text": "t"},
           {"n": 2, "doc_id": "cl-071", "citation": "cl-071 · y", "validity": "unknown", "text": "t"}]
    p = judge_prompt("q", "a", src, ["p"])
    assert "[1] 出处：cl-109 · x｜状态：archived" in p and "[2] 出处：cl-071 · y\n" in p


def test_judge_prompt_lists_missing_points_only_when_given():
    assert "资料里没有的点" not in judge_prompt("q", "a", [], ["p"])
    assert "- 费用" in judge_prompt("q", "a", [], ["p"], ["费用"])


# ---------- 分组 ----------

def test_groups_split_exact_and_private():
    row = lambda tags, priv, h: {"tags": tags, "private": priv, "hit@1": h, "hit@3": h, "hit@6": h,
                                 "recall@6": h, "rr": h}
    g = summarize_groups([row(["exact"], True, 1.0), row([], False, 0.0), row([], False, 1.0)])
    assert g["exact"]["n"] == 1 and g["非 exact"]["hit@6"] == 0.5
    assert g["公开题"]["n"] == 2 and g["非公开题"]["n"] == 1
    assert "exact（1）" in group_table([{"label": "A", "groups": g}])
    assert "非公开题" not in summarize_groups([row([], False, 1.0)])          # 空组不列


def test_same_text_in_other_programme_or_edition_is_not_forced():
    """12-13 Codex 审查第 5 条：原文相同不等于等价证据。双学位题不能因为交换手册里有同一行课程表就强制列进去；
    同族的旧版次也不强制；只有同一版次的副本才强制。"""
    line = normalize("Minor Course (2 ECTS, choose 1 course out of 3)")
    docs = {"dd": {"access": "public", "translation_of": None, "family_id": "enscl-dd", "academic_year": "2025-26",
                   "issued_on": "2025-04", "sections": {"dd#a": line}},
            "ex": {"access": "public", "translation_of": None, "family_id": "enscl-exchange", "academic_year": "2025-26",
                   "issued_on": "2025-04", "sections": {"ex#a": line}},
            "dd-old": {"access": "public", "translation_of": None, "family_id": "enscl-dd", "academic_year": "2024-25",
                       "issued_on": "2024-04", "sections": {"dd-old#a": line}},
            "dd-copy": {"access": "public", "translation_of": None, "family_id": "enscl-dd", "academic_year": "2025-26",
                        "issued_on": "2025-04", "sections": {"dd-copy#a": line}}}
    it = BASE | {"id": "v1", "split": "dev", "evidence": [[ev("dd", "Minor Course (2 ECTS, choose 1 course out of 3)")]]}
    errs = check([it], "dev", docs)
    assert len(errs) == 1 and "dd-copy" in errs[0] and "ex" not in errs[0].replace("dd-copy", "")


def test_non_version_item_must_not_list_outdated_edition():
    """非版本题的证据只列 as_of 时适用的版本；版本题不查。"""
    from datetime import date
    from app.retrieval.versioning import VMeta
    from evals.check import check_applicable
    mk = lambda d, y, v: VMeta(d, "fs", "F", "en", "public", y, None, None, None, v, "confirmed", "high",
                               date(2026, 12, 11), "", None)
    meta = {"old": mk("old", "2025-26", "archived"), "new": mk("new", "2026-27", "active")}
    it = BASE | {"id": "a1", "split": "dev", "as_of": None,
                 "evidence": [[ev("new", "x"), ev("old", "x")]]}
    errs = check_applicable(it, meta)
    assert len(errs) == 1 and "old" in errs[0] and "other_year" in errs[0]
    assert check_applicable(it | {"type": "version"}, meta) == []
    asked = it | {"question": "2025-26 学年的规定", "evidence": [[ev("old", "x")]]}
    assert check_applicable(asked, meta) == []                                  # 问的就是那一学年：旧版就是适用版本
    assert "new" in check_applicable(asked | {"evidence": [[ev("new", "x")]]}, meta)[0]


def test_rewrite_cache_is_split_by_rewrite_config(evals_tmp, monkeypatch):
    """换模型、思考模式、提示词后读不到别的配置的改写；旧格式文件整体归到 LEGACY。"""
    import json as _json
    from app.config import settings
    from app.retrieval import rewrite as rw
    from evals import common
    from evals.common import LEGACY, cache_path
    cache_path(False).parent.mkdir(parents=True, exist_ok=True)
    cache_path(False).write_text(_json.dumps({"旧问题": {"variants": ["x"], "source": "llm"}}), encoding="utf-8")
    assert load_cache(False) == {}                          # 当前配置（deepseek-flash）读不到旧缓存
    assert set(load_cache(False, LEGACY)) == {"旧问题"}
    save_cache({"新问题": {"variants": ["y"], "source": "llm"}}, private=False)
    ds = rw.rewrite_profile()[0]
    monkeypatch.setattr(settings, "llm_preset", "dev")
    assert rw.rewrite_profile()[0] != ds and load_cache(False) == {}      # 千问读不到 DeepSeek 的改写
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "rewrite_thinking", "off")
    assert rw.rewrite_profile()[0] != ds
    monkeypatch.setattr(settings, "rewrite_thinking", "")
    old = rw.PROMPT
    monkeypatch.setattr(rw, "PROMPT", old + "。")
    assert rw.rewrite_profile()[0] != ds
    monkeypatch.setattr(rw, "PROMPT", old)
    monkeypatch.setattr(common, "REWRITE_PROFILE", LEGACY)
    assert set(load_cache(False)) == {"旧问题"}             # --rewrite-cache legacy
    data = _json.loads(cache_path(False).read_text(encoding="utf-8"))
    assert data["format"] == 2 and LEGACY in data["profiles"] and ds in data["profiles"]


def test_legacy_rewrite_cache_is_never_filled_by_new_model(monkeypatch):
    from evals import common
    from evals.run_retrieval import cached_rewrite
    monkeypatch.setattr(common, "REWRITE_PROFILE", common.LEGACY)
    with pytest.raises(ValueError, match="旧改写缓存"):
        cached_rewrite("没有的问题", {}, False)
