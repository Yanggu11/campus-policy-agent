"""T08-M2 连续提问补全测试：槽位提取、用户纠正、规则替换、带历史改写（绕过单轮缓存）、换话题不串与学院查询相关性。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import date

import pytest
from fastapi.testclient import TestClient

import app.agent.run as run_mod
import app.answer as ans_mod
import app.main as main
import app.retrieval.rewrite as rw_mod
from app.agent.chat import ChatService
from app.agent.slots import (
    add_school_to_rewrite,
    drop_irrelevant_school_variants,
    drop_mismatched_slot_variants,
    ensure_slot_in_rewrite,
    extract_slots,
    relevant_school_for_query,
    resolve_anaphora_in_message,
    resolve_slot_anaphora,
    try_rule_followup,
)
from app.config import settings
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import Rewrite, check_history_rewrite, rewrite_prompt, rewrite_with_history


def _hit(cid: str, doc_id: str, text: str) -> Hit:
    return Hit(
        chunk_id=cid,
        score=0.9,
        text=text,
        lang="zh",
        doc_id=doc_id,
        title=f"Doc {doc_id}",
        path=[f"Doc {doc_id}", "Section"],
        page=None,
        version="2026-27",
        effective_from=date(2026, 9, 1),
        validity="active",
        access="public",
        source_url="https://centralelille.fr/example",
        section_id=f"{doc_id}#h1",
        seq=0,
        chunk_ids=[cid],
        version_code="current",
    )


class _DummyConn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------- 1. 五类槽位提取与用户纠正 ----------

@pytest.mark.parametrize("text,expected", [
    ("ENSCL 交换生春季学期什么时候结束？", {"school": "ENSCL", "semester": "spring"}),
    ("ITEEM 二年级春季学期什么时候开学？", {"school": "ITEEM", "year_of_study": "2", "semester": "spring"}),
    ("For Year 3 IG2I students in autumn 2025-26, what is the deadline?",
     {"school": "IG2I", "year_of_study": "3", "semester": "autumn", "academic_year": "2025-26"}),
    ("Je suis en 2e année à l'École Centrale de Lille, campus de Villeneuve d'Ascq.",
     {"school": "EC-Lille", "year_of_study": "2", "campus": "Villeneuve d'Ascq"}),
    ("Master 1A printemps campus Lens 2026-27",
     {"school": "Master", "year_of_study": "1", "semester": "spring", "campus": "Lens", "academic_year": "2026-27"}),
    # 负例：S7/S8 不算学期，Centrale Lille 总校名不算 EC-Lille，G1 不算一年级
    ("Centrale Lille S7 和 S8 的 G1 课程怎么选？", {}),
])
def test_extract_slots_five_categories_and_negatives(text, expected):
    ext = extract_slots(text)
    assert ext.values == expected
    assert all(src == "question" for src in ext.sources.values())


@pytest.mark.parametrize("text,slot,new_val", [
    ("不是 ITEEM，我是 IG2I", "school", "IG2I"),
    ("不对，我是 IG2I", "school", "IG2I"),
    ("说错了，我是四年级", "year_of_study", "4"),
    ("不是 Lens，其实是 Villeneuve d'Ascq", "campus", "Villeneuve d'Ascq"),
    ("Not ITEEM, I'm in ENSCL", "school", "ENSCL"),
    ("No, I'm IG2I", "school", "IG2I"),
    ("Pas automne, mais printemps", "semester", "spring"),
    ("Non, je suis IG2I", "school", "IG2I"),
    ("改成 2025-26 学年", "academic_year", "2025-26"),
])
def test_extract_slots_correction_ignores_negated_old_value(text, slot, new_val):
    ext = extract_slots(text)
    assert ext.values == {slot: new_val}
    assert ext.sources == {slot: "correction"}
    assert ext.is_correction_only is True


# ---------- 2. 简单追问的确定性规则替换（0 次模型调用） ----------

def test_rule_followup_replaces_or_attaches_slots_deterministically():
    # 案例 1：替换校区
    prev1 = "Villeneuve d'Ascq 校区有人受伤该打什么电话？"
    ext1 = extract_slots("那 Lens 呢？")
    assert try_rule_followup("那 Lens 呢？", prev1, ext1) == "Lens 校区有人受伤该打什么电话？"

    # 案例 4（Fact Sheet 开发侧）：上一问无学年，规则附加学年
    prev4 = "ITEEM 二年级交换生春季学期什么时候开学？"
    ext4 = extract_slots("那 2025-26 学年呢？")
    assert try_rule_followup("那 2025-26 学年呢？", prev4, ext4) == "ITEEM 二年级交换生春季学期什么时候开学（2025-26 学年）？"

    # 英文与法文纯条件替换正例
    assert try_rule_followup("What about Lens?", "Who do I call at Villeneuve d'Ascq?", extract_slots("What about Lens?")) == \
        "Who do I call at Lens?"
    assert try_rule_followup("And for 2025-26?", "When does the spring semester start for ITEEM?",
                             extract_slots("And for 2025-26?")) == \
        "When does the spring semester start for ITEEM (2025-26)?"
    assert try_rule_followup("Et pour IG2I ?", "Quand commence le semestre de printemps pour ITEEM ?",
                             extract_slots("Et pour IG2I ?")) == \
        "Quand commence le semestre de printemps pour IG2I ?"

    # 用户纯纠正（中英法）替换上一轮条件
    ext_corr = extract_slots("不是 ITEEM，我是 IG2I")
    assert try_rule_followup("不是 ITEEM，我是 IG2I", "ITEEM 春季学期什么时候结束？", ext_corr) == \
        "IG2I 春季学期什么时候结束？"
    assert try_rule_followup("说错了，我是四年级", "IG2I 三年级交换生春季学期什么时候开学？", extract_slots("说错了，我是四年级")) == \
        "IG2I 四年级交换生春季学期什么时候开学？"
    assert try_rule_followup("Not ITEEM, I'm in ENSCL", "When does ITEEM spring semester end?",
                             extract_slots("Not ITEEM, I'm in ENSCL")) == \
        "When does ENSCL spring semester end?"
    fr_corr = try_rule_followup("Pas automne, mais printemps", "Quand commence le semestre d'automne ?",
                                extract_slots("Pas automne, mais printemps"))
    assert fr_corr is not None and "printemps" in fr_corr


@pytest.mark.parametrize("followup", [
    # 中文反例：带新事项（提名截止、开学改结束、地址查询、纠正夹带新问句）
    "那春季的提名截止日期呢？",
    "那 IG2I 三年级什么时候结束呢？",
    "那 IG2I 在 Lens 的地址呢？",
    "不是 ITEEM，IG2I 的地址是什么？",
    "请问 IG2I 学院在 Lens 校区的图书馆周末几点开门？",
    # 英文反例：新提问意图（提名截止、结束时间、地址）
    "What about the nomination deadline for spring?",
    "And when does IG2I Year 3 end?",
    "What about IG2I's address in Lens?",
    # 法文反例：新提问意图（截止日期、结束时间、地址）
    "Et pour la date limite de nomination au printemps ?",
    "Et quand finit le semestre pour IG2I 3e année ?",
    "Et l'adresse d'IG2I à Lens ?",
])
def test_p0_rule_followup_rejects_new_intent_and_falls_back_to_history_rewrite(followup):
    """P0 回归：只要包含新提问事项，规则替换必须返回 None，交由带历史改写处理，绝不丢失新意图。"""
    prev = "ITEEM 秋季什么时候开学？"
    ext = extract_slots(followup)
    assert try_rule_followup(followup, prev, ext) is None


def test_p0_new_intent_preserves_original_query_when_rewrite_unavailable(monkeypatch):
    """改写不可用（无密钥或失败）时，带新事项的追问必须保留当前用户原问句，绝不误替换为旧意图。"""
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    monkeypatch.setattr(settings, "qwen_api_key", "")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)

    seen_q: list[str] = []
    h1 = _hit("cl-002#h1:0", "cl-002", "[Fact Sheet] Nomination deadline: October 15, 2026.")
    monkeypatch.setattr(
        run_mod, "retrieve",
        lambda conn, idx, emb, model, q, *a, **kw: (seen_q.append(q), Result([h1], "hybrid", kw.get("rw") or Rewrite(q)))[1],
    )
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])

    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    r1 = client.post("/chat", json={"message": "ITEEM 秋季什么时候开学？"}).json()
    q2 = "那春季的提名截止日期呢？"
    r2 = client.post("/chat", json={"message": q2, "session_id": r1["session_id"]}).json()
    assert r2["resolution_mode"] == "llm_history"
    assert r2["standalone"] == q2
    assert seen_q[-1] == q2


# ---------- 3. 带历史改写：绕过单轮 lru_cache、按实例传 private、换话题保原句 ----------

def test_rewrite_with_history_bypasses_lru_cache_and_passes_private(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    rw_mod.llm_variants.cache_clear()

    seen_calls: list[dict] = []

    def fake_chat_json(prompt, *, role="rewrite", private=False, check=None, **kw):
        seen_calls.append({"prompt": prompt, "role": role, "private": private})
        if "ITEEM" in prompt:
            out = {
                "standalone": "ITEEM 春季学期什么时候结束？",
                "uses_history": True,
                "queries": [{"fr": "fin semestre printemps ITEEM", "en": "spring semester end date ITEEM"}],
            }
        else:
            out = {
                "standalone": "CROUS 宿舍申请什么时候结束？",
                "uses_history": True,
                "queries": [{"fr": "date limite demande logement CROUS", "en": "CROUS housing deadline"}],
            }
        assert check is None or check(out) is None
        return out

    monkeypatch.setattr(rw_mod, "chat_json", fake_chat_json)

    # 两个不同会话都问一模一样的"那什么时候结束？"：必须绕过单轮 lru_cache，各得各的结果
    r_a = rewrite_with_history("那什么时候结束？", prev_standalone="ITEEM 春季学期什么时候开学？",
                               slots_text="school=ITEEM，semester=spring", private=False)
    r_b = rewrite_with_history("那什么时候结束？", prev_standalone="CROUS 宿舍什么时候开始申请？",
                               slots_text="无", private=True)

    assert len(seen_calls) == 2
    assert rw_mod.llm_variants.cache_info().currsize == 0
    assert seen_calls[0]["private"] is False and seen_calls[1]["private"] is True
    assert r_a.standalone == "ITEEM 春季学期什么时候结束？" and r_a.rewrite.original == r_a.standalone
    assert r_b.standalone == "CROUS 宿舍申请什么时候结束？" and r_b.rewrite.original == r_b.standalone
    assert r_a.uses_history is True and r_b.uses_history is True


def test_rewrite_with_history_topic_switch_preserves_original_query(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(
        rw_mod, "chat_json",
        lambda prompt, **kw: {
            "standalone": "即使模型误加了 ITEEM 也不该采纳",
            "uses_history": False,
            "queries": [{"fr": "distance résidence Léonard de Vinci", "en": "Léonard de Vinci walking distance"}],
        },
    )
    hrw = rewrite_with_history(
        "Léonard de Vinci 宿舍离学校走路要多久？",
        prev_standalone="ITEEM 春季学期什么时候开学？",
        slots_text="school=ITEEM，semester=spring",
    )
    assert hrw.uses_history is False
    assert hrw.standalone == "Léonard de Vinci 宿舍离学校走路要多久？"
    assert hrw.rewrite.original == "Léonard de Vinci 宿舍离学校走路要多久？"
    assert check_history_rewrite({"queries": [{"fr": "a"}], "standalone": "", "uses_history": True}) is not None
    assert check_history_rewrite({"queries": [{"fr": "a"}], "standalone": "q", "uses_history": "yes"}) is not None


# ---------- 4. 端到端多轮 C1：首轮不变、规则替换、复杂追问、用户纠正、换话题不串、不存回答正文 ----------

def test_multiturn_m2_end_to_end_completion_correction_and_topic_switch(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)
    rw_mod.llm_variants.cache_clear()

    h_cal = _hit("cl-002#h1:0", "cl-002", "[Fact Sheet] ITEEM & IG2I spring semester dates.")
    h_dorm = _hit("cl-019#h1:0", "cl-019", "[Housing] Léonard de Vinci residence is 10 minutes walk.")

    # 记录每轮送进检索的 Rewrite 与问题，验证学院只在相关时写入查询（不做硬过滤）
    retrieved_log: list[dict] = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, include_private, has_vectors, *, rw=None, **kw):
        actual_rw = rw if rw is not None else rw_mod.rewrite(q, use_llm=use_rewrite, private=include_private)
        retrieved_log.append({"q": q, "rw_source": actual_rw.source, "queries": list(actual_rw.queries)})
        hits = [h_dorm] if "Léonard" in q else [h_cal]
        return Result(hits, "hybrid", actual_rw)

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])

    rewrite_prompts: list[str] = []

    def fake_rw_chat_json(prompt, **kw):
        rewrite_prompts.append(prompt)
        if "对话上文" in prompt:
            cur_part = prompt.split("当前问题：", 1)[-1]
            if "什么时候结束" in cur_part:
                return {
                    "standalone": "ITEEM 春季学期什么时候结束？",
                    "uses_history": True,
                    # 故意不在 FR/EN 变体中写 ITEEM，验证 relevant_school_for_query 会自动把相关学院补进查询
                    "queries": [{"fr": "fin semestre printemps", "en": "spring semester end date"}],
                }
            # 换话题：宿舍步行距离
            return {
                "standalone": "Léonard de Vinci 宿舍离学校走路要多久？",
                "uses_history": False,
                "queries": [{"fr": "distance résidence Léonard de Vinci", "en": "Léonard de Vinci walking distance"}],
            }
        # 首轮或规则替换后的单轮改写
        return {"queries": [{"fr": "calendrier semestre printemps", "en": "spring semester calendar"}]}

    monkeypatch.setattr(rw_mod, "chat_json", fake_rw_chat_json)

    answer_sentinel = "SECRET_ANSWER_BODY_MUST_NOT_ENTER_HISTORY_OR_PROMPT"

    def fake_ans_chat_json(prompt, **kw):
        return {
            "found": True,
            "answer": f"{answer_sentinel} [1].",
            "sufficiency": "full",
            "missing": [],
        }

    monkeypatch.setattr(ans_mod, "chat_json", fake_ans_chat_json)

    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    # Turn 1：首轮，走原有单轮改写提示（哈希与单轮 rewrite_prompt 完全一致）
    q1 = "ITEEM 春季学期什么时候开学？"
    expected_t1_hash = hashlib.sha256(rewrite_prompt(q1).encode("utf-8")).hexdigest()
    r1 = client.post("/chat", json={"message": q1}).json()
    sid = r1["session_id"]
    assert r1["resolution_mode"] == "first_turn" and r1["uses_history"] is False
    assert r1["standalone"] == q1
    assert r1["slots"]["school"]["value"] == "ITEEM" and r1["slots"]["semester"]["value"] == "spring"
    assert hashlib.sha256(rewrite_prompts[0].encode("utf-8")).hexdigest() == expected_t1_hash

    # Turn 2：复杂追问"那什么时候结束？"，复用 1 次带历史改写调用，补全 standalone，学院写入查询
    r2 = client.post("/chat", json={"message": "那什么时候结束？", "session_id": sid}).json()
    assert r2["resolution_mode"] == "llm_history" and r2["uses_history"] is True
    assert r2["standalone"] == "ITEEM 春季学期什么时候结束？"
    assert "school" in r2["slots_used"] and r2["slots_used"]["school"]["value"] == "ITEEM"
    assert any("ITEEM" in q for q in retrieved_log[-1]["queries"][1:])
    # 带历史改写提示绝不含上一轮回答正文
    assert answer_sentinel not in rewrite_prompts[-1]

    # Turn 3：用户纠正"不是 ITEEM，我是 IG2I"，规则替换直接覆盖旧学院值
    r3 = client.post("/chat", json={"message": "不是 ITEEM，我是 IG2I", "session_id": sid}).json()
    assert r3["resolution_mode"] == "rule" and r3["uses_history"] is True
    assert r3["standalone"] == "IG2I 春季学期什么时候结束？"
    assert r3["slots"]["school"] == {"value": "IG2I", "source": "correction", "turn": 3}
    assert any("IG2I" in q for q in retrieved_log[-1]["queries"][1:])

    # Turn 4：换话题问宿舍，uses_history=False，绝不携带旧学院 IG2I 或春季学期
    q4 = "Léonard de Vinci 宿舍离学校走路要多久？"
    r4 = client.post("/chat", json={"message": q4, "session_id": sid}).json()
    assert r4["uses_history"] is False
    assert r4["standalone"] == q4
    assert r4["slots_used"] == {}
    assert all("IG2I" not in q and "ITEEM" not in q for q in retrieved_log[-1]["queries"])

    # 验证会话存储中绝无回答正文，且 InMemorySaver 无残留线程
    rec = svc.store.get_snapshot("pub", sid)
    assert rec is not None and len(rec.turns) == 4
    assert answer_sentinel not in json.dumps([asdict(t) for t in rec.turns], ensure_ascii=False)
    assert svc.checkpoint_stats() == {"threads": 0, "checkpoints": 0, "writes": 0, "blobs": 0}


def test_llm_standalone_never_writes_slots_and_school_helper(monkeypatch):
    """硬规则：即使历史改写模型的 standalone 顺手写了某个学院，也绝不能写入用户槽位。"""
    ext_empty = extract_slots("宿舍离学校多远？")
    assert relevant_school_for_query(
        ext_empty,
        uses_history=False,
        prev_slots_used={"school": {"value": "ITEEM", "source": "question", "turn": 1}},
        active_slots={"school": {"value": "ITEEM", "source": "question", "turn": 1}},
    ) is None

    # 追问且上一轮用过学院：确认相关
    assert relevant_school_for_query(
        ext_empty,
        uses_history=True,
        prev_slots_used={"school": {"value": "ITEEM", "source": "question", "turn": 1}},
        active_slots={"school": {"value": "ITEEM", "source": "question", "turn": 1}},
    ) == "ITEEM"

    rw = Rewrite("ITEEM 结束时间？", ["fin semestre"], "llm")
    rw2 = add_school_to_rewrite(rw, "ITEEM")
    assert rw2.variants == ["fin semestre", "fin semestre ITEEM"]
    # 变体已包含时不重复追加
    assert add_school_to_rewrite(rw2, "ITEEM").variants == rw2.variants

    # 端到端验证：历史改写模型返回的 standalone 含 ENSCL 时，绝不写入 session.slots
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    h1 = _hit("cl-001#h1:0", "cl-001", "[Doc] General info.")
    monkeypatch.setattr(run_mod, "retrieve", lambda *a, **kw: Result([h1], "hybrid", kw.get("rw") or Rewrite("q")))
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])
    monkeypatch.setattr(rw_mod, "chat_json", lambda prompt, **kw: {
        "standalone": "ENSCL 宿舍费用是多少？",
        "uses_history": True,
        "queries": [{"fr": "tarif logement", "en": "housing fee"}],
    })
    monkeypatch.setattr(ans_mod, "chat_json", lambda *a, **kw: {
        "found": True, "answer": "ENSCL 宿舍费 300 欧元 [1]。", "sufficiency": "full", "missing": [],
    })
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    r1 = client.post("/chat", json={"message": "宿舍怎么申请？"}).json()
    r2 = client.post("/chat", json={"message": "费用呢？", "session_id": r1["session_id"]}).json()
    assert r2["standalone"] == "ENSCL 宿舍费用是多少？"
    assert "school" not in r2["slots"] and "school" not in r2["slots_used"]


# ---------- 5. 明确指示代词回指（校区/学院）与历史条件相关性 ----------

def test_slot_anaphora_resolution_is_deterministic_multilingual_and_requires_confirmed_slot():
    slots = {
        "school": {"value": "ITEEM", "source": "clarify", "turn": 2},
        "campus": {"value": "Lens", "source": "question", "turn": 1},
    }
    cases = [
        ("那个校区有人受伤该打什么电话？", "campus", "Lens 校区有人受伤该打什么电话？"),
        ("That campus has a defibrillator?", "campus", "Lens campus has a defibrillator?"),
        ("Ce campus a-t-il un défibrillateur ?", "campus", "le campus de Lens a-t-il un défibrillateur ?"),
    ]
    for msg, slot, expected in cases:
        ext = extract_slots(msg)
        resolved = resolve_slot_anaphora(msg, slots, explicit_values=ext.values)
        assert set(resolved) == {slot}
        assert resolved[slot]["value"] == slots[slot]["value"]
        assert resolved[slot]["source"] == slots[slot]["source"]
        assert resolve_anaphora_in_message(msg, resolved) == expected

    # 泛指（那里/那边/site）以及学院指代不纳入确定性覆盖，交由模型结合历史补全
    for msg, values in [("那里有除颤器吗？", {}), ("How do I reset my password on this site?", {}),
                        ("这个学院的二年级呢？", {"year_of_study": "2"})]:
        ext = extract_slots(msg)
        assert resolve_slot_anaphora(msg, slots, explicit_values=ext.values) == {}
        assert ext.values == values
    # 没有此前由用户确认的槽位时不解析（不能凭当前问题或模型输出造槽位）
    assert resolve_slot_anaphora("那个校区有人受伤该打什么电话？", {}, explicit_values={}) == {}
    # 本句同时给出新值/纠正时跳过旧值回指，以本句新值为准
    correction = "不是那个校区，是 Villeneuve d'Ascq"
    ext_corr = extract_slots(correction)
    assert ext_corr.values.get("campus") == "Villeneuve d'Ascq"
    assert resolve_slot_anaphora(correction, slots, explicit_values=ext_corr.values) == {}


@pytest.mark.parametrize("text,expected", [
    ("那个校区不对，换成Lens校区，地址在哪？", {"campus": "Lens"}),
    ("换成Lens校区", {"campus": "Lens"}),
    ("换成 Lens 校区", {"campus": "Lens"}),
    ("Villeneuve校区", {"campus": "Villeneuve d'Ascq"}),
    ("IG2I学院什么时候开学？", {"school": "IG2I"}),
    ("ENSCL学院", {"school": "ENSCL"}),
    ("ITEEM项目", {"school": "ITEEM"}),
    ("读EC-Lille", {"school": "EC-Lille"}),
    ("读Master项目", {"school": "Master"}),
    ("2A班", {"year_of_study": "2"}),
    ("选spring学期", {"semester": "spring"}),
    ("2025-26学年", {"academic_year": "2025-26"}),
    # 更长英文单词内部不能被误判成槽位值
    ("Lenses and springtime", {}),
])
def test_latin_slot_names_adjacent_to_chinese_are_recognized(text, expected):
    ext = extract_slots(text)
    assert ext.values == expected


def test_adjacent_chinese_latin_correction_rule_keeps_campus_label():
    msg = "换成Lens校区"
    assert extract_slots(msg).is_correction_only is True
    assert try_rule_followup(msg, "主校区的地址是什么？", extract_slots(msg)) == "Lens 校区的地址是什么？"
    assert try_rule_followup(msg, "Villeneuve d'Ascq 校区什么时候开学？", extract_slots(msg)) == \
        "Lens 校区什么时候开学？"


def test_anaphora_campus_discards_unrelated_school_and_keeps_relevant_school():
    prev_slots = {
        "school": {"value": "IG2I", "source": "question", "turn": 1},
        "campus": {"value": "Lens", "source": "question", "turn": 1},
    }
    ext = extract_slots("那个校区有人受伤该打什么电话？")
    anaphora_campus = {"campus": dict(prev_slots["campus"])}
    # 明确回指校区：上一轮学院不是本轮必要条件
    assert relevant_school_for_query(
        ext, uses_history=True, prev_slots_used=prev_slots, active_slots=prev_slots,
        anaphora_slots=anaphora_campus,
    ) is None
    # 未明确回指校区时保持原相关性规则（追问且上轮用过学院）
    assert relevant_school_for_query(
        ext, uses_history=True, prev_slots_used=prev_slots, active_slots=prev_slots,
    ) == "IG2I"

    rw = Rewrite(
        "Lens 校区有人受伤该打什么电话？",
        ["numéro d'urgence blessé Centrale Lille", "emergency phone number for injury Centrale Lille IG2I"],
        "llm",
    )
    filtered = drop_irrelevant_school_variants(rw, "IG2I")
    assert filtered.original == rw.original
    assert filtered.variants == ["numéro d'urgence blessé Centrale Lille"]
    ensured = ensure_slot_in_rewrite(filtered, "campus", "Lens")
    assert all("lens" in q.lower() for q in ensured.queries)
    assert ensure_slot_in_rewrite(ensured, "campus", "Lens").queries == ensured.queries
    # 残留旧校区值的变体被丢弃，正确取值保留
    stale = Rewrite("Villeneuve d'Ascq 校区有人受伤该打什么电话？", ["urgence Lens", "urgence Villeneuve d'Ascq"], "llm")
    cleaned = drop_mismatched_slot_variants(stale, "campus", "Villeneuve d'Ascq")
    assert cleaned.variants == ["urgence Villeneuve d'Ascq"]


def test_multiturn_anaphora_campus_preserves_lens_and_discards_unrelated_school(monkeypatch):
    """真实失败案例 mt-03#2 结构：上轮 IG2I 在 Lens 地址，本轮"那个校区"求救电话。

    改写模型把指代补错并带入 IG2I 时，系统仍须用用户已确认校区确定性保留 Lens，
    实际检索查询全部含 Lens、不带无关 IG2I，且只记录本轮必要槽位 campus。
    """
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "qwen_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)
    rw_mod.llm_variants.cache_clear()

    h_addr = _hit("cl-091#h1:0", "cl-091", "[Lens] IG2I address: 13 rue Jean Souvraz, Lens.")
    h_help = _hit("cl-091#h2:0", "cl-091", "[Lens] En cas de blessure: appelez le 15 (SAMU).")
    h_dorm = _hit("cl-019#h1:0", "cl-019", "[Housing] Léonard de Vinci residence is 10 minutes walk.")
    retrieved_log: list[dict] = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, include_private, has_vectors, *, rw=None, **kw):
        actual_rw = rw if rw is not None else rw_mod.rewrite(q, use_llm=use_rewrite, private=include_private)
        retrieved_log.append({"q": q, "queries": list(actual_rw.queries)})
        hits = [h_dorm] if "Léonard" in q else ([h_help] if "受伤" in q else [h_addr])
        return Result(hits, "hybrid", actual_rw)

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])

    def fake_rw_chat_json(prompt, **kw):
        if "对话上文" in prompt:
            if "Léonard" in prompt:
                return {
                    "standalone": "Léonard de Vinci 宿舍离学校走路要多久？",
                    "uses_history": False,
                    "queries": [{"fr": "distance résidence Léonard de Vinci", "en": "Léonard de Vinci walking distance"}],
                }
            # 复现基线模型输出：把"那个校区"改错成学校总名，并在查询里带入上轮学院 IG2I
            return {
                "standalone": "Lille Centrale Engineering 校区有人受伤该打什么电话？",
                "uses_history": True,
                "queries": [
                    {"fr": "numéro d'urgence blessé Centrale Lille", "en": "emergency phone number for injury Centrale Lille"},
                    {"fr": "numéro d'urgence blessé Centrale Lille IG2I"},
                ],
            }
        return {"queries": [{"fr": "adresse IG2I Lens", "en": "IG2I Lens address"}]}

    monkeypatch.setattr(rw_mod, "chat_json", fake_rw_chat_json)
    monkeypatch.setattr(ans_mod, "chat_json", lambda *a, **kw: {
        "found": True, "answer": "资料说明见 [1]。", "sufficiency": "full", "missing": [],
    })

    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    r1 = client.post("/chat", json={"message": "IG2I 在 Lens 的地址是什么？"}).json()
    sid = r1["session_id"]
    assert r1["slots"]["school"]["value"] == "IG2I" and r1["slots"]["campus"]["value"] == "Lens"

    r2 = client.post("/chat", json={"message": "那个校区有人受伤该打什么电话？", "session_id": sid}).json()
    assert r2["resolution_mode"] == "llm_history" and r2["uses_history"] is True
    assert r2["standalone"] == "Lens 校区有人受伤该打什么电话？"
    assert {k: v["value"] for k, v in r2["slots_used"].items()} == {"campus": "Lens"}
    assert r2["slots_used"]["campus"]["source"] == "question"
    # 会话仍保存用户此前确认的全部槽位，但本轮必要/使用条件只有 campus
    assert r2["slots"]["school"]["value"] == "IG2I" and r2["slots"]["campus"]["value"] == "Lens"
    q2 = retrieved_log[-1]["queries"]
    assert q2[0] == "Lens 校区有人受伤该打什么电话？"
    assert all("lens" in q.lower() for q in q2)
    assert all("ig2i" not in q.lower() for q in q2)

    # 换话题：不使用历史，不携带旧校区/旧学院
    r3 = client.post("/chat", json={"message": "Léonard de Vinci 宿舍离学校走路要多久？", "session_id": sid}).json()
    assert r3["uses_history"] is False and r3["standalone"] == "Léonard de Vinci 宿舍离学校走路要多久？"
    assert r3["slots_used"] == {}
    q3 = retrieved_log[-1]["queries"]
    assert all("lens" not in q.lower() and "ig2i" not in q.lower() for q in q3)


def test_campus_correction_then_anaphora_uses_new_campus_and_not_old_value(monkeypatch):
    """用户纠正校区后，后续"那个校区"必须指向新确认校区，旧校区值不进入补全或查询。"""
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "qwen_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)
    rw_mod.llm_variants.cache_clear()

    h = _hit("cl-091#h1:0", "cl-091", "[Campus] General information.")
    retrieved_log: list[dict] = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, include_private, has_vectors, *, rw=None, **kw):
        actual_rw = rw if rw is not None else rw_mod.rewrite(q, use_llm=use_rewrite, private=include_private)
        retrieved_log.append({"q": q, "queries": list(actual_rw.queries)})
        return Result([h], "hybrid", actual_rw)

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])

    def fake_rw_chat_json(prompt, **kw):
        if "对话上文" in prompt:
            # 模型误保留旧 Lens 查询；系统应以已确认 Villeneuve 为准并清除旧值变体
            return {
                "standalone": "Lens 校区有人受伤该打什么电话？",
                "uses_history": True,
                "queries": [
                    {"fr": "urgence Lens", "en": "emergency Lens"},
                    {"fr": "urgence campus Villeneuve d'Ascq"},
                ],
            }
        if "Villeneuve" in prompt:
            return {"queries": [
                {"fr": "adresse IG2I Villeneuve d'Ascq", "en": "IG2I Villeneuve d'Ascq address"},
            ]}
        return {"queries": [{"fr": "adresse IG2I Lens", "en": "IG2I Lens address"}]}

    monkeypatch.setattr(rw_mod, "chat_json", fake_rw_chat_json)
    monkeypatch.setattr(ans_mod, "chat_json", lambda *a, **kw: {
        "found": True, "answer": "资料说明见 [1]。", "sufficiency": "full", "missing": [],
    })

    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    client = TestClient(main.app)

    r1 = client.post("/chat", json={"message": "IG2I 在 Lens 的地址是什么？"}).json()
    sid = r1["session_id"]

    r2 = client.post("/chat", json={"message": "不是 Lens，其实是 Villeneuve d'Ascq", "session_id": sid}).json()
    assert r2["resolution_mode"] == "rule" and r2["uses_history"] is True
    assert r2["standalone"] == "IG2I 在 Villeneuve d'Ascq 的地址是什么？"
    assert r2["slots"]["campus"] == {"value": "Villeneuve d'Ascq", "source": "correction", "turn": 2}
    assert r2["slots_used"]["campus"]["value"] == "Villeneuve d'Ascq"
    assert all("lens" not in q.lower() for q in retrieved_log[-1]["queries"])
    assert all("villeneuve" in q.lower() for q in retrieved_log[-1]["queries"])

    r3 = client.post("/chat", json={"message": "那个校区有人受伤该打什么电话？", "session_id": sid}).json()
    assert r3["uses_history"] is True
    assert r3["standalone"] == "Villeneuve d'Ascq 校区有人受伤该打什么电话？"
    assert {k: v["value"] for k, v in r3["slots_used"].items()} == {"campus": "Villeneuve d'Ascq"}
    q3 = retrieved_log[-1]["queries"]
    assert all("villeneuve" in q.lower() for q in q3)
    assert all("lens" not in q.lower() for q in q3)


def _install_multiturn_mocks(monkeypatch, fake_retrieve, fake_rw_chat_json):
    monkeypatch.setattr(settings, "deepseek_api_key", "test-key")
    monkeypatch.setattr(settings, "qwen_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_preset", "formal")
    monkeypatch.setattr(settings, "include_private", False)
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(main, "connect", lambda: _DummyConn())
    monkeypatch.setattr(main, "get_index", lambda: None)
    monkeypatch.setattr(main, "has_embeddings", lambda conn: True)
    monkeypatch.setattr(main, "_index_epoch", 0)
    rw_mod.llm_variants.cache_clear()
    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])
    monkeypatch.setattr(rw_mod, "chat_json", fake_rw_chat_json)
    monkeypatch.setattr(ans_mod, "chat_json", lambda *a, **kw: {
        "found": True, "answer": "资料说明见 [1]。", "sufficiency": "full", "missing": [],
    })
    svc = ChatService()
    monkeypatch.setattr(main, "chat_service", svc)
    return TestClient(main.app)


def test_explicit_corrected_campus_adjacent_chinese_takes_priority(monkeypatch):
    """P0 反例：中文紧邻 Lens 也必须识别为显式新校区，覆盖旧校区且不删除模型正确查询。"""
    h = _hit("cl-091#h1:0", "cl-091", "[Campus] General address information.")
    retrieved_log: list[dict] = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, include_private, has_vectors, *, rw=None, **kw):
        actual_rw = rw if rw is not None else rw_mod.rewrite(q, use_llm=use_rewrite, private=include_private)
        retrieved_log.append({"q": q, "queries": list(actual_rw.queries)})
        return Result([h], "hybrid", actual_rw)

    def fake_rw_chat_json(prompt, **kw):
        if "对话上文" in prompt:
            return {
                "standalone": "Lens 校区地址在哪？",
                "uses_history": True,
                "queries": [{"fr": "adresse Lens", "en": "address Lens"}],
            }
        return {"queries": [{"fr": "adresse campus principal", "en": "main campus address"}]}

    client = _install_multiturn_mocks(monkeypatch, fake_retrieve, fake_rw_chat_json)
    r1 = client.post("/chat", json={"message": "主校区的地址是什么？"}).json()
    sid = r1["session_id"]
    assert r1["slots"]["campus"]["value"] == "Villeneuve d'Ascq"

    msg = "那个校区不对，换成Lens校区，地址在哪？"
    assert extract_slots(msg).values == {"campus": "Lens"}
    assert extract_slots(msg).sources == {"campus": "correction"}
    r2 = client.post("/chat", json={"message": msg, "session_id": sid}).json()
    assert r2["standalone"] == "Lens 校区地址在哪？"
    assert r2["uses_history"] is True
    assert r2["slots"]["campus"]["value"] == "Lens"
    assert r2["slots_used"]["campus"]["value"] == "Lens"
    assert r2["slots_used"]["campus"]["source"] == "correction"
    q2 = retrieved_log[-1]["queries"]
    assert q2 == ["Lens 校区地址在哪？", "adresse Lens", "address Lens"]
    assert all("lens" in q.lower() and "villeneuve" not in q.lower() for q in q2)


def test_correct_model_completion_preserved_for_school_reference(monkeypatch):
    """P1 反例：模型已正确补全“这个学院的二年级”时，保留学期/年级/询问事项，不按原句覆盖。"""
    h = _hit("cl-002#h1:0", "cl-002", "[Fact Sheet] IG2I semester dates.")
    retrieved_log: list[dict] = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, include_private, has_vectors, *, rw=None, **kw):
        actual_rw = rw if rw is not None else rw_mod.rewrite(q, use_llm=use_rewrite, private=include_private)
        retrieved_log.append({"q": q, "queries": list(actual_rw.queries)})
        return Result([h], "hybrid", actual_rw)

    completed = "IG2I 春季学期二年级什么时候开学？"
    fq = "IG2I semestre printemps 2e année rentrée"
    eq = "IG2I spring semester year 2 start"

    def fake_rw_chat_json(prompt, **kw):
        if "对话上文" in prompt:
            return {"standalone": completed, "uses_history": True,
                    "queries": [{"fr": fq, "en": eq}]}
        return {"queries": [{"fr": "IG2I calendrier printemps", "en": "IG2I spring calendar"}]}

    client = _install_multiturn_mocks(monkeypatch, fake_retrieve, fake_rw_chat_json)
    r1 = client.post("/chat", json={"message": "IG2I 春季学期什么时候开学？"}).json()
    sid = r1["session_id"]
    assert r1["slots"]["school"]["value"] == "IG2I" and r1["slots"]["semester"]["value"] == "spring"

    msg = "这个学院的二年级呢？"
    assert extract_slots(msg).values == {"year_of_study": "2"}
    assert resolve_slot_anaphora(msg, r1["slots"], explicit_values={"year_of_study": "2"}) == {}
    r2 = client.post("/chat", json={"message": msg, "session_id": sid}).json()
    assert r2["standalone"] == completed
    assert r2["uses_history"] is True
    assert {k: v["value"] for k, v in r2["slots_used"].items()} == {
        "school": "IG2I", "semester": "spring", "year_of_study": "2",
    }
    assert retrieved_log[-1]["queries"] == [completed, fq, eq]


def test_generic_site_question_does_not_inherit_prior_campus(monkeypatch):
    """P1 反例：“this site”不是校区回指，新话题不得被补入上一轮 Lens 或旧学院。"""
    h = _hit("cl-001#h1:0", "cl-001", "[Account] Password reset portal.")
    retrieved_log: list[dict] = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, include_private, has_vectors, *, rw=None, **kw):
        actual_rw = rw if rw is not None else rw_mod.rewrite(q, use_llm=use_rewrite, private=include_private)
        retrieved_log.append({"q": q, "queries": list(actual_rw.queries)})
        return Result([h], "hybrid", actual_rw)

    q2 = "How do I reset my password on this site?"

    def fake_rw_chat_json(prompt, **kw):
        if "对话上文" in prompt:
            return {"standalone": q2, "uses_history": False,
                    "queries": [{"fr": "réinitialiser mot de passe portail", "en": "reset password portal"}]}
        return {"queries": [{"fr": "adresse IG2I Lens", "en": "IG2I Lens address"}]}

    client = _install_multiturn_mocks(monkeypatch, fake_retrieve, fake_rw_chat_json)
    r1 = client.post("/chat", json={"message": "IG2I 在 Lens 的地址是什么？"}).json()
    sid = r1["session_id"]

    r2 = client.post("/chat", json={"message": q2, "session_id": sid}).json()
    assert r2["standalone"] == q2
    assert r2["uses_history"] is False
    assert r2["slots_used"] == {}
    q2_queries = retrieved_log[-1]["queries"]
    assert q2_queries == [q2, "réinitialiser mot de passe portail", "reset password portal"]
    assert all("lens" not in q.lower() and "ig2i" not in q.lower() for q in q2_queries)


def test_correct_model_campus_completion_keeps_extra_conditions(monkeypatch):
    """模型已正确补出校区且保留学期等条件时，不覆盖完整问句，只去掉无关旧学院。"""
    h = _hit("cl-002#h1:0", "cl-002", "[Fact Sheet] Semester calendar.")
    retrieved_log: list[dict] = []

    def fake_retrieve(conn, idx, emb, model, q, k, mode, use_rewrite, include_private, has_vectors, *, rw=None, **kw):
        actual_rw = rw if rw is not None else rw_mod.rewrite(q, use_llm=use_rewrite, private=include_private)
        retrieved_log.append({"q": q, "queries": list(actual_rw.queries)})
        return Result([h], "hybrid", actual_rw)

    completed = "Lens 校区春季学期什么时候结束？"
    fq = "fin semestre printemps campus Lens"
    eq = "spring semester end Lens campus"

    def fake_rw_chat_json(prompt, **kw):
        if "对话上文" in prompt:
            return {"standalone": completed, "uses_history": True,
                    "queries": [{"fr": fq, "en": eq}, {"fr": "fin semestre printemps IG2I"}]}
        return {"queries": [{"fr": "IG2I Lens calendrier", "en": "IG2I Lens calendar"}]}

    client = _install_multiturn_mocks(monkeypatch, fake_retrieve, fake_rw_chat_json)
    r1 = client.post("/chat", json={"message": "IG2I 春季学期 Lens 校区什么时候开学？"}).json()
    sid = r1["session_id"]

    r2 = client.post("/chat", json={"message": "那个校区什么时候结束？", "session_id": sid}).json()
    assert r2["standalone"] == completed
    assert {k: v["value"] for k, v in r2["slots_used"].items()} == {
        "campus": "Lens", "semester": "spring",
    }
    assert retrieved_log[-1]["queries"] == [completed, fq, eq]
