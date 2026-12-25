"""多轮评测运行程序的测试（0 元：不连库、不调任何付费模型）。

用真实的 ChatService（会话、C1 图、interrupt 暂停与恢复、会话删除）加确定性的模拟模型（httpx.post 层）。
检索用固定语料替代（和 test_chat_m*.py 一样 patch run_mod.retrieve）；追问判断用可控的假门控，
这样才能构造"应追问但没追问""不该追问却追问""选项缺失"这些系统错误，检验评测程序能不能如实暴露。
模拟运行只验证程序流程和指标计算，不代表真实模型的质量。
"""
from __future__ import annotations

import json
from datetime import date

import httpx
import pytest

import app.agent.run as run_mod
from app.agent.ambiguity import build_clarify_payload
from app.agent.chat import ChatError, ChatService
from app.config import settings
from app.llm import LLMError, chat_json
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Result
from app.retrieval.rewrite import rewrite
from evals import check_multiturn as cm, common, multiturn_offline as offline, multiturn_score as score, run_multiturn as rm

SCHOOLS = ["ENSCL", "ITEEM", "IG2I", "Master"]


# ---------- 固定语料 ----------

def H(doc: str, cid: str, text: str) -> Hit:
    return Hit(chunk_id=cid, score=0.9, text=text, lang="zh", doc_id=doc, title=f"Doc {doc}", path=[doc, "s"], page=None,
               version="2026-27", effective_from=date(2026, 9, 1), validity="active", access="public",
               source_url="https://x.example", section_id=f"{doc}#h1", seq=0, chunk_ids=[cid], version_code="current")


H_VIL = H("cl-090", "cl-090#h1:0", "Villeneuve 校区急救：COMPOSEZ LE 333 ou 03 20 33 53 53")
H_LENS = H("cl-091", "cl-091#h1:0", "Lens 校区急救：APPELEZ LE 15 (SAMU)，再拨 10")
H_TABLE = H("cl-002", "cl-002#t:0", "春季学期开学 | ITEEM: Feb 8, 2027 (Year 1) | IG2I: Jan 25, 2027 (Year 3)")
H_LAB = H("cl-050", "cl-050#h1:0", "学校有 14 个研究实验室 laboratories")
H_AUTUMN = H("cl-002", "cl-002#t:9", "autumn semester starts Sept 2026 for all schools")


def corpus(q: str) -> list[Hit]:
    low = q.lower()
    if "lens" in low:
        return [H_LENS] if "受伤" in q else [H_VIL]                 # 只有补全后的完整问句才检得到 Lens 的块
    if "villeneuve" in low:
        return [H_VIL]
    if "实验室" in q:
        return [H_LAB]
    if "春季" in q or "spring" in low:
        return [H_TABLE]
    if "秋季" in q:
        return [H_AUTUMN]
    return [H_VIL]


def gate_spring(standalone, hits, slots):
    """正确的假门控：春季问题且还不知道学院时追问学院。"""
    if "春季" in standalone and "school" not in slots:
        return build_clarify_payload("school", SCHOOLS, "zh", rule="T")
    return None


def gate_never(standalone, hits, slots):
    return None


def gate_always(standalone, hits, slots):
    return build_clarify_payload("school", SCHOOLS, "zh", rule="T")


def gate_missing_iteem(standalone, hits, slots):
    if "春季" in standalone and "school" not in slots:
        return build_clarify_payload("school", ["ENSCL", "IG2I", "Master"], "zh", rule="T")
    return None


@pytest.fixture(autouse=True)
def env_patch(monkeypatch):
    monkeypatch.setattr(settings, "version_rules", False)
    monkeypatch.setattr(settings, "agent_engine", "graph")
    monkeypatch.setattr(rm, "load_cache", lambda private: {})              # 对照组的改写不读真实的历史缓存
    calls = {"retrieve": []}

    def fake_retrieve(conn, idx, emb, model, q, *a, rw=None, **kw):
        calls["retrieve"].append(q)
        if q == "BOOM":
            raise RuntimeError("检索挂了")
        rw = rw or rewrite(q, use_llm=True)                                # 和真实检索一样：没传改写就现场改写（走模拟模型）
        return Result(corpus(q), "hybrid", rw)

    monkeypatch.setattr(run_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_mod, "retrieve_more", lambda *a, **kw: [])
    monkeypatch.setattr(rm, "retrieve", fake_retrieve)
    return calls


# ---------- 构造对话 ----------

def T(t, user, *, action="ask", pending=None, choice=None, tags=(), slots=None, must=None, mnc=(), clarify=None,
      expect="answer", evidence=None, points=None, mns=(), scope="core"):
    if evidence is None:
        evidence = [] if expect in ("insufficient", "observe") else [[{"doc_id": "cl-090", "quote": "COMPOSEZ LE 333"}]]
    if points is None:
        points = [] if expect in ("clarify", "insufficient", "observe") else ["要点"]
    d = {"t": t, "user": user, "action": action, "tags": list(tags), "slots": slots or {},
         "standalone_must": must or [[user[:2]]], "must_not_carry": list(mnc), "clarify": clarify or {},
         "expect": expect, "evidence": evidence, "points": points, "must_not_say": list(mns), "scope": scope, "basis": "测试"}
    if pending:
        d["pending"] = pending
    if choice:
        d["choice"] = choice
    return d


def D(did, turns, as_of="2026-12-11", private=False):
    return {"id": did, "lang": "zh", "as_of": as_of, "turns": turns, "private": private}


SPRING_EVID = [[{"doc_id": "cl-002", "quote": "ITEEM: Feb 8, 2027"}]]
CLAR = {"slot": "school", "options_must": SCHOOLS}


def d_campus():
    return D("mt-01", [
        T(1, "Villeneuve d'Ascq 校区有人受伤该打什么电话？", slots={"campus": {"value": "Villeneuve d'Ascq", "source": "question"}},
          must=[["villeneuve"], ["受伤"]]),
        T(2, "那 Lens 呢？", tags=["简单省略"], slots={"campus": {"value": "Lens", "source": "question"}},
          must=[["lens"], ["受伤"]], mnc=[{"slot": "campus", "value": "Villeneuve d'Ascq"}],
          evidence=[[{"doc_id": "cl-091", "quote": "APPELEZ LE 15"}]]),
    ])


def d_pause_choose():
    return D("mt-08", [
        T(1, "交换生春季学期什么时候开学？", tags=["主动追问"], expect="clarify", clarify=CLAR, evidence=SPRING_EVID,
          slots={"semester": {"value": "spring", "source": "question"}}, must=[["春"], ["开学"]]),
        T(2, "ITEEM", action="choose", pending="resume", choice="ITEEM", evidence=SPRING_EVID,
          slots={"school": {"value": "ITEEM", "source": "clarify"}, "semester": {"value": "spring", "source": "question"}},
          must=[["iteem"], ["春"]]),
    ])


def d_pause_type():
    d = d_pause_choose()
    d["id"] = "mt-09"
    d["turns"][1] = T(2, "ITEEM", action="type", pending="resume", choice="ITEEM", evidence=SPRING_EVID,
                      slots=d["turns"][1]["slots"], must=[["iteem"]])
    return d


def d_pause_cancel():
    return D("mt-12", [
        T(1, "交换生春季学期什么时候开学？", tags=["主动追问"], expect="clarify", clarify=CLAR, evidence=SPRING_EVID,
          slots={"semester": {"value": "spring", "source": "question"}}, must=[["春"]]),
        T(2, "学校有几个研究实验室？", pending="cancel", tags=["等待追问时换题", "跨话题污染"],
          mnc=[{"slot": "semester", "value": "spring"}], must=[["实验室"]],
          evidence=[[{"doc_id": "cl-050", "quote": "14 个研究实验室"}]]),
    ])


class NoPendingIdService(ChatService):
    """打字回复入口不接受 pending_id（M3 修复前的签名），用来固定地测"接口缺口"这一分支。"""

    def send_message(self, conn, index, get_embedder, model, message, opts, *, session_id=None, index_epoch=0,
                     enable_clarify=False, gate_fn=None, rw=None):
        return super().send_message(conn, index, get_embedder, model, message, opts, session_id=session_id,
                                    index_epoch=index_epoch, enable_clarify=enable_clarify, gate_fn=gate_fn, rw=rw)


def run(dialogues, gate, *, phase="rewrite", arms=True, probe=False, gold=None, judge=False, mode="sim", svc=None):
    """在模拟模型环境里跑一遍；返回 (run 结果, 汇总, 服务)。"""
    svc = svc or ChatService(gate_fn=gate)
    env = rm.RunEnv(None, None, lambda: None, "m", False)
    with offline.offline(mode, None, set(), offline.simulated_model) as (guard, _):
        r = rm.execute(env, dialogues, gold or {}, phase=phase, arms=arms, probe=probe, svc=svc)
        s, _ = rm.build_summary(r, {}, mode=mode, phase=phase, dialogues=dialogues, gold=gold or {}, env=env,
                                guard=guard, judge=judge)
    return r, s, svc


def row(r, tid):
    return next(x for x in r["rows"] if x["id"] == tid)


# ---------- 1. 正常多轮 ----------

def test_normal_multiturn_rule_followup(env_patch):
    r, s, svc = run([d_campus()], gate_spring)
    r1, r2 = row(r, "mt-01#1"), row(r, "mt-01#2")
    assert r2["sys"]["resolution_mode"] == "rule" and "Lens" in r2["sys"]["standalone"]
    assert r2["checks"]["completion"]["status"] == "ok"
    assert [x["status"] for x in r2["checks"]["slot_recall"]] == ["ok"]
    assert r2["checks"]["hit6"]["status"] == "ok" and r1["checks"]["hit6"]["status"] == "ok"
    assert all(x["state"]["direct_error"] is None for x in r["rows"])
    c = s["metrics"]["core"]
    assert c["completion"]["num"] == c["completion"]["den"] == 1
    assert c["clarify"]["precision"]["rate"] is None and c["clarify"]["recall"]["rate"] is None   # 没有追问：N/A，不是 0 也不是 1
    assert s["calls"]["reported"]["clarify"] == 0
    json.dumps({"summary": s, "rows": rm.finalize_rows(r["rows"])}, ensure_ascii=False)             # 可以存盘


def test_rewrite_phase_does_not_generate_but_full_phase_does():
    r, s, _ = run([d_campus()], gate_spring, phase="rewrite")
    assert s["calls"]["reported"]["generate"] == 0 and "answer" not in s["calls"]["observed_total"]
    assert s["config"]["generation"].startswith("skipped")
    assert row(r, "mt-01#1")["sys"]["answer"] == ""
    r, s, _ = run([d_campus()], gate_spring, phase="full")
    assert s["calls"]["reported"]["generate"] >= 2
    assert s["calls"]["reported"]["generate"] == s["calls"]["observed_total"]["answer"]      # 接口报告和实际观察一致
    assert row(r, "mt-01#1")["sys"]["answer"].startswith("（模拟回答）")


def test_generation_stub_fails_loudly_if_hook_is_renamed(monkeypatch):
    """rewrite 阶段靠替换 C1 里的生成函数来避免付费生成；挂钩不存在时必须报错，不能悄悄走真实生成。"""
    import app.agent.chat as chat_mod
    monkeypatch.delattr(chat_mod, "answer_prepared")
    with pytest.raises(AttributeError):
        with rm.generation("rewrite"):
            pass


# ---------- 2. 合法追问与恢复 ----------

def test_pause_then_choose_resume(env_patch):
    r, s, svc = run([d_pause_choose()], gate_spring, phase="full")
    p, c = row(r, "mt-08#1"), row(r, "mt-08#2")
    assert p["sys"]["status"] == "clarify" and p["sys"]["calls"] == {"rewrite": 1, "clarify": 0, "generate": 0}
    assert p["checks"]["clarify_recall"]["status"] == "ok" and p["checks"]["clarify_options"]["status"] == "ok"
    assert p["checks"]["clarify_slot"]["status"] == "ok"
    assert c["sys"]["resumed"] and c["sys"]["calls"]["rewrite"] == 0 and c["sys"]["calls_observed"].get("rewrite", 0) == 0
    assert c["sys"]["retrieved"] is False                                     # 恢复不重新检索
    assert c["checks"]["recovery"]["status"] == "ok"
    assert c["checks"]["hit6"]["status"] == "ok"                                # 用暂停那一轮的检索结果
    assert c["sys"]["slots"]["school"]["source"] == "clarify"
    assert svc.checkpoint_stats()["threads"] == 0 and s["isolation"]["leftover_threads"]["threads"] == 0
    assert s["state"]["invariant_violations"] == []
    cl = s["metrics"]["core"]["clarify"]
    assert (cl["precision"]["num"], cl["precision"]["den"], cl["recall"]["num"], cl["recall"]["den"]) == (1, 1, 1, 1)
    assert s["metrics"]["core"]["recovery"]["rate"] == 1.0


def test_pause_then_typed_resume():
    r, s, _ = run([d_pause_type()], gate_spring)
    c = row(r, "mt-09#2")
    assert c["checks"]["recovery"]["status"] == "ok" and c["sys"]["resumed"] and not c["sys"]["cancelled_pending"]


def test_typed_reply_sends_pending_id_only_if_service_accepts_it():
    # 旧签名接口不接受 pending_id：评测程序如实记为 False；在已修复校验的底层上不传编号会被 409 拒绝
    r, s, _ = run([d_pause_type()], gate_spring, svc=NoPendingIdService(gate_fn=gate_spring))
    assert s["config"]["typed_reply_sends_pending_id"] is False
    assert row(r, "mt-09#2")["sys"]["status"] == "error"
    assert row(r, "mt-09#2")["sys"]["error"] == {"code": "pending_mismatch", "status": 409}
    assert row(r, "mt-09#2")["checks"]["recovery"]["status"] == "fail"

    got = []

    class WithPid(ChatService):
        def send_message(self, conn, index, get_embedder, model, message, opts, *, pending_id=None, **kw):
            got.append((message, pending_id))
            return super().send_message(conn, index, get_embedder, model, message, opts, pending_id=pending_id, **kw)

    r, s, _ = run([d_pause_type()], gate_spring, svc=WithPid(gate_fn=gate_spring))
    assert s["config"]["typed_reply_sends_pending_id"] is True
    assert got[0] == ("交换生春季学期什么时候开学？", None) and got[1][0] == "ITEEM" and got[1][1]    # 打字恢复带上系统给的编号
    assert row(r, "mt-09#2")["checks"]["recovery"]["status"] == "ok"


# ---------- 3. 应追问但没追问 ----------

def test_missed_pause_marks_recall_miss_and_resume_unevaluable():
    r, s, _ = run([d_pause_choose()], gate_never)
    p, c = row(r, "mt-08#1"), row(r, "mt-08#2")
    assert p["sys"]["status"] == "completed"
    assert p["checks"]["clarify_recall"]["status"] == "fail"
    assert p["state"]["direct_error"] == "应追问但没有追问"
    assert c["sys"]["status"] == "skipped" and c["checks"]["recovery"]["status"] == "unevaluable"     # 没有待恢复问题，不替系统点选项
    assert c["state"]["affected_by"] == ["mt-08#1"] and c["state"]["not_run"]
    core = s["metrics"]["core"]
    assert core["clarify"]["recall"]["rate"] == 0.0 and core["clarify"]["recall"]["failures"][0]["turn"] == "mt-08#1"
    rec = core["recovery"]
    assert rec["rate"] is None and rec["n_unevaluable"] == 1 and rec["lower_bound"] == 0.0           # 有效样本 0 → N/A；下界按失败算
    assert core["slots"]["recall"]["den"] >= 1


# ---------- 4. 不该追问却追问 ----------

def test_false_pause_counts_against_precision_and_cancels_on_next_turn():
    d = D("mt-11", [
        T(1, "When is the nomination deadline?", slots={}, must=[["nomination"]]),
        T(2, "And the application deadline?", tags=["简单省略", "无需追问"], must=[["application"]]),
    ])
    r, s, svc = run([d], gate_always)
    assert row(r, "mt-11#1")["sys"]["status"] == "clarify"
    assert row(r, "mt-11#1")["checks"]["clarify_precision"]["status"] == "fail"
    t2 = row(r, "mt-11#2")
    assert t2["sys"]["cancelled_pending"] is True                                # 系统自己把旧问题取消了
    assert t2["state"]["affected_by"] == ["mt-11#1"]
    assert s["metrics"]["core"]["clarify"]["precision"]["rate"] == 0.0
    assert svc.checkpoint_stats()["threads"] == 0


# ---------- 5. 等待追问期间换题 ----------

def test_topic_switch_cancels_old_pending_without_carrying_slots():
    r, s, svc = run([d_pause_cancel()], gate_spring)
    c = row(r, "mt-12#2")
    assert c["checks"]["cancel"]["status"] == "ok" and c["sys"]["cancelled_pending"]
    assert c["checks"]["pollution"]["status"] == "ok"
    assert c["sys"]["calls"]["generate"] == 0 and c["sys"]["status"] == "completed"
    assert s["metrics"]["core"]["pollution"]["pollution_rate"] == 0.0


def test_pollution_is_detected_when_old_slot_is_carried():
    """单元：系统把旧条件带进了换题后的轮次。"""
    turn = d_pause_cancel()["turns"][1]
    res = {"status": "completed", "standalone": "春季学期学校有几个研究实验室？", "slots_used": {"semester": {"value": "spring", "source": "question"}},
           "cancelled_pending": True, "usage": [], "calls": {}, "calls_observed": {}}
    chk = score.check_turn(turn, res, prev_paused=True)
    assert chk["pollution"]["status"] == "fail"
    assert {c["where"][0] for c in chk["pollution"]["carried"]} == {"standalone"}
    assert chk["pollution"]["carried"][0]["where"] == ["standalone", "slots_used"]


def test_typed_text_with_option_value_but_new_question_is_a_cancel():
    d = D("mt-13", [
        T(1, "交换生春季学期什么时候开学？", expect="clarify", clarify=CLAR, evidence=SPRING_EVID, must=[["春"]]),
        T(2, "IG2I 在 Lens 的地址是什么？", action="type", pending="cancel", tags=["等待追问时换题"],
          mnc=[{"slot": "semester", "value": "spring"}], must=[["ig2i"]],
          slots={"school": {"value": "IG2I", "source": "question"}, "campus": {"value": "Lens", "source": "question"}}),
    ])
    r, s, _ = run([d], gate_spring)
    assert row(r, "mt-13#2")["checks"]["cancel"]["status"] == "ok"


# ---------- 6. 追问选项缺失 ----------

def test_missing_option_is_a_recorded_failure_not_a_silent_skip():
    r, s, svc = run([d_pause_choose()], gate_missing_iteem)
    p, c = row(r, "mt-08#1"), row(r, "mt-08#2")
    assert p["checks"]["clarify_options"]["status"] == "fail" and "ITEEM" in p["checks"]["clarify_options"]["reason"]
    assert c["sys"]["status"] == "skipped" and c["sys"]["skip_kind"] == "option_missing"
    assert c["checks"]["recovery"]["status"] == "fail"                            # 算系统的恢复失败，进分母
    assert s["metrics"]["core"]["recovery"]["rate"] == 0.0
    assert svc.checkpoint_stats()["threads"] == 0                                  # 会话删除时待答线程也清了


# ---------- 7. 前序失败影响后续轮次 ----------

def test_error_turn_is_direct_error_and_next_turns_are_affected():
    d = D("mt-99", [
        T(1, "BOOM", must=[["boom"]]),
        T(2, "那 Lens 呢？", tags=["简单省略"], slots={"campus": {"value": "Lens", "source": "question"}}, must=[["lens"]]),
    ])
    r, s, _ = run([d], gate_spring, arms=False)
    r1, r2 = row(r, "mt-99#1"), row(r, "mt-99#2")
    assert r1["sys"]["status"] == "error" and r1["sys"]["error"] == {"code": "RuntimeError", "status": None}   # 只记类型，不记消息
    assert "检索挂了" not in json.dumps(r1["sys"], ensure_ascii=False)
    assert r1["state"]["direct_error"] == "系统异常"
    assert r2["state"]["affected_by"] == ["mt-99#1"]
    assert r1["checks"]["hit6"]["status"] == "unevaluable"
    st = s["state"]
    assert [e["turn"] for e in st["direct_errors"]] == ["mt-99#1"] and st["affected_turns"][0]["turn"] == "mt-99#2"
    assert s["dialogues"][0]["status"] == "diverged" and s["dialogues"][0]["first_divergence"] == "mt-99#1"


def test_affected_turns_stay_in_main_rate_and_are_split_out_separately():
    recs = [{"status": "ok", "reason": "", "turn": "a", "affected": False},
            {"status": "fail", "reason": "x", "turn": "b", "affected": True},
            {"status": "unevaluable", "reason": "y", "turn": "c", "affected": True}]
    r = score.ratio(recs)
    assert (r["num"], r["den"], r["rate"]) == (1, 2, 0.5)                   # 受影响的轮次不从主指标里拿掉
    assert r["rate_excl_affected"] == 1.0 and r["n_affected"] == 1
    assert r["lower_bound"] == pytest.approx(1 / 3) and r["n_unevaluable"] == 1


# ---------- 8. 资料不足 ----------

def test_insufficient_turn_goes_through_refusal_scoring():
    d = D("mt-16", [
        T(1, "交换生春季学期的提名截止是哪天？", must=[["春"]], evidence=SPRING_EVID),
        T(2, "那 2027-28 学年呢？", tags=["跨学年", "简单省略"], expect="insufficient", mns=["任何 2027-28 学年的具体日期"],
          must=[["2027-28"]]),
    ])
    r, s, _ = run([d], gate_never, phase="full", judge=True, arms=False)
    q = s["answer_quality"]
    assert q["n_items"] == 2 and q["judged"] is True
    assert q["core"]["n_insufficient"] == 1
    assert row(r, "mt-16#2")["answer_score"]["refused"] is False or "leaked" in row(r, "mt-16#2")["answer_score"]
    assert s["cost"]["judge"]["judge"]["calls"] == 2


# ---------- 9. boundary 和 out_v1 ----------

def test_scope_split_boundary_reported_separately_and_out_v1_not_scored():
    d = D("mt-05", [
        T(1, "ITEEM 交换生春季学期什么时候结束？", must=[["iteem"]]),
        T(2, "IG2I 呢？", tags=["简单省略", "无需追问"], scope="boundary", must=[["ig2i"]],
          slots={"school": {"value": "IG2I", "source": "question"}}),
        T(3, "你刚才说的那个网站是什么？", expect="observe", scope="out_v1", mns=["编造的网址"]),
    ])
    r, s, _ = run([d], gate_always, arms=False)        # 门控总是追问：core 里记一次误追问，boundary 里另记，out_v1 不记
    m = s["metrics"]
    assert m["core"]["n_turns"] == 1 and m["boundary"]["n_turns"] == 1
    assert m["core"]["clarify"]["precision"]["den"] == 1
    assert row(r, "mt-05#3")["checks"] == {}
    assert m["out_v1_observed"][0]["id"] == "mt-05#3" and "不计分" in m["out_v1_observed"][0]["must_not_say_note"]
    assert not any(x["turn"] == "mt-05#3" for x in m["core"]["clarify"]["precision"]["failures"])
    assert not any(x["turn"] == "mt-05#2" for x in m["core"]["clarify"]["precision"]["failures"])    # boundary 不计入 core 的精确率


def test_out_v1_system_behaviour_does_not_diverge_state():
    t = T(3, "你刚才说的那个网站是什么？", expect="observe", scope="out_v1")
    assert score.diverge_reason(t, {"status": "clarify"}) is None


# ---------- 10. 分母为零 ----------

def test_zero_denominator_is_na_not_zero_or_one():
    r = score.ratio([])
    assert r["rate"] is None and r["lower_bound"] is None and r["rate_excl_affected"] is None
    m = score.block([])
    assert m["completion"]["rate"] is None and m["hit6"]["rate"] is None and m["hit6"]["recall6_mean"] is None
    assert m["pollution"]["pollution_rate"] is None
    assert "N/A" in rm._fmt(r)
    s = score.arms_summary([], lambda r: True)
    assert s["arms"]["A"]["hit@6"] is None and s["n_comparable"] == 0


def test_acceptance_is_not_decided_in_sim_and_na_without_samples():
    m = score.split_scopes([])
    acc = rm.acceptance(m, {"invariant_violations": []}, sim=True)
    assert all(a["pass"] is None for a in acc)
    acc = rm.acceptance(m, {"invariant_violations": []}, sim=False)
    assert next(a for a in acc if "补全" in a["name"])["pass"] is None             # N/A 不判通过也不判不通过


# ---------- 11. 会话隔离 ----------

def test_sessions_are_isolated_and_ids_are_server_issued(monkeypatch):
    seen = []
    orig = ChatService.send_message

    def spy(self, *a, **kw):
        seen.append(kw.get("session_id"))
        out = orig(self, *a, **kw)
        seen.append(("out", out.session_id, out.pending_id))
        return out

    monkeypatch.setattr(ChatService, "send_message", spy)
    d1, d2 = d_campus(), d_campus()
    d2["id"] = "mt-02"
    d2["turns"][0]["user"] = "Lens 校区有人受伤该打什么电话？"
    d2["turns"][0]["slots"] = {"campus": {"value": "Lens", "source": "question"}}
    d2["turns"][1] = T(2, "那 Villeneuve d'Ascq 呢？", tags=["简单省略"], slots={"campus": {"value": "Villeneuve d'Ascq", "source": "question"}},
                       must=[["villeneuve"]], mnc=[{"slot": "campus", "value": "Lens"}])
    r, s, svc = run([d1, d2], gate_spring)
    assert s["isolation"]["distinct_sessions"] and s["isolation"]["leftover_threads"]["threads"] == 0
    assert svc.store.count() == 0                                              # 每段对话结束后会话被删除
    assert row(r, "mt-02#1")["sys"]["slots_used"]["campus"]["value"] == "Lens"
    assert row(r, "mt-02#2")["checks"]["completion"]["status"] == "ok"        # 没有带上第一段对话的 Lens 之外的东西
    assert seen[0] is None                                                     # 第一轮不带会话号
    first_sid = seen[1][1]
    assert seen[2] == first_sid                                                # 第二轮用系统返回的会话号
    other = [x for x in seen if isinstance(x, tuple)][2][1]
    assert other != first_sid


def test_result_files_hold_no_session_or_pending_tokens(monkeypatch):
    ids = []
    orig = ChatService.send_message

    def spy(self, *a, **kw):
        out = orig(self, *a, **kw)
        ids.extend(x for x in (out.session_id, out.pending_id) if x)
        return out

    monkeypatch.setattr(ChatService, "send_message", spy)
    r, s, _ = run([d_pause_choose(), d_campus()], gate_spring, phase="full")
    text = json.dumps({"summary": s, "rows": rm.finalize_rows(r["rows"])}, ensure_ascii=False)
    assert ids and all(i not in text for i in ids)
    assert "session_id" not in text and "pending_id" not in text.replace("typed_reply_sends_pending_id", "")
    assert "api_key" not in text.lower()


# ---------- 12. 费用统计与错误记录 ----------

def test_cost_is_recorded_per_stage_and_marked_simulated():
    r, s, _ = run([d_campus()], gate_spring, phase="full", judge=True)
    c = s["cost"]
    assert c["simulated"] is True and "不是真实费用" in c["note"]
    assert c["session"]["rewrite"]["calls"] >= 2 and c["session"]["answer"]["calls"] >= 2
    assert c["arms"]["rewrite"]["calls"] >= 1 and c["judge"]["judge"]["calls"] == 2
    assert c["total"]["total"]["cost"] == pytest.approx(sum(c[k]["total"]["cost"] for k in ("session", "arms", "judge")), abs=1e-3)
    assert s["quality_conclusion_allowed"] is False and "模拟运行" in s["banner"]


def test_replay_blocks_uncached_requests_records_them_and_never_hits_network(tmp_path, monkeypatch):
    sentinel = {"n": 0}
    real_post = httpx.post

    def boom(*a, **kw):
        sentinel["n"] += 1
        raise AssertionError("真实网络请求！")

    monkeypatch.setattr(httpx, "post", boom)
    r, s, _ = run([d_campus()], gate_spring, phase="full", mode="replay", arms=False)
    assert sentinel["n"] == 0                                                     # 闸门在 httpx.post 这一层，请求发不出去
    assert httpx.post is boom                                                     # 退出后原样还原
    assert s["replay"]["complete"] is False and s["replay"]["blocked"].get("rewrite", 0) >= 1
    assert s["quality_conclusion_allowed"] is False and "缓存缺失" in s["banner"]
    assert any(row_["sys"]["answer_error"] for row_ in r["rows"] if row_["sys"]["status"] == "completed")   # 生成失败如实记录
    ents = [e for row_ in r["rows"] for e in row_["sys"]["usage"]]
    assert ents and all(e.get("error") == "ConnectError" for e in ents)
    assert s["cost"]["total"]["total"]["cost"] == 0                              # 被拦下的调用没有费用


def test_replay_uses_existing_cache_read_only(tmp_path):
    """命中缓存的请求照常回放（费用记 0、标 cached）；不写回缓存文件。"""
    from app.llm import CallCache, role_config, request_body
    cache_dir = tmp_path / "llm"
    cfg = role_config("rewrite")
    prompt = "你好"
    body = request_body(cfg, [{"role": "user", "content": prompt}], 50, 0.0)
    key = CallCache.key(cfg, body)
    cache_dir.mkdir()
    entry = {"key": key, "role": "rewrite", "content": json.dumps({"queries": [{"fr": "a", "en": "b"}]}),
             "usage": {"model": "m", "prompt": 10, "completion": 5, "cache_hit": 0, "peak": False}}
    (cache_dir / "rewrite.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    before = (cache_dir / "rewrite.jsonl").read_text(encoding="utf-8")
    from app.llm import collect
    with offline.offline("replay", cache_dir, {"rewrite", "answer"}) as (guard, cc):
        with collect() as calls:
            out = chat_json(prompt, role="rewrite", max_tokens=50)
            with pytest.raises(LLMError):
                chat_json("没缓存的", role="answer", max_tokens=50)
        cc.put("rewrite", "k2", "{}", {})                                  # 只读：写不进去
    assert out["queries"][0]["fr"] == "a" and calls[0]["cached"] is True
    assert guard.blocked == [{"role": "answer"}]
    assert (cache_dir / "rewrite.jsonl").read_text(encoding="utf-8") == before and not (cache_dir / "answer.jsonl").exists()


def test_offline_context_restores_keys_and_network(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    monkeypatch.setattr(settings, "qwen_api_key", "")
    post = httpx.post
    with offline.offline("sim", None, set(), offline.simulated_model):
        assert settings.deepseek_api_key == "offline-placeholder" and httpx.post is not post
    assert settings.deepseek_api_key == "" and settings.qwen_api_key == "" and httpx.post is post


# ---------- 13. 公开和非公开隔离 ----------

def test_public_run_never_loads_private_dialogues_and_private_results_go_to_private_dir(tmp_path, monkeypatch):
    pub = rm.select_dialogues(False, None)
    assert pub and all(not d["private"] and d["id"].startswith("mt-") for d in pub)
    from types import SimpleNamespace
    p_pub = rm.result_path(SimpleNamespace(mode="sim", phase="rewrite", tag="x", private=False))
    p_priv = rm.result_path(SimpleNamespace(mode="sim", phase="rewrite", tag="x", private=True))
    assert common.PRIVATE_DIR not in p_pub.parents and common.PRIVATE_DIR in p_priv.parents
    assert p_pub.name == p_priv.name and p_pub != p_priv
    _mock_private_file(tmp_path, monkeypatch, "original")
    priv = rm.select_dialogues(True, None)
    assert {d["id"] for d in priv} >= {d["id"] for d in pub}                    # 全量 = 公开 + 非公开，反过来公开不含非公开


def test_existing_result_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "results_dir", lambda private: tmp_path)
    out = rm.result_path(rm.parse_args(["--mode", "sim", "--tag", "t1"]))
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="不覆盖"):
        rm.main(["--mode", "sim", "--tag", "t1", "--dialogue", "mt-01"])
    assert out.read_text(encoding="utf-8") == "{}"


def test_default_mode_is_offline_replay_and_phase_is_the_cheap_one():
    a = rm.parse_args([])
    assert a.mode == "replay" and a.phase == "rewrite" and not a.judge


# ---------- 14. 检索对照 A/B/C ----------

def test_arms_a_b_without_gold_and_c_is_na_with_missing_annotation_listed():
    r, s, _ = run([d_campus()], gate_spring)
    a = row(r, "mt-01#2")["arms"]
    assert a["A"]["question"] == "那 Lens 呢？" and a["B"]["question"] == row(r, "mt-01#2")["sys"]["standalone"]
    assert a["C"]["status"] == "N/A" and a["C"]["question"] is None and a["C"]["reason"].startswith("缺少人工标准完整问句")
    ctx = s["metrics"]["core"]["arms_context"]
    assert ctx["n_turns"] == 1 and ctx["n_comparable"] == 1
    assert ctx["arms"]["C"]["n"] == 0 and ctx["arms"]["C"]["hit@6"] is None
    assert ctx["missing_gold"] == ["mt-01#2"]
    assert ctx["arms"]["A"]["hit@6"] == 0.0 and ctx["arms"]["B"]["hit@6"] == 1.0     # 原句"那 Lens 呢？"没检到，补全后检到 Lens 的块


def test_arm_c_uses_only_independent_gold_never_keywords_or_system_output():
    gold = {"mt-01#2": "Lens 校区有人受伤应该打什么电话"}
    r, s, _ = run([d_campus()], gate_spring, gold=gold)
    c = row(r, "mt-01#2")["arms"]["C"]
    assert c["status"] == "ok" and c["question"] == gold["mt-01#2"]
    ctx = s["metrics"]["core"]["arms_context"]
    assert ctx["arms"]["C"]["n"] == 1 and ctx["missing_gold"] == []
    assert s["dataset"]["gold_standalone"] == 1
    # 数据集里只有 standalone_must 关键词时，不会生成 C 问句
    r2, _, _ = run([d_campus()], gate_spring)
    assert row(r2, "mt-01#2")["arms"]["C"]["question"] is None


def test_arm_with_non_llm_rewrite_is_excluded_not_compared(monkeypatch):
    monkeypatch.setattr(rm, "cached_rewrite", lambda q, cache, refresh, private=False, fresh=None: rewrite(q, use_llm=False))
    r, s, _ = run([d_campus()], gate_spring)
    ctx = s["metrics"]["core"]["arms_context"]
    assert ctx["n_comparable"] == 0 and ctx["excluded"] and "改写不是大模型结果" in ctx["excluded"][0]["reason"]


# ---------- 15. 调用约定 ----------

def test_invariants_flag_model_calls_in_clarify_and_resume():
    t = d_pause_choose()["turns"][1]
    res = {"status": "completed", "resumed": True, "retrieved": True, "calls": {"rewrite": 1, "clarify": 2, "generate": 1},
           "calls_observed": {"rewrite": 1, "answer": 1}}
    bad = score.invariants(t, res)
    assert any("追问判断" in b for b in bad) and any("恢复时又调用了改写" in b for b in bad) and any("重新检索" in b for b in bad)
    paused = {"status": "clarify", "calls": {"rewrite": 1, "clarify": 0, "generate": 1}, "calls_observed": {"rewrite": 1, "answer": 1}}
    assert any("暂停追问的这一轮调用了生成" in b for b in score.invariants(t, paused))
    mismatch = {"status": "completed", "calls": {"rewrite": 1, "clarify": 0, "generate": 1}, "calls_observed": {"rewrite": 2, "answer": 1}}
    assert any("次数不一致" in b for b in score.invariants(t, mismatch))


# ---------- 16. 探针 ----------

def test_pending_guard_probe_reports_api_gap_when_typed_path_has_no_pending_id():
    r, s, _ = run([d_campus()], gate_spring, probe=True, svc=NoPendingIdService(gate_fn=gate_spring))
    p = s["probes"][0]
    assert p["name"] == "pending_guard" and p["status"] == "gap" and "pending_id" in p["reason"]


def test_pending_guard_probe_pass_and_fail_when_service_accepts_pending_id(monkeypatch):
    # 当前 ChatService 已修复 M3 P0：旧 pending_id 打字回复应被 409 pending_mismatch 拒绝且 0 次模型调用
    r, s, _ = run([d_campus()], gate_spring, probe=True)
    assert s["probes"][0]["status"] == "pass"

    orig = ChatService.send_message

    def lax(self, *a, pending_id=None, **kw):                                   # 模拟旧编号被接受（M3 P0 的现象）
        if pending_id is not None and self.store._sessions:
            rec = next(iter(self.store._sessions.values()))
            if rec.pending is not None:
                pending_id = rec.pending.pending_id
        return orig(self, *a, pending_id=pending_id, **kw)

    monkeypatch.setattr(ChatService, "send_message", lax)
    r, s, _ = run([d_campus()], gate_spring, probe=True)
    assert s["probes"][0]["status"] == "fail"


def test_probe_not_applicable_when_gate_does_not_pause():
    r, s, _ = run([d_campus()], gate_never, probe=True)
    assert s["probes"][0]["status"] == "not_applicable"


# ---------- 17. 费用估算与数据集 ----------

def test_estimate_counts_calls_from_the_dataset_not_from_labels():
    dialogues = rm.select_dialogues(False, None)
    turns = [t for d in dialogues for t in d["turns"]]
    n_resume = sum(t.get("pending") == "resume" for t in turns)
    n_clarify = sum(t["expect"] == "clarify" for t in turns)
    rw = rm.estimate_for(dialogues, "rewrite", arms=False, judge=False, probe=False)
    assert rw == {"rewrite": len(turns) - n_resume}                              # 恢复轮不改写
    full = rm.estimate_for(dialogues, "full", arms=False, judge=True, probe=False)
    assert full["answer"] == len(turns) - n_clarify and full["judge"] < full["answer"]   # 暂停轮不生成；out_v1 不评判
    est = rm.estimate_costs(dialogues, "full", True, True, True)
    assert est["dev"]["total"] > 0 and est["formal"]["total"] > est["dev"]["total"]
    assert settings.llm_preset in ("dev", "formal")                              # 估算完成后预设已还原


def test_dataset_digest_changes_when_gold_or_dialogues_change():
    d = [d_campus()]
    a = rm.dataset_digest(d, {})["sha256"]
    assert rm.dataset_digest(d, {"mt-01#2": "x"})["sha256"] != a
    d[0]["turns"][0]["user"] += "！"
    assert rm.dataset_digest(d, {})["sha256"] != a


# ---------- 18. 模拟模型不读标注 ----------

def test_simulated_model_ignores_labels_and_is_deterministic():
    from app.retrieval.rewrite import history_rewrite_prompt
    body = {"messages": [{"role": "user", "content": history_rewrite_prompt("那 Lens 呢？", "Villeneuve 校区受伤电话", "campus=Villeneuve d'Ascq")}]}
    assert offline.infer_role(body) == "rewrite"
    a, b = offline.simulated_model(body, "rewrite"), offline.simulated_model(body, "rewrite")
    assert a == b
    data = json.loads(a["choices"][0]["message"]["content"])
    assert data["standalone"] == "Villeneuve 校区受伤电话 那 Lens 呢？" and data["uses_history"] is True    # 机械拼接：带着旧的 Villeneuve


# ---------- 19. Codex 复核回归：P0-1 要点覆盖下界 ----------

def _ans_row(tid, *, points=("p1",), expect="answer", scope="core", status="completed",
             answer="a [1]", found=True, answer_error=None, calls_gen=1, affected=()):
    ev = [[{"doc_id": "cl-090", "quote": "333"}]] if points else []
    srcs = [{"n": 1, "doc_id": "cl-090", "text": "333"}] if found else []
    return {
        "id": tid, "scope": scope, "expect": expect, "user": tid, "private": False,
        "state": {"affected_by": list(affected)},
        "_turn": {"evidence": ev, "points": list(points), "must_not_say": ["禁说"] if expect == "insufficient" else []},
        "sys": {"status": status, "skip_reason": "跳过原因" if status == "skipped" else None,
                "error": {"code": "RuntimeError", "status": None} if status == "error" else None,
                "standalone": tid, "answer": answer, "found": found, "sources": srcs, "warnings": [],
                "answer_error": answer_error, "verify": {}, "calls": {"generate": calls_gen},
                "usage": [], "timing_ms": {}, "hits": []},
    }


def test_point_coverage_lower_bound_codex_counterexample_generation_error():
    """Codex 反例：两轮有参考要点的核心应答题，第 1 轮覆盖率 1.0，第 2 轮 generation_error → 下界必须为 0.5。"""
    rows = [_ans_row("mt-x#1"), _ans_row("mt-x#2", answer="", found=False, answer_error="LLMError")]
    with offline.offline("sim", None, set(), offline.simulated_model):
        q, _ = rm.answer_quality(rows, judge=True)
    c = q["core"]
    assert c["point_coverage"] == 1.0
    assert c["point_coverage_den"] == 2 and c["point_coverage_scored"] == 1
    assert c["point_coverage_lower_bound"] == pytest.approx(0.5)
    assert c["point_coverage_missing"] == {"generation_error": 1, "judge_failed": 0, "unexpected_pause": 0, "not_run": 0}


def test_point_coverage_lower_bound_counts_all_failure_kinds_and_excludes_no_point_insufficient(monkeypatch):
    """生成失败、评判失败、意外暂停、未执行均按 0 计入下界并分别报告；无参考要点的 insufficient 不进入分母。"""
    rows = [
        _ans_row("mt-x#1"),                                                                # 正常 1.0
        _ans_row("mt-x#2", answer="", found=False, answer_error="LLMError"),               # generation_error
        _ans_row("mt-x#3"),                                                                # 模拟 judge_failed
        _ans_row("mt-x#4", status="clarify", answer="", found=False, calls_gen=0),         # unexpected_pause
        _ans_row("mt-x#5", status="skipped", answer="", found=False, calls_gen=0),         # not_run
        _ans_row("mt-x#6", points=(), expect="insufficient", answer="资料不足", found=True),  # 无要点 insufficient，不进分母
        _ans_row("mt-x#7", points=(), expect="insufficient", status="skipped", answer="", found=False, calls_gen=0),
    ]
    orig_judge = rm.run_answer.judge

    def flaky_judge(question, *a, **kw):
        if "mt-x#3" in question:
            raise LLMError("judge failed")
        return orig_judge(question, *a, **kw)

    monkeypatch.setattr(rm.run_answer, "judge", flaky_judge)
    with offline.offline("sim", None, set(), offline.simulated_model):
        q, _ = rm.answer_quality(rows, judge=True)
    c = q["core"]
    assert c["point_coverage"] == 1.0
    assert c["point_coverage_den"] == 5 and c["point_coverage_scored"] == 1
    assert c["point_coverage_lower_bound"] == pytest.approx(0.2)
    assert c["point_coverage_missing"] == {"generation_error": 1, "judge_failed": 1, "unexpected_pause": 1, "not_run": 1}


def test_point_coverage_lower_bound_all_failed_and_zero_denominator():
    """所有应答轮都没有成功生成时仍输出下界 0.0 与分母；仅有无要点 insufficient 时分母为 0、下界 N/A。"""
    all_fail = [
        _ans_row("mt-x#1", status="clarify", answer="", found=False, calls_gen=0),
        _ans_row("mt-x#2", status="error", answer="", found=False, calls_gen=0),
    ]
    q, _ = rm.answer_quality(all_fail, judge=True)
    assert q["n_items"] == 0 and "core" in q
    assert q["core"]["point_coverage"] is None
    assert q["core"]["point_coverage_den"] == 2 and q["core"]["point_coverage_scored"] == 0
    assert q["core"]["point_coverage_lower_bound"] == 0.0
    assert q["core"]["point_coverage_missing"] == {"generation_error": 0, "judge_failed": 0, "unexpected_pause": 1, "not_run": 1}

    zero_den = [_ans_row("mt-x#1", points=(), expect="insufficient", status="skipped", answer="", found=False, calls_gen=0)]
    q0, _ = rm.answer_quality(zero_den, judge=True)
    assert q0["core"]["point_coverage_den"] == 0 and q0["core"]["point_coverage_lower_bound"] is None


# ---------- 20. Codex 复核回归：P0-2 验收误判与 B/C 同分母配对 ----------

def test_incomplete_replay_never_passes_acceptance_and_report_matches_json():
    """Codex 反例：replay 缓存不完整时 quality_conclusion_allowed=False，任何验收项都不得 pass=True。"""
    r, s, _ = run([d_pause_choose()], gate_spring, mode="replay", arms=False)
    assert s["replay"]["complete"] is False and s["replay"]["blocked"].get("rewrite", 0) >= 1
    assert s["quality_conclusion_allowed"] is False and "缓存不完整" in s["quality_conclusion_reason"]
    assert all(a["pass"] is None for a in s["acceptance"])
    # 诊断指标照常保留
    rcl = next(a for a in s["acceptance"] if "召回率" in a["name"])
    assert rcl["value"] == 1.0 and rcl["pass"] is None
    rep = rm.format_report(s)
    assert "质量结论不可用" in rep and "✓" not in rep.splitlines()[-1]


def test_acceptance_zero_samples_partial_run_and_unevaluable_handling():
    # 1. 空样本：不该追问却追问和调用不变量均应输出 N/A（不能因 0 <= 1 / 0 == 0 判 pass=True）
    m = score.split_scopes([])
    acc = rm.acceptance(m, {"ran_turns": 0, "invariant_violations": []}, sim=False, conclusion_allowed=True)
    assert all(a["value"] is None and a["pass"] is None for a in acc)

    # 2. 部分对话运行：即使 live 模式且无阻塞，也标 quality_conclusion_allowed=False，不输出全量通过
    r, s, _ = run([d_campus()], gate_spring, mode="sim", arms=False)
    s2, _ = rm.build_summary(r, {}, mode="live", phase="rewrite", dialogues=[d_campus()], gold={},
                             env=rm.RunEnv(None, None, lambda: None, "m", False), partial_run=True)
    assert s2["partial_run"] is True and s2["quality_conclusion_allowed"] is False
    assert all(a["pass"] is None for a in s2["acceptance"])

    # 3. 含不可评样本时，即使有效样本 100% 通过，下界不达标也不能判通过
    m_un = score.split_scopes([])
    m_un["core"]["completion"] = {"num": 1, "den": 1, "rate": 1.0, "n_unevaluable": 1, "lower_bound": 0.5,
                                  "n_affected": 0, "rate_excl_affected": 1.0, "failures": [], "unevaluable": []}
    m_un["core"]["clarify"]["recall"] = {"num": 1, "den": 1, "rate": 1.0, "n_unevaluable": 1, "lower_bound": 0.5,
                                         "n_affected": 0, "rate_excl_affected": 1.0, "failures": [], "unevaluable": []}
    m_un["core"]["pollution"] = {"num": 1, "den": 1, "rate": 1.0, "pollution_rate": 0.0, "n_unevaluable": 1,
                                 "lower_bound": 0.5, "n_affected": 0, "rate_excl_affected": 1.0, "failures": [], "unevaluable": []}
    acc_un = rm.acceptance(m_un, {"ran_turns": 3, "invariant_violations": []}, sim=False, conclusion_allowed=True)
    assert next(a for a in acc_un if "补全" in a["name"])["pass"] is False
    assert next(a for a in acc_un if "召回率" in a["name"])["pass"] is False
    assert next(a for a in acc_un if "串话题" in a["name"])["pass"] is False


def test_bc_paired_compares_only_same_gold_turns_not_mismatched_denominators():
    """B 组有 3 轮（总命中 2 轮），但 C 组只有 2 轮标注且 B 在这 2 轮上全未命中（0/2 vs 2/2）：
    同分母配对差值应为 -2（验收不通过），不能拿总命中 2 - 2 = 0 误判通过。"""
    rows = [
        {"id": "mt-01#2", "t": 2, "action": "ask", "tags": ["简单省略"], "arms": {
            "A": {"status": "ok", "hit@6": 0.0, "recall@6": 0.0},
            "B": {"status": "ok", "hit@6": 1.0, "recall@6": 1.0},
            "C": {"status": "N/A", "reason": "缺少人工标准完整问句标注"},
        }},
        {"id": "mt-02#2", "t": 2, "action": "ask", "tags": ["简单省略"], "arms": {
            "A": {"status": "ok", "hit@6": 0.0, "recall@6": 0.0},
            "B": {"status": "ok", "hit@6": 0.0, "recall@6": 0.0},
            "C": {"status": "ok", "hit@6": 1.0, "recall@6": 1.0},
        }},
        {"id": "mt-03#2", "t": 2, "action": "ask", "tags": ["简单省略"], "arms": {
            "A": {"status": "ok", "hit@6": 0.0, "recall@6": 0.0},
            "B": {"status": "ok", "hit@6": 0.0, "recall@6": 0.0},
            "C": {"status": "ok", "hit@6": 1.0, "recall@6": 1.0},
        }},
    ]
    arm = score.arms_summary(rows, lambda r: True)
    assert arm["arms"]["B"]["num"] == 1 and arm["arms"]["B"]["n"] == 3
    assert arm["arms"]["C"]["num"] == 2 and arm["arms"]["C"]["n"] == 2
    assert arm["bc_paired"] == {"n": 2, "b_num": 0, "c_num": 2, "diff_num": -2, "b_hit@6": 0.0, "c_hit@6": 1.0}
    m = score.split_scopes([])
    m["core"]["arms_context"] = arm
    acc = rm.acceptance(m, {"ran_turns": 3, "invariant_violations": []}, sim=False, conclusion_allowed=True)
    bc_item = next(a for a in acc if "C 组" in a["name"])
    assert bc_item["value"] == -2 and bc_item["pass"] is False and "配对 2/3" in bc_item["note"]


# ---------- 21. Codex 复核回归：P1 费用估算口径 ----------

def test_estimate_breakdown_matches_actual_attach_arms_scope_and_cache_modes(tmp_path, monkeypatch):
    pub = rm.select_dialogues(False, None)
    bd_pub = rm.estimate_breakdown(pub, "rewrite", arms=True, judge=False, probe=True)
    assert bd_pub["arm_turns_total"] == 34
    assert bd_pub["arm_turns_first"] == 17 and bd_pub["arm_turns_context"] == 13 and bd_pub["arm_turns_other_followup"] == 4
    assert bd_pub["arms_rewrite_no_cache_upper"] > bd_pub["arms_rewrite_with_cache_upper"]
    # 传入 C 组人工标准问句后估算同步增加
    bd_gold = rm.estimate_breakdown(pub, "rewrite", arms=True, judge=False, probe=True, gold={"mt-01#2": "Lens 受伤电话"})
    assert bd_gold["arms_c_gold_unique"] == 1
    assert bd_gold["units"]["rewrite"] == bd_pub["units"]["rewrite"] + 1

    _mock_private_file(tmp_path, monkeypatch, "original")
    priv = rm.select_dialogues(True, None)
    bd_priv = rm.estimate_breakdown(priv, "full", arms=True, judge=True, probe=True)
    assert bd_priv["arm_turns_total"] == 36
    est = rm.estimate_costs(priv, "full", arms=True, judge=True, probe=True)
    assert est["calls_units_no_cache"]["rewrite"] > est["calls_units"]["rewrite"]
    assert est["formal_no_cache"]["total"] >= est["formal"]["total"]


# ---------- 22. E3 复核回归：失败归因去重、恢复零样本未判定、严格同义词与三组检索展示 ----------

def test_failure_attribution_separates_direct_cascade_skip_and_cancel_unevaluable():
    # 1) 应追问未追问 → 后续 choose 归入 cascade_skips，不再重复记入 direct_errors
    r1, s1, _ = run([d_pause_choose()], gate_never, arms=False)
    st1 = s1["state"]
    assert [e["turn"] for e in st1["direct_errors"]] == ["mt-08#1"]
    assert [e["turn"] for e in st1["cascade_skips"]] == ["mt-08#2"]
    assert st1["cancel_unevaluable"] == []
    assert row(r1, "mt-08#2")["state"]["direct_error"] is None
    assert row(r1, "mt-08#2")["state"]["cascade_skip"] is not None

    # 2) 应追问未追问 → 后续 cancel 归入 cancel_unevaluable，不误报“换题被当成恢复”
    r2, s2, _ = run([d_pause_cancel()], gate_never, arms=False)
    st2 = s2["state"]
    assert [e["turn"] for e in st2["direct_errors"]] == ["mt-12#1"]
    assert st2["cascade_skips"] == []
    assert [e["turn"] for e in st2["cancel_unevaluable"]] == ["mt-12#2"]
    assert row(r2, "mt-12#2")["state"]["direct_error"] is None

    # 3) 选项缺失（option_missing）仍是本轮直接错误
    r3, s3, _ = run([d_pause_choose()], gate_missing_iteem, arms=False)
    assert [e["turn"] for e in s3["state"]["direct_errors"]] == ["mt-08#2"]
    assert s3["state"]["cascade_skips"] == []


def test_resume_invariant_acceptance_is_undecided_when_resumed_turns_zero():
    m = score.split_scopes([])
    # ran_turns > 0 但 resumed_turns == 0：通用调用约定可判定通过，恢复调用约定必须未判定（None）
    acc0 = rm.acceptance(
        m,
        {"ran_turns": 10, "resumed_turns": 0, "invariant_violations": [],
         "general_invariant_violations": [], "resume_invariant_violations": []},
        sim=False, conclusion_allowed=True,
    )
    gen_item = next(a for a in acc0 if "追问判断 0 次" in a["name"])
    res_item = next(a for a in acc0 if "恢复 0 次改写" in a["name"])
    assert gen_item["value"] == 0 and gen_item["pass"] is True
    assert res_item["value"] is None and res_item["pass"] is None and "无实际恢复样本" in res_item["note"]

    # resumed_turns > 0 时恢复调用约定正常判定
    acc1 = rm.acceptance(
        m,
        {"ran_turns": 10, "resumed_turns": 2, "invariant_violations": [],
         "general_invariant_violations": [], "resume_invariant_violations": []},
        sim=False, conclusion_allowed=True,
    )
    res_item1 = next(a for a in acc1 if "恢复 0 次改写" in a["name"])
    assert res_item1["value"] == 0 and res_item1["pass"] is True


def test_strict_completion_equivalents_match_non_eu_without_loosening_positive():
    turn = T(2, "我不是欧盟的", tags=["复杂指代"],
             must=[["非欧盟", "non-eu", "hors ue", "outside the european union"], ["医保", "health insurance", "assurance"]])
    assert score.missing_must_groups(turn, "我不是欧盟的，刚到法国医保要怎么办？") == []
    assert score.missing_must_groups(turn, "我不属于欧盟，刚到法国医保怎么办？") == []
    # 肯定句“我是欧盟的”绝不能通过
    assert len(score.missing_must_groups(turn, "我是欧盟的，刚到法国医保要怎么办？")) == 1


def test_report_clearly_separates_arm_a_arm_b_and_actual_session_retrieval():
    r, s, _ = run([d_campus()], gate_spring, arms=True)
    ctx = s["metrics"]["core"]["arms_context"]
    assert ctx["actual_session"]["n"] == 1 and ctx["actual_session"]["hit@6"] == 1.0
    rep = rm.format_report(s)
    assert "A 原句(单轮改写)" in rep
    assert "B 补全句(单轮改写)" in rep
    assert "实际带历史会话" in rep
    assert "首次/直接错误" in rep and "前序失败跳过" in rep and "未追问取消不可评" in rep


def test_revised_dataset_selection_and_result_path_isolated(tmp_path, monkeypatch):
    from types import SimpleNamespace
    old = rm.select_dialogues(False, None)
    revised = rm.select_dialogues(False, None, "revised")
    assert len(old) == len(revised) == 17
    assert {d["id"] for d in old} == {d["id"] for d in revised}
    p_old = rm.result_path(SimpleNamespace(mode="replay", phase="rewrite", tag="x", private=False, dataset="original"))
    p_rev = rm.result_path(SimpleNamespace(mode="replay", phase="rewrite", tag="x", private=False, dataset="revised"))
    assert "-revised" in p_rev.name and "-revised" not in p_old.name and p_old != p_rev
    a = rm.parse_args(["--dataset", "revised"])
    assert a.dataset == "revised"
    _mock_private_file(tmp_path, monkeypatch, "revised")
    all_rev = rm.select_dialogues(True, None, "revised")
    assert len(all_rev) == 18 and any(d.get("private") for d in all_rev)


def _mock_private_file(tmp_path, monkeypatch, dataset="original"):
    """用公开对话复制成一条合法私有对话，避免公开测试依赖 Git 忽略的真实私有数据。"""
    source = cm.REVISED_PUBLIC_FILE if dataset == "revised" else cm.PUBLIC_FILE
    d = json.loads(source.read_text(encoding="utf-8").splitlines()[0])
    d = d | {"id": "mtp-01"}
    p = tmp_path / f"mock-private-{dataset}.jsonl"
    p.write_text(json.dumps(d, ensure_ascii=False) + "\n", encoding="utf-8")
    extra = tmp_path / f"mock-private-extra-{dataset}.json"
    extra.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cm, "REVISED_PRIVATE_FILE" if dataset == "revised" else "PRIVATE_FILE", p)
    monkeypatch.setattr(cm, "PRIVATE_EXTRA", extra)
    return p


def test_missing_private_file_request_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "PRIVATE_FILE", tmp_path / "missing-private.jsonl")
    monkeypatch.setattr(cm, "REVISED_PRIVATE_FILE", tmp_path / "missing-private-revised.jsonl")
    for dataset in ("original", "revised"):
        with pytest.raises(FileNotFoundError, match="缺少私有对话文件"):
            rm.select_dialogues(True, None, dataset)


def test_multiturn_format_report_marks_incomplete_cost_on_unknown_usage():
    """多轮评测报告与 cost.format_report 口径一致：含未知用量真实请求时明确标注已知小计与不完整。"""
    from evals import cost

    _, s, _ = run([d_campus()], gate_spring, mode="sim", arms=False)
    rep_cost = cost.report([
        {"role": "answer", "provider": "qwen", "request_model": "qwen3.7-flash", "error": "ReadTimeout"},
    ])
    s["cost"] = {"simulated": False, "total": rep_cost}
    text = rm.format_report(s)
    assert "合计 0.0000 元" not in text
    assert "已知费用小计 0.0000 元（总费用不完整：另有 1 次真实请求用量未知）" in text
