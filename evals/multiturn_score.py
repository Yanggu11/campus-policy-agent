"""多轮评测的逐轮判定和汇总指标（docs/multiturn-design.md 第 9 节、附录 A）。纯函数：不调模型、不连库。

输入：一段对话的标注（evals/multiturn-dev.jsonl 的一行）和运行程序记下的每轮系统输出（result 字典，见 run_multiturn.py）。
输出：每轮的判定记录（rec）和各范围（core / boundary）的汇总。标注只用来评分，不参与系统的任何决策。

判定记录 rec = {"status": "ok" | "fail" | "unevaluable", "reason": str, ...}
- ok / fail：这一轮在这项指标上实际执行了，对或错；
- unevaluable：没有系统输出可以评（用户动作无法执行、系统抛异常等），原因写在 reason 里，不静默跳过。

汇总 ratio(recs) 同时给出：
- rate：ok / (ok + fail)，没有有效样本时是 None（报告里写 N/A，不当作 0 分也不当作满分）；
- lower_bound：把 unevaluable 也算作失败的下界 ok / (ok + fail + unevaluable)，防止靠排除困难样本抬高成绩；
- rate_excl_affected：去掉"前序已经出错、状态已经偏离标注路径"的轮次后的比率，用来区分本轮直接错误和后续受影响。
  主指标 rate 不去掉这些轮次：系统在偏离的状态下答错，用户看到的也是错的。
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Callable, Iterable

from evals.check_multiturn import _forms
from evals.common import normalize, retrieval_scores, group_ranks

OK, FAIL, UNEVAL = "ok", "fail", "unevaluable"

COMPLETION_TAGS = {"简单省略", "复杂指代", "用户纠正", "跨学年"}     # 需要靠上文补全问句的类型
POLLUTION_TAGS = {"跨话题污染", "等待追问时换题"}                    # 换了话题，旧条件不能带过来
K = 6

# 严格等价同义词（仅收录与标注词语义完全等价、不放宽标准的表达，避免明显漏判；不修改冻结的数据集文件）
STRICT_COMPLETION_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "非欧盟": ("不是欧盟", "不属于欧盟"),
}


def rec(status: str, reason: str = "", **extra) -> dict:
    return {"status": status, "reason": reason, **extra}


def turn_id(dialogue_id: str, t: int) -> str:
    return f"{dialogue_id}#{t}"


# ---------- 单轮判定 ----------

def has_text(text: str, forms: Iterable[str]) -> bool:
    n = normalize(text or "")
    return any(normalize(f) in n for f in forms)


def carried_values(turn: dict, standalone: str, slots_used: dict) -> list[dict]:
    """must_not_carry 里被系统带进这一轮的条件：补全后的问句里出现，或者出现在这一轮用到的条件里。"""
    out = []
    for m in turn.get("must_not_carry") or []:
        slot, value = m["slot"], m["value"]
        where = []
        if has_text(standalone, _forms(slot, value)):
            where.append("standalone")
        if ((slots_used or {}).get(slot) or {}).get("value") == value:
            where.append("slots_used")
        if where:
            out.append({"slot": slot, "value": value, "where": where})
    return out


def expand_must_group(group: Iterable[str]) -> list[str]:
    out = list(group)
    for term in group:
        for eq in STRICT_COMPLETION_EQUIVALENTS.get(term, ()):
            if eq not in out:
                out.append(eq)
    return out


def missing_must_groups(turn: dict, text: str) -> list[list[str]]:
    return [g for g in turn["standalone_must"] if not has_text(text, expand_must_group(g))]


def is_completion_turn(turn: dict) -> bool:
    return turn["t"] > 1 and turn["action"] == "ask" and bool(COMPLETION_TAGS & set(turn["tags"]))


def not_run_reason(res: dict) -> str | None:
    """这一轮系统没有给出可评的输出时的原因；有输出返回 None。"""
    if res["status"] == "skipped":
        return res["skip_reason"]
    if res["status"] == "error":
        e = res.get("error") or {}
        return f"系统异常 {e.get('code')}" + (f"（HTTP {e['status']}）" if e.get("status") else "")
    return None


def slot_kind(turn: dict, slot: str, spec: dict) -> str:
    """标注里的一个条件属于哪一类：clarify（追问选的）、correction（纠正）、extracted（这句话里说的）、inherited（沿用前面的）。"""
    if spec["source"] in ("clarify", "correction"):
        return spec["source"]
    return "extracted" if has_text(turn["user"], _forms(slot, spec["value"])) else "inherited"


def check_turn(turn: dict, res: dict, *, prev_paused: bool, gold: str | None = None) -> dict[str, Any]:
    """一轮的全部判定。out_v1 只观察，不判定。"""
    if turn["scope"] == "out_v1":
        return {}
    checks: dict[str, Any] = {}
    why = not_run_reason(res)
    ran = why is None                                    # 系统给出了输出（回答或追问）
    expect = turn["expect"]
    paused = res["status"] == "clarify"

    # 1. 补全：补全后的问句含期望的词，且不带 must_not_carry
    if is_completion_turn(turn):
        if not ran:
            checks["completion"] = rec(UNEVAL, why)
        else:
            miss = missing_must_groups(turn, res["standalone"])
            carried = carried_values(turn, res["standalone"], {})        # 补全问句本身；条件另看 slot 指标
            checks["completion"] = rec(OK if not miss and not carried else FAIL,
                                       standalone=res["standalone"], missing=miss, carried=carried)

    # 2. 条件：召回（标注里应该用上的条件是否都用上、值对不对）和精确（系统用上的条件是否都应该用）
    expected = {s: v for s, v in (turn["slots"] or {}).items()}
    used = res.get("slots_used") or {}
    if expected or used:
        if not ran:
            checks["slot_recall"] = [rec(UNEVAL, why, slot=s, kind=slot_kind(turn, s, v)) for s, v in expected.items()]
        else:
            recall = []
            for s, v in expected.items():
                got = used.get(s)
                kind = slot_kind(turn, s, v)
                if got and got.get("value") == v["value"]:
                    recall.append(rec(OK, slot=s, kind=kind, source_ok=got.get("source") == v["source"],
                                      source=got.get("source")))
                else:
                    recall.append(rec(FAIL, "缺失" if not got else f"值不符：{got.get('value')}", slot=s, kind=kind))
            checks["slot_recall"] = recall
            checks["slot_precision"] = [
                rec(OK, slot=s) if s in expected and expected[s]["value"] == e.get("value")
                else rec(FAIL, f"多余或错值：{e.get('value')}", slot=s)
                for s, e in used.items()]

    # 3. 追问：精确率、召回率（恢复那一轮不会再追问，不进这两项）
    if turn.get("pending") != "resume":
        if expect == "clarify":
            if not ran:
                checks["clarify_recall"] = rec(UNEVAL, why)
            else:
                checks["clarify_recall"] = rec(OK if paused else FAIL, "" if paused else "应追问但没有追问")
                if paused:
                    want = turn["clarify"]
                    opts = [o["value"] for o in (res["clarify"] or {}).get("options", [])]
                    slot_ok = (res["clarify"] or {}).get("slot") == want["slot"]
                    absent = [o for o in want["options_must"] if o not in opts]
                    checks["clarify_slot"] = rec(OK if slot_ok else FAIL, "" if slot_ok else f"追问的是 {res['clarify'].get('slot')}")
                    checks["clarify_options"] = rec(OK if not absent else FAIL, "" if not absent else f"缺选项 {absent}",
                                                    options=opts)
        if paused:
            checks["clarify_precision"] = rec(OK if expect == "clarify" else FAIL,
                                              "" if expect == "clarify" else "不该追问却追问", rule=res.get("triggered_rule"))

    # 4. 换话题：旧条件不能带过来
    if POLLUTION_TAGS & set(turn["tags"]) and turn.get("must_not_carry"):
        if not ran:
            checks["pollution"] = rec(UNEVAL, why)
        else:
            carried = carried_values(turn, res["standalone"], used)
            checks["pollution"] = rec(FAIL if carried else OK, "带入旧条件" if carried else "", carried=carried)

    # 5. 追问恢复 / 换题取消
    if turn.get("pending") == "resume":
        checks["recovery"] = _check_recovery(turn, res, prev_paused)
    elif turn.get("pending") == "cancel":
        checks["cancel"] = _check_cancel(res, prev_paused)

    # 6. 逐轮标准证据 Hit@6：用系统这一轮（恢复的轮次用暂停那一轮）实际检索到的前 6 条
    if turn["evidence"]:
        if not ran:
            checks["hit6"] = rec(UNEVAL, why)
        elif res.get("hits") is None:
            checks["hit6"] = rec(UNEVAL, "系统没有暴露这一轮的检索结果")
        else:
            ranks = group_ranks(turn["evidence"], res["hits"][:K])
            sc = retrieval_scores(ranks)
            checks["hit6"] = rec(OK if sc["hit@6"] else FAIL, ranks=ranks, recall6=sc["recall@6"])
    return checks


def _check_recovery(turn: dict, res: dict, prev_paused: bool) -> dict:
    if res["status"] == "skipped":
        if res.get("skip_kind") == "option_missing":                 # 系统给的选项里没有标注要点的那个：恢复不了，算系统的失败
            return rec(FAIL, res["skip_reason"])
        return rec(UNEVAL, res["skip_reason"])
    if res["status"] == "error":
        return rec(FAIL, f"恢复被拒或出错：{(res.get('error') or {}).get('code')}")
    if res["status"] != "completed" or res.get("cancelled_pending"):
        return rec(FAIL, "打字回复没有被识别成选项，被当作新问题" if turn["action"] == "type" else "恢复没有完成")
    choice = turn["choice"]
    if choice != "all":
        got = next((e for s, e in (res.get("slots") or {}).items() if e.get("value") == choice and e.get("source") == "clarify"), None)
        if got is None:
            return rec(FAIL, f"恢复后会话里没有写入 {choice}（来源 clarify）")
    return rec(OK)


def _check_cancel(res: dict, prev_paused: bool) -> dict:
    if res["status"] == "error":
        return rec(FAIL, f"换题时出错：{(res.get('error') or {}).get('code')}")
    if res["status"] == "skipped":
        return rec(UNEVAL, res["skip_reason"])
    if not prev_paused:
        return rec(UNEVAL, "前序没有追问，没有旧问题可取消")
    if res.get("cancelled_pending"):
        return rec(OK)
    return rec(FAIL, "换题被当作选项恢复了旧问题")


# ---------- 一段对话 ----------

def diverge_reason(turn: dict, res: dict, *, prev_paused: bool = True) -> str | None:
    """这一轮本身是否引发了新的会话状态偏离（首次/直接错误）。
    前序未追问导致的被动跳过（skip_kind='no_pending'）和未发生追问导致的取消不可评（not prev_paused）
    不重复记为本轮直接错误，由 evaluate_dialogue 单独归类。"""
    st = res["status"]
    if st == "error":
        return "系统异常"
    if st == "skipped":
        if res.get("skip_kind") == "no_pending":
            return None
        return "用户动作无法执行：" + res["skip_reason"]
    if res.get("session_reset") and turn["t"] > 1:
        return "会话丢失"
    if turn["scope"] == "out_v1":
        return None
    if turn["expect"] == "clarify" and st != "clarify":
        return "应追问但没有追问"
    if turn["expect"] != "clarify" and st == "clarify":
        return "不该追问却追问"
    if turn.get("pending") == "resume" and res.get("cancelled_pending"):
        return "恢复被当成换题"
    if turn.get("pending") == "cancel" and prev_paused and not res.get("cancelled_pending"):
        return "换题被当成恢复"
    return None


def invariants_split(turn: dict, res: dict) -> tuple[list[str], list[str]]:
    """拆分为（追问判断与通用调用约定违例, 恢复调用约定违例），便于在恢复样本为 0 时分别判定。"""
    if res["status"] not in ("completed", "clarify"):
        return [], []
    general: list[str] = []
    resume_bad: list[str] = []
    rep, obs = res.get("calls") or {}, res.get("calls_observed") or {}
    if rep.get("clarify"):
        general.append(f"追问判断调用了模型 {rep['clarify']} 次（应为 0）")
    if res["status"] == "clarify" and (rep.get("generate") or obs.get("answer")):
        general.append("暂停追问的这一轮调用了生成")
    if res.get("resumed"):
        if rep.get("rewrite") or obs.get("rewrite"):
            resume_bad.append("恢复时又调用了改写")
        if res.get("retrieved"):
            resume_bad.append("恢复时重新检索了")
    for key, name in (("rewrite", "rewrite"), ("generate", "answer")):
        if key in rep and rep[key] != obs.get(name, 0):
            general.append(f"{key} 次数不一致：接口报告 {rep[key]}，实际观察到 {obs.get(name, 0)}")
    return general, resume_bad


def invariants(turn: dict, res: dict) -> list[str]:
    """设计稿 5.3 的调用次数约定：追问判断 0 次；暂停时不生成；恢复时不改写、不检索。"""
    general, resume_bad = invariants_split(turn, res)
    return general + resume_bad


def evaluate_dialogue(dlg: dict, results: list[dict], gold: dict[str, str] | None = None) -> list[dict]:
    """逐轮判定，明确区分本轮首次/直接错误、前序失败导致的跳过、未追问导致的取消不可评与受影响轮次。"""
    gold = gold or {}
    rows: list[dict] = []
    diverged: list[dict] = []                   # [{turn, reason}] 仅记真正的首次/直接错误
    prev_paused = False
    for turn, res in zip(dlg["turns"], results):
        tid = turn_id(dlg["id"], turn["t"])
        checks = check_turn(turn, res, prev_paused=prev_paused)
        affected_by = [d["turn"] for d in diverged]
        direct = diverge_reason(turn, res, prev_paused=prev_paused)
        cascade_skip = (res["skip_reason"] if res["status"] == "skipped" and res.get("skip_kind") == "no_pending" else None)
        cancel_uneval = (checks["cancel"]["reason"]
                         if turn.get("pending") == "cancel" and not prev_paused
                         and checks.get("cancel", {}).get("status") == UNEVAL else None)
        gen_inv, res_inv = invariants_split(turn, res)
        rows.append({
            "id": tid, "dialogue": dlg["id"], "t": turn["t"], "private": bool(dlg.get("private")),
            "scope": turn["scope"], "tags": turn["tags"], "action": turn["action"], "expect": turn["expect"],
            "pending_expected": turn.get("pending"), "user": turn["user"], "as_of": dlg["as_of"],
            "gold_standalone": gold.get(tid),
            "sys": res, "checks": checks,
            "invariants": gen_inv + res_inv,
            "invariants_general": gen_inv,
            "invariants_resume": res_inv,
            "state": {"direct_error": direct, "cascade_skip": cascade_skip,
                      "cancel_unevaluable": cancel_uneval, "affected_by": affected_by,
                      "not_run": not_run_reason(res)},
        })
        if direct:
            diverged.append({"turn": tid, "reason": direct})
        prev_paused = res["status"] == "clarify"
    return rows


# ---------- 汇总 ----------

def _flatten(rows: list[dict], key: str) -> list[dict]:
    out = []
    for r in rows:
        v = r["checks"].get(key)
        if v is None:
            continue
        for x in (v if isinstance(v, list) else [v]):
            out.append(x | {"turn": r["id"], "affected": bool(r["state"]["affected_by"])})
    return out


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def ratio(recs: list[dict]) -> dict:
    """分子、分母、比率；没有有效样本时比率是 None（N/A）。unevaluable 单列，并给出把它们算作失败的下界。"""
    ok = [r for r in recs if r["status"] == OK]
    fail = [r for r in recs if r["status"] == FAIL]
    un = [r for r in recs if r["status"] == UNEVAL]
    ev = ok + fail
    ev_direct = [r for r in ev if not r["affected"]]
    return {
        "num": len(ok), "den": len(ev), "rate": _rate(len(ok), len(ev)),
        "n_unevaluable": len(un), "lower_bound": _rate(len(ok), len(ev) + len(un)),
        "n_affected": len(ev) - len(ev_direct),
        "rate_excl_affected": _rate(sum(r["status"] == OK for r in ev_direct), len(ev_direct)),
        "failures": [{"turn": r["turn"], "reason": r["reason"], "affected": r["affected"]} for r in fail],
        "unevaluable": [{"turn": r["turn"], "reason": r["reason"]} for r in un],
    }


def _by(recs: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        groups[str(r.get(key))].append(r)
    return {k: ratio(v) for k, v in sorted(groups.items())}


def hit6_summary(rows: list[dict]) -> dict:
    recs = _flatten(rows, "hit6")
    out = ratio(recs)
    rec6 = [r["recall6"] for r in recs if r["status"] != UNEVAL]
    out["recall6_mean"] = statistics.mean(rec6) if rec6 else None
    return out


def clarify_summary(rows: list[dict]) -> dict:
    prec, rcl = ratio(_flatten(rows, "clarify_precision")), ratio(_flatten(rows, "clarify_recall"))
    # 统计非追问轮次（expect != "clarify" 且非恢复轮）的执行情况，用于判断“不该追问却追问 ≤ 1 次”是否有有效样本
    non_clar = [r for r in rows if r["scope"] != "out_v1" and r.get("pending_expected") != "resume" and r["expect"] != "clarify"]
    non_clar_ran = [r for r in non_clar if r["state"]["not_run"] is None]
    non_clar_un = [r for r in non_clar if r["state"]["not_run"] is not None]
    return {"precision": prec, "recall": rcl,
            "slot_correct": ratio(_flatten(rows, "clarify_slot")),
            "options_complete": ratio(_flatten(rows, "clarify_options")),
            "non_clarify_ran": len(non_clar_ran),
            "non_clarify_unevaluable": len(non_clar_un),
            "false_triggers": prec["den"] - prec["num"]}


def pollution_summary(rows: list[dict]) -> dict:
    out = ratio(_flatten(rows, "pollution"))
    out["pollution_rate"] = None if out["rate"] is None else 1 - out["rate"]     # 越低越好
    return out


def slot_summary(rows: list[dict]) -> dict:
    recall = _flatten(rows, "slot_recall")
    hit = [r for r in recall if r["status"] == OK]
    return {"recall": ratio(recall) | {"by_kind": _by(recall, "kind")},
            "precision": ratio(_flatten(rows, "slot_precision")),
            "source_match": {"num": sum(bool(r.get("source_ok")) for r in hit), "den": len(hit),
                             "rate": _rate(sum(bool(r.get("source_ok")) for r in hit), len(hit))}}


def arms_summary(rows: list[dict], subset: Callable[[dict], bool]) -> dict:
    """三组检索对照：A 不带历史（原句）、B 系统补全、C 人工标准问句。同一轮三组改写来源都是大模型时才进对照，其余单列原因。

    C 需要独立标注的完整问句（standalone_gold）。没有标注的轮次不用关键词拼，也不用系统结果代替，只记缺哪些。
    """
    sel = [r for r in rows if "arms" in r and subset(r)]
    out: dict[str, Any] = {"n_turns": len(sel), "arms": {}, "excluded": []}
    comparable = []
    for r in sel:
        a = r["arms"]
        bad = [f"{k}:{v['reason']}" for k, v in a.items() if v.get("status") == "N/A" and k != "C"]
        if bad:
            out["excluded"].append({"turn": r["id"], "reason": "；".join(bad)})
        else:
            comparable.append(r)
    out["n_comparable"] = len(comparable)
    for arm in "ABC":
        got = [r for r in comparable if r["arms"].get(arm, {}).get("status") != "N/A" and arm in r["arms"]]
        if not got:
            out["arms"][arm] = {"n": 0, "hit@6": None, "recall@6_mean": None}
            continue
        hit = sum(bool(r["arms"][arm]["hit@6"]) for r in got)
        out["arms"][arm] = {"n": len(got), "num": hit, "hit@6": hit / len(got),
                            "recall@6_mean": statistics.mean(r["arms"][arm]["recall@6"] for r in got)}
    # 同一批可比轮次上，实际带历史会话检索（带历史改写与槽位加词）的成绩，与单轮改写口径的 A/B 组明确区分
    act = [r for r in comparable if r.get("checks", {}).get("hit6", {}).get("status") in (OK, FAIL)]
    if act:
        a_hit = sum(r["checks"]["hit6"]["status"] == OK for r in act)
        out["actual_session"] = {"n": len(act), "num": a_hit, "hit@6": a_hit / len(act),
                                 "recall@6_mean": statistics.mean(r["checks"]["hit6"]["recall6"] for r in act)}
    else:
        out["actual_session"] = {"n": 0, "num": None, "hit@6": None, "recall@6_mean": None}
    # B/C 配对子集：只在同时具有有效系统补全（B）和有效人工标准问句（C）的同一批轮次上比较，避免不同分母直接相减
    paired = [r for r in comparable
              if r["arms"].get("B", {}).get("status") == "ok" and r["arms"].get("C", {}).get("status") == "ok"]
    if paired:
        b_hit = sum(bool(r["arms"]["B"]["hit@6"]) for r in paired)
        c_hit = sum(bool(r["arms"]["C"]["hit@6"]) for r in paired)
        out["bc_paired"] = {"n": len(paired), "b_num": b_hit, "c_num": c_hit, "diff_num": b_hit - c_hit,
                            "b_hit@6": b_hit / len(paired), "c_hit@6": c_hit / len(paired)}
    else:
        out["bc_paired"] = {"n": 0, "b_num": None, "c_num": None, "diff_num": None, "b_hit@6": None, "c_hit@6": None}
    out["missing_gold"] = [r["id"] for r in sel if r["arms"].get("C", {}).get("status") == "N/A"
                           and r["arms"]["C"].get("reason", "").startswith("缺少")]
    return out


def block(rows: list[dict]) -> dict:
    """一个计分范围（core 或 boundary）的全部指标。"""
    return {
        "n_turns": len(rows),
        "completion": ratio(_flatten(rows, "completion")),
        "slots": slot_summary(rows),
        "clarify": clarify_summary(rows),
        "pollution": pollution_summary(rows),
        "recovery": ratio(_flatten(rows, "recovery")),
        "cancel": ratio(_flatten(rows, "cancel")),
        "hit6": hit6_summary(rows),
        "arms_context": arms_summary(rows, lambda r: is_context_row(r)),
        "arms_all_ask": arms_summary(rows, lambda r: r["action"] == "ask"),
    }


def is_context_row(r: dict) -> bool:
    return r["t"] > 1 and r["action"] == "ask" and bool(COMPLETION_TAGS & set(r["tags"]))


def split_scopes(rows: list[dict]) -> dict:
    """core 正式计分；boundary 单独报告；out_v1 只给观察记录，不计分。"""
    core = [r for r in rows if r["scope"] == "core"]
    boundary = [r for r in rows if r["scope"] == "boundary"]
    obs = [{"id": r["id"], "user": r["user"], "status": r["sys"]["status"], "standalone": r["sys"].get("standalone"),
            "answer": r["sys"].get("answer"), "must_not_say_note": "观察记录，不计分"} for r in rows if r["scope"] == "out_v1"]
    return {"core": block(core), "boundary": block(boundary), "out_v1_observed": obs}


def state_summary(rows: list[dict]) -> dict:
    """本轮首次/直接错误、前序失败导致的跳过、未追问导致的取消不可评、受影响轮次及调用约定违例一览。"""
    direct = [{"turn": r["id"], "reason": r["state"]["direct_error"]} for r in rows if r["state"]["direct_error"]]
    cascade_skips = [{"turn": r["id"], "reason": r["state"]["cascade_skip"], "by": r["state"]["affected_by"]}
                     for r in rows if r["state"].get("cascade_skip")]
    cancel_un = [{"turn": r["id"], "reason": r["state"]["cancel_unevaluable"], "by": r["state"]["affected_by"]}
                 for r in rows if r["state"].get("cancel_unevaluable")]
    affected = [{"turn": r["id"], "by": r["state"]["affected_by"]} for r in rows if r["state"]["affected_by"]]
    not_run = [{"turn": r["id"], "reason": r["state"]["not_run"]} for r in rows if r["state"]["not_run"]]
    inv = [{"turn": r["id"], "violations": r["invariants"]} for r in rows if r["invariants"]]
    inv_gen = [{"turn": r["id"], "violations": r.get("invariants_general", r["invariants"])}
               for r in rows if r.get("invariants_general", r["invariants"])]
    inv_res = [{"turn": r["id"], "violations": r.get("invariants_resume", [])}
               for r in rows if r.get("invariants_resume")]
    ran = sum(r["sys"]["status"] in ("completed", "clarify") for r in rows)
    resumed = sum(bool(r["sys"].get("resumed")) for r in rows)
    return {"ran_turns": ran, "resumed_turns": resumed,
            "direct_errors": direct, "cascade_skips": cascade_skips, "cancel_unevaluable": cancel_un,
            "affected_turns": affected, "not_run_turns": not_run,
            "invariant_violations": inv, "general_invariant_violations": inv_gen,
            "resume_invariant_violations": inv_res}
