"""多轮对话评测运行程序（T08-M4，docs/multiturn-design.md 第 9 节）。

对每段多轮对话开一个独立会话，经真实的 ChatService（C1 会话图 + 追问门控 + G1 生成）按顺序执行各轮，显式开启追问，
会话号和待答编号都用系统实际返回的。评测程序不复制追问判断，不写会话槽位，不替系统选检索结果：
标注只用来评分，以及模拟数据集明确规定的用户动作（点选项、打字回复、换题）。

三种运行方式（默认 replay，不会产生任何费用）：
  uv run python -m evals.run_multiturn --mode sim                      # 确定性模拟模型：只验证流程和指标计算，不是质量结论
  uv run python -m evals.run_multiturn --mode replay [--phase full]     # 只读回放已有调用缓存，缺的请求被拦下并记数
  uv run python -m evals.run_multiturn --mode live --llm dev --phase rewrite --yes   # 真实调用（付费，需要负责人确认后才跑）
  uv run python -m evals.run_multiturn --estimate                       # 只估费用，不连库、不调模型
  加 --private：全量索引 + 非公开对话，结果写到 evals/private/results/

两个阶段分开报价（设计稿第 9 节）：
- rewrite（付费改写评测）：每轮只走到改写、检索、追问判断，不生成、不评判（生成函数被换成空实现，会话照常记录补全问句和条件）；
- full（付费回答评测）：每轮完整回答，--judge 时再评判（用 run_answer 里现成的评判和统计）。

指标定义（分子、分母、适用范围）见 evals/multiturn_score.py 的开头和 docs/multiturn-design.md 的 A.6。
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable
from unittest import mock

from app.agent import chat as chat_mod
from app.agent.chat import ChatError, ChatService
from app.agent.run import AskOptions, AskResult
from app.answer import Answer
from app.config import settings
from app.llm import PRESETS, collect, llm_summary, use_cache
from app.retrieval.pipeline import retrieve
from app.retrieval.rewrite import llm_variants
from evals import common, cost, multiturn_offline as offline, multiturn_score as score, run_answer, runopts
from evals.check_multiturn import DATASETS, check_structure, load_dialogues
from evals.common import EVALS_DIR, PRIVATE_DIR, group_ranks, load_cache, results_dir, retrieval_scores
from evals.run_retrieval import cached_rewrite

MODES = ("replay", "sim", "live")
PHASES = ("rewrite", "full")
GOLD_FILE = EVALS_DIR / "multiturn-dev-standalone-gold.json"          # 可选：{"mt-01#2": "人工写的完整问句"}
GOLD_PRIVATE = PRIVATE_DIR / "multiturn-dev-standalone-gold.json"
PROBE_Q1 = "交换生春季学期什么时候开学？"
PROBE_Q2 = "交换生春季学期什么时候结束？"
REPO = EVALS_DIR.parent
FINGERPRINT_FILES = ("app/agent/chat.py", "app/agent/ambiguity.py", "app/agent/slots.py", "app/agent/run.py",
                     "app/agent/graph.py", "app/retrieval/rewrite.py", "app/answer.py",
                     "evals/run_multiturn.py", "evals/multiturn_score.py", "evals/multiturn_offline.py")


@dataclass
class RunEnv:
    conn: Any
    index: Any
    get_embedder: Callable[[], Any]
    model: str
    private: bool
    has_vectors: bool = True
    index_epoch: int = 0


# ---------- 数据 ----------

def load_gold(private: bool) -> dict[str, str]:
    """独立标注的人工标准完整问句（C 组）。数据集本身只有 standalone_must 关键词，不允许拼成问句，也不拿系统结果代替。"""
    gold: dict[str, str] = {}
    for p in [GOLD_FILE] + ([GOLD_PRIVATE] if private else []):
        if p.exists():
            gold |= json.loads(p.read_text(encoding="utf-8"))
    return gold


def gold_for_turn(dlg: dict, turn: dict, gold: dict[str, str]) -> str | None:
    return turn.get("standalone_gold") or gold.get(score.turn_id(dlg["id"], turn["t"]))


def dataset_digest(dialogues: list[dict], gold: dict[str, str]) -> dict:
    raw = json.dumps({"dialogues": dialogues, "gold": gold}, ensure_ascii=False, sort_keys=True)
    turns = [t for d in dialogues for t in d["turns"]]
    return {"sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16], "dialogues": len(dialogues),
            "turns": len(turns), "scope": dict(Counter(t["scope"] for t in turns)),
            "private_dialogues": sum(bool(d.get("private")) for d in dialogues), "gold_standalone": len(gold)}


def code_fingerprint() -> dict:
    out = {}
    for f in FINGERPRINT_FILES:
        p = REPO / f
        if p.exists():
            out[f] = hashlib.sha256(p.read_bytes()).hexdigest()[:10]
    return out


def git_info() -> dict:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, timeout=10)
        return {"head": head.stdout.strip(), "uncommitted_files": len([x for x in dirty.stdout.splitlines() if x.strip()])}
    except (OSError, subprocess.SubprocessError):
        return {}


# ---------- 观察系统：检索结果和生成开关（只旁观或关闭，不改变系统的决策） ----------

class Capture:
    """旁观 C1 里的 prepare_question，记下每次检索的结果（Prepared）。不改参数、不改返回值。"""

    def __init__(self, orig: Callable | None = None):
        self.orig = orig
        self.prepared: list = []
        self.supported = orig is not None

    def __call__(self, *a, **kw):
        p = self.orig(*a, **kw)
        self.prepared.append(p)
        return p


@contextmanager
def capture_retrieval():
    """patch 不到（C1 改了名字）时不中断，只是这一轮的 Hit@6 记为不可评：系统没有暴露检索结果。"""
    orig = getattr(chat_mod, "prepare_question", None)
    cap = Capture(orig)
    if orig is None:
        yield cap
        return
    with mock.patch.object(chat_mod, "prepare_question", cap):
        yield cap


def _skip_generation(conn, index, get_embedder, model, prepared, opts, **kw) -> AskResult:
    """rewrite 阶段的生成：什么都不调，返回空回答。会话照常记录补全问句、条件和引用元数据。"""
    return AskResult(Answer(text="", found=False), prepared.rewrite, list(prepared.hits), prepared.mode,
                     {"retrieve": prepared.timing_retrieve, "generate": 0.0})


@contextmanager
def generation(phase: str):
    if phase == "full":
        yield
        return
    with mock.patch.object(chat_mod, "answer_prepared", _skip_generation):    # 属性不存在时直接报错，绝不静默地去付费生成
        yield


# ---------- 会话驱动 ----------

class DialogueState:
    def __init__(self, typed_pending_id: bool):
        self.sid: str | None = None
        self.pending: dict | None = None            # {"pending_id","values","slot","hits"}
        self.typed_pending_id = typed_pending_id
        self.sessions_seen: list[str] = []


def _base_result(turn: dict) -> dict:
    return {"status": "skipped", "skip_reason": None, "skip_kind": None, "error": None, "hits": None,
            "retrieved": False, "resumed": False, "usage": [], "calls": {}, "calls_observed": {},
            "wall_s": 0.0, "model_s": 0.0}


def _observed(usage: list[dict]) -> dict:
    out: dict[str, int] = {}
    for e in usage:
        r = e.get("role", "answer")
        out[r] = out.get(r, 0) + 1
    return out


def _map_output(out) -> dict:
    return {
        "status": out.status, "turn_no": out.turn, "session_reset": out.session_reset,
        "standalone": out.standalone, "lang": out.lang, "uses_history": out.uses_history,
        "resolution_mode": out.resolution_mode, "slots_used": out.slots_used, "slots": out.slots,
        "cancelled_pending": out.cancelled_pending, "triggered_rule": out.triggered_rule,
        "boundary_note": out.boundary_note, "calls": dict(out.calls),
        "clarify": ({"slot": out.clarify["slot"], "question": out.clarify["question"], "options": out.clarify["options"]}
                    if out.clarify else None),
        "answer": out.answer, "found": out.found, "sources": out.sources, "warnings": out.warnings,
        "answer_error": out.error, "rewrite": out.rewrite,
        "verify": {k: v for k, v in (out.verify or {}).items() if k != "usage"},
        "timing_ms": out.timing_ms,
    }


def run_turn(svc, env: RunEnv, opts: AskOptions, turn: dict, st: DialogueState, cap: Capture) -> dict:
    res = _base_result(turn)
    action = turn["action"]
    if turn.get("pending") == "resume":
        if st.pending is None:
            res |= {"skip_kind": "no_pending", "skip_reason": "前序没有追问，没有待恢复的问题，用户动作无法执行"}
            return res
        if action == "choose" and turn["choice"] not in st.pending["values"]:
            res |= {"skip_kind": "option_missing",
                    "skip_reason": f"系统给出的选项里没有 {turn['choice']}（只有 {st.pending['values']}），无法点选"}
            return res

    had_pending = st.pending is not None
    llm_variants.cache_clear()                      # 评测里每轮都真实走一遍改写，计数才准，也避免跨会话共用缓存
    cap.prepared.clear()
    t0 = time.perf_counter()
    out, err = None, None
    with collect() as usage:
        try:
            if action == "choose":
                out = svc.resume_clarify(env.conn, env.index, env.get_embedder, env.model, session_id=st.sid,
                                         choice=turn["choice"], opts=opts, pending_id=st.pending["pending_id"],
                                         index_epoch=env.index_epoch)
            else:
                kw = {}
                if action == "type" and had_pending and st.typed_pending_id:
                    kw["pending_id"] = st.pending["pending_id"]
                out = svc.send_message(env.conn, env.index, env.get_embedder, env.model, turn["user"], opts,
                                       session_id=st.sid, index_epoch=env.index_epoch, enable_clarify=True, **kw)
        except ChatError as e:
            err = {"code": e.code, "status": e.status_code}
        except Exception as e:      # noqa: BLE001  只记异常类型，不记消息：消息里可能带资料原文
            err = {"code": type(e).__name__, "status": None}
    res["wall_s"] = round(time.perf_counter() - t0, 4)
    res["usage"] = usage
    res["calls_observed"] = _observed(usage)
    res["model_s"] = round(sum(e.get("seconds") or 0 for e in usage if not e.get("cached")), 4)
    res["retrieved"] = bool(cap.prepared)
    if err is not None:
        return res | {"status": "error", "error": err}

    res |= _map_output(out)
    if st.sid is not None and out.session_id != st.sid:
        res["session_id_changed"] = True
    st.sid = out.session_id
    st.sessions_seen.append(out.session_id)
    fresh = cap.prepared[-1].hits if cap.prepared else None
    if out.status == "clarify":
        values = [o["value"] for o in out.clarify["options"]]
        st.pending = {"pending_id": out.pending_id, "values": values, "slot": out.clarify["slot"], "hits": fresh}
        res["hits"] = fresh
    else:
        if had_pending and not out.cancelled_pending:
            res["resumed"] = True
            res["hits"] = st.pending["hits"]          # 恢复不重新检索：用暂停那一轮的检索结果
        else:
            res["hits"] = fresh
        st.pending = None
    return res


def run_dialogue(svc, env: RunEnv, dlg: dict, cap: Capture, typed_pending_id: bool) -> tuple[list[dict], DialogueState]:
    opts = AskOptions.from_settings(include_private=env.private, has_vectors=env.has_vectors,
                                    as_of=date.fromisoformat(dlg["as_of"]), engine="graph")
    st = DialogueState(typed_pending_id)
    return [run_turn(svc, env, opts, t, st, cap) for t in dlg["turns"]], st


# ---------- 检索对照 A / B / C ----------

def arm_result(env: RunEnv, opts: AskOptions, question: str | None, evidence: list, arm_cache: dict, usage: list,
               private_q: bool, missing_reason: str = "") -> dict:
    if not question:
        return {"status": "N/A", "reason": missing_reason or "没有问句", "question": None}
    try:
        with collect() as calls:
            rw = cached_rewrite(question, arm_cache, False, private=private_q)
        usage += calls
        if rw.source != "llm":
            return {"status": "N/A", "question": question,
                    "reason": f"改写不是大模型结果（{rw.source}），三组口径不一致，不进对照"}
        hits = retrieve(env.conn, env.index, env.get_embedder, env.model, question, opts.k, opts.mode, True,
                        env.private, env.has_vectors, rw=rw, dedupe=opts.dedupe, versions=opts.versions,
                        as_of=opts.as_of).hits
    except Exception as e:      # noqa: BLE001
        return {"status": "N/A", "question": question, "reason": f"检索异常 {type(e).__name__}"}
    ranks = group_ranks(evidence, hits[:score.K])
    sc = retrieval_scores(ranks)
    return {"status": "ok", "question": question, "rewrite_source": rw.source, "ranks": ranks,
            "hit@6": sc["hit@6"], "recall@6": sc["recall@6"]}


def attach_arms(env: RunEnv, dlg: dict, rows: list[dict], gold: dict, arm_cache: dict) -> None:
    """三组用同样的索引、检索配置、日期和单轮改写路径，只有问句不同：
    A 本轮原话；B 系统实际补全的问句；C 独立标注的人工完整问句（没有标注就是 N/A，写明缺什么）。"""
    for row, turn in zip(rows, dlg["turns"]):
        s = row["sys"]
        if row["scope"] == "out_v1" or not turn["evidence"] or turn["action"] == "choose" \
                or s["status"] not in ("completed", "clarify") or s.get("resumed"):
            continue
        opts = AskOptions.from_settings(include_private=env.private, has_vectors=env.has_vectors,
                                        as_of=date.fromisoformat(dlg["as_of"]), engine="graph")
        usage: list[dict] = []
        g = gold_for_turn(dlg, turn, gold)
        row["arms"] = {
            "A": arm_result(env, opts, turn["user"], turn["evidence"], arm_cache, usage, bool(dlg.get("private"))),
            "B": arm_result(env, opts, s["standalone"], turn["evidence"], arm_cache, usage, bool(dlg.get("private"))),
            "C": arm_result(env, opts, g, turn["evidence"], arm_cache, usage, bool(dlg.get("private")),
                            missing_reason="缺少人工标准完整问句标注（数据集只有 standalone_must 关键词，不能拼成问句）"),
        }
        row["usage_arms"] = usage


# ---------- 探针：数据集覆盖不到的守卫 ----------

def probe_pending_guard(svc, env: RunEnv, as_of: date) -> dict:
    """旧 pending_id 不能被新问题的打字回复使用（M3 P0 的复现）：先后暂停两个问题，再用第一个问题的编号打字回复。
    只用公开资料；暂停的轮次不生成，被拒的回复 0 次模型调用。"""
    opts = AskOptions.from_settings(include_private=env.private, has_vectors=env.has_vectors, as_of=as_of, engine="graph")
    out: dict[str, Any] = {"name": "pending_guard", "usage": []}
    sid = None
    try:
        with collect() as usage:
            send = lambda msg, **kw: svc.send_message(env.conn, env.index, env.get_embedder, env.model, msg, opts,
                                                      session_id=sid, index_epoch=env.index_epoch, enable_clarify=True, **kw)
            llm_variants.cache_clear()
            o1 = send(PROBE_Q1)
            sid = o1.session_id
            if o1.status != "clarify":
                return out | {"status": "not_applicable", "reason": "第一个问题没有暂停追问，无法构造旧编号", "usage": usage}
            llm_variants.cache_clear()
            o2 = send(PROBE_Q2)
            if o2.status != "clarify" or o2.pending_id == o1.pending_id:
                return out | {"status": "not_applicable", "reason": "第二个问题没有产生新的待答问题", "usage": usage}
            if "pending_id" not in inspect.signature(svc.send_message).parameters:
                return out | {"status": "gap", "usage": usage,
                              "reason": "打字回复入口（send_message）不接受 pending_id，无法校验旧编号；"
                                        "HTTP /chat 带 message 时也不会校验 pending_id"}
            try:
                with collect() as reject_usage:
                    o3 = send("ITEEM", pending_id=o1.pending_id)
                usage += reject_usage
                out |= {"status": "fail", "reason": f"旧编号的打字回复被接受（{o3.status}）"}
            except ChatError as e:
                usage += reject_usage
                ok = e.status_code == 409 and e.code == "pending_mismatch" and len(reject_usage) == 0
                extra = f"，且触发了 {len(reject_usage)} 次模型调用" if reject_usage else ""
                out |= {"status": "pass" if ok else "fail",
                        "reason": f"被拒：{e.status_code} {e.code}{extra}"}
            out["usage"] = usage
    except Exception as e:      # noqa: BLE001
        out |= {"status": "error", "reason": f"异常 {type(e).__name__}"}
    finally:
        if sid:
            try:
                svc.delete_session(include_private=env.private, session_id=sid)
            except Exception:       # noqa: BLE001
                pass
    return out


# ---------- 执行与汇总 ----------

def execute(env: RunEnv, dialogues: list[dict], gold: dict[str, str], *, phase: str, arms: bool = True,
            probe: bool = True, svc=None) -> dict:
    svc = svc or ChatService()
    typed_pid = "pending_id" in inspect.signature(svc.send_message).parameters
    arm_cache = dict(load_cache(env.private))               # 只读副本：对照组的改写不写回历史改写缓存
    rows: list[dict] = []
    dialogue_rows: list[dict] = []
    all_sids: list[str] = []
    with capture_retrieval() as cap, generation(phase):
        for dlg in dialogues:
            results, st = run_dialogue(svc, env, dlg, cap, typed_pid)
            d_rows = score.evaluate_dialogue(dlg, results, gold)
            if arms:
                attach_arms(env, dlg, d_rows, gold, arm_cache)
            rows += d_rows
            sid = st.sid
            all_sids.append(sid or "")
            first_bad = next((r["id"] for r in d_rows if r["state"]["direct_error"]), None)
            dialogue_rows.append({"id": dlg["id"], "private": bool(dlg.get("private")), "turns": len(dlg["turns"]),
                                  "session_reset_turns": [r["t"] for r in d_rows if r["sys"].get("session_reset") and r["t"] > 1],
                                  "first_divergence": first_bad,
                                  "status": "clean" if first_bad is None else "diverged"})
            if sid:
                try:
                    svc.delete_session(include_private=env.private, session_id=sid)
                except Exception:       # noqa: BLE001
                    pass
        probes = []
        if probe:
            first = dialogues[0] if dialogues else None
            probes.append(probe_pending_guard(svc, env, date.fromisoformat(first["as_of"]) if first else date(2026, 12, 11)))
    leftover = svc.checkpoint_stats() if hasattr(svc, "checkpoint_stats") else None
    return {"rows": rows, "dialogues": dialogue_rows, "probes": probes, "retrieval_capture": cap.supported,
            "typed_pending_id": typed_pid, "leftover_threads": leftover,
            "distinct_sessions": len({s for s in all_sids if s}) == len([s for s in all_sids if s])}


def _unscored_kind(s: dict) -> str:
    if s["status"] == "clarify":
        return "unexpected_pause"
    if s["status"] == "skipped":
        return "skipped"
    if s["status"] == "error":
        return "error"
    return "no_answer"


def answer_items(rows: list[dict]) -> tuple[list[dict], dict[str, dict], list[dict]]:
    """把计分轮次里系统给出回答的那些，整理成 run_answer 的评判和统计认识的题与行。
    系统没有回答（意外暂停、异常、用户动作无法执行）的轮次单列原因和类别，不静默丢掉。"""
    items, ans_rows, unscored = [], {}, []
    for r in rows:
        if r["scope"] == "out_v1" or r["expect"] not in ("answer", "insufficient"):
            continue
        t = r["_turn"]
        s = r["sys"]
        if s["status"] != "completed" or not (s.get("calls", {}).get("generate") or s.get("answer") or s.get("answer_error")):
            unscored.append({"turn": r["id"], "scope": r["scope"], "affected": bool(r["state"]["affected_by"]),
                             "expect": r["expect"], "has_points": bool(t["points"]), "kind": _unscored_kind(s),
                             "reason": score.not_run_reason(s) or "系统没有生成回答（意外暂停追问）"})
            continue
        items.append({
            "id": r["id"], "type": "multiturn", "question": f"{s['standalone']}（用户原话：{r['user']}）",
            "answerable": r["expect"] == "answer", "refuse_kind": "insufficient" if r["expect"] == "insufficient" else None,
            "evidence": t["evidence"], "answer_points": t["points"], "missing_point": t["must_not_say"],
            "private": r["private"], "_affected": bool(r["state"]["affected_by"]), "_scope": r["scope"]})
        cited_text = {x["text"] for x in s["sources"]}
        uncited = [{"citation": h.citation, "doc_id": h.doc_id, "validity": h.validity, "access": h.access,
                    "version": h.version_code, "version_note": h.version_note, "text": h.text}
                   for h in (s.get("hits") or []) if h.text not in cited_text]
        ans_rows[r["id"]] = {
            "question": items[-1]["question"], "answer": s["answer"] or "", "found": s["found"], "warnings": s["warnings"],
            "error": s["answer_error"], "sources": s["sources"], "uncited_context": uncited, "verify": s["verify"],
            "llm_calls": s["calls"].get("generate", 0),
            "usage_rewrite": [], "usage_answer": [e for e in s["usage"] if e.get("role") == "answer"],
            "latency": {"retrieve": (s.get("timing_ms") or {}).get("retrieve", 0) / 1000,
                        "generate": (s.get("timing_ms") or {}).get("generate", 0) / 1000}}
    return items, ans_rows, unscored


def _point_coverage_lower_bound(sub_items: list[dict], sub_unscored: list[dict], scores: dict[str, dict]) -> dict:
    """固定分母为该范围内全部有参考要点（points 非空）的应答轮次；
    生成失败、评判失败、意外暂停、未执行等未取得有效得分的轮次按 0 贡献计入下界，并分别报告失败数。
    无参考要点的 insufficient 轮次不进入分母。"""
    pts_items = [i for i in sub_items if i["answer_points"]]
    pts_unscored = [u for u in sub_unscored if u["has_points"]]
    den = len(pts_items) + len(pts_unscored)
    scored_vals: list[float] = []
    missing = {"generation_error": 0, "judge_failed": 0, "unexpected_pause": 0, "not_run": 0}
    for it in pts_items:
        sc = scores[it["id"]]
        if sc.get("generation_error"):
            missing["generation_error"] += 1
        elif sc.get("judge_failed") or "points" not in sc:
            missing["judge_failed"] += 1
        else:
            scored_vals.append(float(sc["points"]))
    for u in pts_unscored:
        if u["kind"] == "unexpected_pause":
            missing["unexpected_pause"] += 1
        else:
            missing["not_run"] += 1
    return {
        "point_coverage_den": den,
        "point_coverage_scored": len(scored_vals),
        "point_coverage_lower_bound": (sum(scored_vals) / den) if den else None,
        "point_coverage_missing": missing,
    }


def code_level_quality(items: list[dict], scores: dict[str, dict]) -> dict:
    """没有评判时只能算代码层面的两项：误拒（found=false）和证据引用（引用的原文含标准证据片段）。要点覆盖、引用正确、无依据断言需要评判。"""
    ans = [scores[i["id"]] for i in items if i["evidence"] and not scores[i["id"]].get("generation_error")]
    given = [s for s in ans if not s["refused"]]
    return {"n_with_evidence": len(ans), "false_refusal_rate": sum(s["refused"] for s in ans) / len(ans) if ans else None,
            "evidence_cited": statistics.mean(s["evidence_cited"] for s in given) if given else None,
            "note": "没有评判：要点覆盖、引用正确率、无依据断言率不可算（N/A）"}


def answer_quality(rows: list[dict], judge: bool) -> tuple[dict, list[dict]]:
    items, ans_rows, unscored = answer_items(rows)
    if items:
        if judge:
            scores, _ = run_answer.judge_and_score(items, ans_rows)
        else:
            for it in items:
                ans_rows[it["id"]]["usage_judge"] = []
            scores = {it["id"]: run_answer.score_item(it, ans_rows[it["id"]]) for it in items}
    else:
        scores = {}
    out: dict[str, Any] = {"n_items": len(items), "judged": judge, "unscored": unscored}
    scopes = (
        ("core", lambda i: i["_scope"] == "core", lambda u: u["scope"] == "core"),
        ("boundary", lambda i: i["_scope"] == "boundary", lambda u: u["scope"] == "boundary"),
        ("core_excl_affected", lambda i: i["_scope"] == "core" and not i["_affected"],
         lambda u: u["scope"] == "core" and not u["affected"]),
    )
    for name, sel_i, sel_u in scopes:
        sub_i = [i for i in items if sel_i(i)]
        sub_u = [u for u in unscored if sel_u(u)]
        if not sub_i and not sub_u:
            continue
        if sub_i:
            block_q = run_answer.summarize(sub_i, scores, [], None, None) if judge else code_level_quality(sub_i, scores)
        else:
            block_q = {"n_answerable": 0, "n_unanswerable": 0, "n_insufficient": 0, "n_generation_errors": 0,
                       "point_coverage": None, "citation_precision": None, "false_refusal_rate": None,
                       "ungrounded_claim_rate": None, "miss_refusal_rate": None} if judge else {
                "n_with_evidence": 0, "false_refusal_rate": None, "evidence_cited": None,
                "note": "没有成功生成的回答；且未开启评判"}
        if judge:
            block_q |= _point_coverage_lower_bound(sub_i, sub_u, scores)
        out[name] = block_q
    by_id = {r["id"]: r for r in rows}
    for it in items:
        r = by_id[it["id"]]
        r["answer_score"] = scores[it["id"]]
        r["judge"] = ans_rows[it["id"]].get("judge")
        r["usage_judge"] = ans_rows[it["id"]].get("usage_judge", [])
    return out, [e for it in items for e in ans_rows[it["id"]].get("usage_judge", [])]


def finalize_rows(rows: list[dict]) -> list[dict]:
    """去掉内存里的对象，换成可以存盘的摘要；不存会话号、待答编号。"""
    out = []
    for r in rows:
        r = {k: v for k, v in r.items() if k != "_turn"}
        s = dict(r["sys"])
        hits = s.pop("hits", None)
        s["retrieved_top"] = None if hits is None else [
            {"doc_id": h.doc_id, "section_id": h.section_id, "chunk_ids": list(h.chunk_ids), "citation": h.citation}
            for h in hits[:score.K]]
        r["sys"] = s
        out.append(r)
    return out


def calls_summary(rows: list[dict]) -> dict:
    rep, obs = Counter(), Counter()
    cached, real = Counter(), Counter()
    kinds: dict[str, Counter] = {"paused": Counter(), "resumed": Counter(), "asked": Counter()}
    for r in rows:
        s = r["sys"]
        for k, v in (s.get("calls") or {}).items():
            rep[k] += v
            kind = "paused" if s["status"] == "clarify" else ("resumed" if s.get("resumed") else "asked")
            kinds[kind][k] += v
        for e in s["usage"]:
            (cached if e.get("cached") else real)[e.get("role", "answer")] += 1
        for k, v in s["calls_observed"].items():
            obs[k] += v
    return {"reported": dict(rep), "observed_total": dict(obs), "observed_real": dict(real), "observed_cached": dict(cached),
            "reported_by_kind": {k: dict(v) for k, v in kinds.items()}}


def timing_summary(rows: list[dict]) -> dict:
    ran = [r["sys"] for r in rows if r["sys"]["status"] in ("completed", "clarify")]
    pct = lambda xs, q: (statistics.quantiles(xs, n=20)[q - 1] if len(xs) >= 2 else (xs[0] if xs else None))
    wall = [s["wall_s"] for s in ran]
    non_model = [max(0.0, s["wall_s"] - s["model_s"]) for s in ran]
    return {"turns": len(ran), "wall_p50": round(statistics.median(wall), 3) if wall else None,
            "wall_p95": round(pct(wall, 19), 3) if wall else None,
            "non_model_p50": round(statistics.median(non_model), 3) if non_model else None,
            "non_model_p95": round(pct(non_model, 19), 3) if non_model else None,
            "note": "non_model = 整轮耗时减去模型调用耗时，含检索和向量计算，不是设计稿里'会话层本身 < 50 毫秒'的口径"}


def all_usage(rows: list[dict], extra: list[dict]) -> dict:
    session = [e for r in rows for e in r["sys"]["usage"]]
    arms = [e for r in rows for e in r.get("usage_arms", [])]
    judge = [e for r in rows for e in r.get("usage_judge", [])]
    return {"session": session, "arms": arms, "judge": judge, "probe": extra}


def cost_summary(parts: dict, simulated: bool) -> dict:
    out = {name: cost.report(es) for name, es in parts.items() if es}
    out["total"] = cost.report([e for es in parts.values() for e in es])
    out["simulated"] = simulated
    if simulated:
        out["note"] = "模拟模型的 token 是按文本长度折算的假数字，只用来验证费用统计流程，不是真实费用"
    return out


def acceptance(metrics: dict, state: dict, sim: bool = False, *, conclusion_allowed: bool | None = None,
               conclusion_reason: str = "") -> list[dict]:
    """设计稿第 9 节事先写定的通过条件里，本程序能算的几条。
    模拟运行、缓存不完整的回放、部分对话运行等质量结论不可用场景下，全部不判通过（pass=None）。"""
    allowed = (not sim) if conclusion_allowed is None else bool(conclusion_allowed)
    if not allowed and not conclusion_reason:
        conclusion_reason = "模拟运行不判定"
    core = metrics["core"]
    comp = core["completion"]
    poll = core["pollution"]
    clar = core["clarify"]
    rcl = clar["recall"]
    ctx_block = core["arms_context"]
    ctx = ctx_block["arms"]
    bc = ctx_block.get("bc_paired") or {"n": 0, "diff_num": None}
    non_clar_ran = clar.get("non_clarify_ran", 0)
    non_clar_un = clar.get("non_clarify_unevaluable", 0)
    false_triggers = clar.get("false_triggers", clar["precision"]["den"] - clar["precision"]["num"])
    ran_turns = state.get("ran_turns", 0)

    def _eval(name: str, value, ok_fn, extra_note: str = "", uneval_fail: str = "") -> dict:
        if value is None:
            return {"name": name, "value": None, "pass": None, "note": extra_note or "无有效样本（N/A）"}
        if not allowed:
            note = conclusion_reason + (f"；{extra_note}" if extra_note else "")
            return {"name": name, "value": value, "pass": None, "note": note}
        if uneval_fail:
            return {"name": name, "value": value, "pass": False, "note": uneval_fail}
        return {"name": name, "value": value, "pass": bool(ok_fn(value)), "note": extra_note}

    comp_uf = (f"含 {comp['n_unevaluable']} 轮不可评，下界 {comp['lower_bound']:.3f} < 0.9"
               if comp["n_unevaluable"] and (comp["lower_bound"] is None or comp["lower_bound"] < 0.9) else "")
    poll_uf = (f"含 {poll['n_unevaluable']} 轮不可评，无法确认零串话题" if poll["n_unevaluable"] else "")
    rcl_uf = (f"含 {rcl['n_unevaluable']} 轮应追问不可评，未全部触发" if rcl["n_unevaluable"] else "")
    fp_val = false_triggers if non_clar_ran > 0 else None
    fp_uf = (f"含 {non_clar_un} 轮非追问轮不可评，最坏误触发 {false_triggers + non_clar_un} > 1"
             if fp_val is not None and non_clar_un and (false_triggers + non_clar_un > 1) else "")
    ab_diff = None if None in (ctx["A"]["hit@6"], ctx["B"]["hit@6"]) else ctx["B"]["hit@6"] - ctx["A"]["hit@6"]
    bc_diff = bc["diff_num"] if bc.get("n") else None
    bc_note = f"配对 {bc['n']}/{ctx_block['n_turns']} 轮" if bc.get("n") else "缺少人工标准完整问句标注（N/A）"
    resumed_turns = state.get("resumed_turns", 0)
    gen_inv = state.get("general_invariant_violations", state.get("invariant_violations", []))
    res_inv = state.get("resume_invariant_violations", [])
    gen_inv_val = len(gen_inv) if ran_turns > 0 else None
    res_inv_val = len(res_inv) if resumed_turns > 0 else None

    return [
        _eval("追问轮补全正确率 ≥ 90%", comp["rate"], lambda v: v >= 0.9, uneval_fail=comp_uf),
        _eval("换话题轮串话题率 = 0", poll["pollution_rate"], lambda v: v == 0, uneval_fail=poll_uf),
        _eval("应追问的全部触发（追问召回率 = 100%）", rcl["rate"], lambda v: v == 1.0, uneval_fail=rcl_uf),
        _eval("不该追问却追问 ≤ 1 次", fp_val, lambda v: v <= 1, uneval_fail=fp_uf),
        _eval("追问轮 Hit@6：B 组明显高于 A 组（差值 > 0）", ab_diff, lambda v: v > 0),
        _eval("追问轮 Hit@6：B 组 ≥ C 组 − 1 轮", bc_diff, lambda v: v >= -1, extra_note=bc_note),
        _eval("追问判断 0 次模型调用、暂停不生成且调用计数一致", gen_inv_val, lambda v: v == 0),
        _eval("恢复 0 次改写且不重新检索", res_inv_val, lambda v: v == 0,
              extra_note=f"恢复样本 {resumed_turns} 轮" if resumed_turns > 0 else "无实际恢复样本（resumed_turns=0），未判定"),
    ]


def build_summary(run: dict, args_info: dict, *, mode: str, phase: str, dialogues: list[dict], gold: dict,
                  env: RunEnv, guard=None, judge: bool = False, partial_run: bool = False) -> tuple[dict, list[dict]]:
    rows = run["rows"]
    tmap = {score.turn_id(d["id"], t["t"]): t for d in dialogues for t in d["turns"]}
    for r in rows:
        r["_turn"] = tmap[r["id"]]
    quality, judge_usage = ({}, [])
    if phase == "full":
        quality, judge_usage = answer_quality(rows, judge)
    metrics = score.split_scopes(rows)
    state = score.state_summary(rows)
    sim = mode == "sim"
    blocked = guard.blocked_by_role() if (guard is not None and mode == "replay") else {}
    reasons: list[str] = []
    if sim:
        reasons.append("模拟运行：仅验证程序流程和指标计算，不能作为真实质量结论")
    if blocked:
        parts = "、".join(f"{k}={v}" for k, v in sorted(blocked.items()))
        reasons.append(f"只读回放缓存不完整（缓存缺失，被拦下：{parts}），缺失轮次非真实模型结果")
    if partial_run:
        reasons.append(f"仅运行了部分对话（{len(dialogues)} 段），不构成全量验收结论")
    conclusion_allowed = not reasons
    conclusion_reason = "；".join(reasons)
    probe_usage = [e for p in run["probes"] for e in p.pop("usage", [])]
    usage = all_usage(rows, probe_usage)
    summary = {
        "mode": mode, "phase": phase, "simulated": sim, "partial_run": partial_run,
        "quality_conclusion_allowed": conclusion_allowed,
        "quality_conclusion_reason": conclusion_reason,
        "banner": conclusion_reason,
        "config": {
            "llm": llm_summary(), "llm_preset": settings.llm_preset, "engine": "graph（多轮会话内部固定）",
            "enable_clarify": True, "retrieval_mode": "hybrid", "k": settings.answer_k,
            "version_rules": settings.version_rules, "include_private": env.private,
            "index_scope": "全量（含非公开）" if env.private else "公开",
            "index_chunks": len(env.index.chunk_ids) if getattr(env.index, "chunk_ids", None) is not None else None,
            "embedding_model": settings.embedding_model, "index_epoch": env.index_epoch,
            "as_of": sorted({d["as_of"] for d in dialogues}),
            "generation": "skipped（rewrite 阶段，生成函数换成空实现）" if phase == "rewrite" else "real",
            "judge": judge, "arms": any("arms" in r for r in rows),
            "typed_reply_sends_pending_id": run["typed_pending_id"],
            "retrieval_capture": run["retrieval_capture"], "sim_model": offline.sim_signature() if sim else None,
        } | args_info,
        "code": code_fingerprint(), "git": git_info(),
        "dataset": dataset_digest(dialogues, gold),
        "dialogues": run["dialogues"], "state": state, "metrics": metrics, "answer_quality": quality,
        "calls": calls_summary(rows), "timing": timing_summary(rows), "cost": cost_summary(usage, sim),
        "probes": run["probes"], "isolation": {"distinct_sessions": run["distinct_sessions"],
                                               "leftover_threads": run["leftover_threads"]},
        "replay": {"blocked": blocked, "complete": not blocked} if mode == "replay" else None,
        "caveats": [
            "未引用上下文用检索首轮前 6 条近似（系统接口没有返回 Answer.context），无依据断言率可能偏高",
            "对照组 A/B/C 走单轮改写路径；系统实际检索用的是带历史的改写，Hit@6 另列（metrics.*.hit6）",
        ],
    }
    summary["acceptance"] = acceptance(metrics, state, sim, conclusion_allowed=conclusion_allowed,
                                       conclusion_reason=conclusion_reason)
    return summary, judge_usage


# ---------- 费用估算（不调模型） ----------

def estimate_breakdown(dialogues: list[dict], phase: str, arms: bool, judge: bool, probe: bool,
                       gold: dict[str, str] | None = None, no_cache: bool = False) -> dict:
    """按实际执行路径拆解调用量：区分确定调用上界与按 pricing.json 历史均值折算的部分。"""
    gold = gold or {}
    turns = [(d, t) for d in dialogues for t in d["turns"]]
    ask = [(d, t) for d, t in turns if t.get("pending") != "resume"]                     # 每个走检索的轮次 1 次会话改写
    gen = [(d, t) for d, t in turns if t["expect"] != "clarify"]                        # 暂停的轮次不生成
    judged = [(d, t) for d, t in gen if t["scope"] != "out_v1" and t["expect"] in ("answer", "insufficient")]
    # 与 attach_arms 实际条件完全一致：非 out_v1、有证据、非恢复、非 choose
    arm_turns = [(d, t) for d, t in ask if t["scope"] != "out_v1" and t["evidence"] and t["action"] != "choose"]
    first_arm = [(d, t) for d, t in arm_turns if t["t"] == 1]
    non_first_arm = [(d, t) for d, t in arm_turns if t["t"] > 1]
    ctx_arm = [(d, t) for d, t in non_first_arm if set(t["tags"]) & score.COMPLETION_TAGS]
    uniq_first_user = {(bool(d.get("private")), t["user"]) for d, t in ask if t["t"] == 1}
    uniq_arm_a = {(bool(d.get("private")), t["user"]) for d, t in arm_turns}
    uniq_arm_a_new = uniq_arm_a - uniq_first_user                                       # 有 CallCache 时首轮原句已被会话首轮缓存
    uniq_gold = {(bool(d.get("private")), g) for d, t in arm_turns if (g := gold_for_turn(d, t, gold))}
    if arms:
        # 同一 run 内 attach_arms 用内存 arm_cache 按问句去重：首轮 B 与首轮 A 相同（0 新增），非首轮 B 上界为 len(non_first_arm)
        arms_rw_no_cache = len(uniq_arm_a) + len(non_first_arm) + len(uniq_gold)
        arms_rw_with_cache = len(uniq_arm_a_new) + len(non_first_arm) + len(uniq_gold)
    else:
        arms_rw_no_cache = arms_rw_with_cache = 0
    probe_rw = 2 if probe else 0
    # 默认允许 CallCache 时，会话首轮重复问句与探针公开首问可命中缓存；但会话层仍按每 ask 轮 1 次给出保守上界，arms 按缓存开关区分
    session_rw = len(ask)
    arms_rw = arms_rw_no_cache if no_cache else arms_rw_with_cache
    units: dict[str, int] = {"rewrite": session_rw + arms_rw + probe_rw}
    if phase == "full":
        units["answer"] = len(gen)
        if judge:
            units["judge"] = len(judged)
    return {
        "units": units,
        "no_cache": no_cache,
        "session_rewrite_upper": session_rw,
        "arm_turns_total": len(arm_turns),
        "arm_turns_first": len(first_arm),
        "arm_turns_context": len(ctx_arm),
        "arm_turns_other_followup": len(non_first_arm) - len(ctx_arm),
        "arms_unique_a": len(uniq_arm_a),
        "arms_unique_a_after_first_cache": len(uniq_arm_a_new),
        "arms_b_non_first_upper": len(non_first_arm) if arms else 0,
        "arms_c_gold_unique": len(uniq_gold) if arms else 0,
        "arms_rewrite_with_cache_upper": arms_rw_with_cache,
        "arms_rewrite_no_cache_upper": arms_rw_no_cache,
        "probe_rewrite_upper": probe_rw,
        "answer_turns": len(gen) if phase == "full" else 0,
        "judge_turns": len(judged) if (phase == "full" and judge) else 0,
        "notes": {
            "upper_bound": "rewrite（会话 + 对照 A/B/C + 探针）按实际执行范围的调用次数上界计算；同问句在 arm_cache 内存去重",
            "historical_mean": "预计金额基于 evals/pricing.json 的历史平均单次用量与每题调用倍率（answer≈1.42 含历史补检索/格式重试均值，judge=1.0 不含偶发截断重试）折算，仅作预估，不是严格金额上限（实际费用受提示长度、重试和时段影响）",
            "cache_note": "默认 live 允许 CallCache 复用首轮相同单轮改写（--no-cache 时按全无缓存调用次数上界计）；带历史改写不走单轮缓存",
        },
    }


def estimate_for(dialogues: list[dict], phase: str, arms: bool, judge: bool, probe: bool,
                 gold: dict[str, str] | None = None, no_cache: bool = False) -> dict:
    return estimate_breakdown(dialogues, phase, arms, judge, probe, gold=gold, no_cache=no_cache)["units"]


def estimate_costs(dialogues, phase, arms, judge, probe, gold: dict[str, str] | None = None,
                   no_cache: bool = False) -> dict:
    bd = estimate_breakdown(dialogues, phase, arms, judge, probe, gold=gold, no_cache=no_cache)
    n = bd["units"]
    n_nocache = dict(n)
    n_nocache["rewrite"] = bd["session_rewrite_upper"] + bd["arms_rewrite_no_cache_upper"] + bd["probe_rewrite_upper"]
    out: dict[str, Any] = {"calls_units": n, "calls_units_no_cache": n_nocache, "breakdown": bd}
    saved = settings.llm_preset
    try:
        for preset in sorted(PRESETS):
            settings.llm_preset = preset
            out[preset] = cost.estimate(dict(n))
            out[f"{preset}_no_cache"] = cost.estimate(dict(n_nocache))
    finally:
        settings.llm_preset = saved
    return out


# ---------- 输出 ----------

def _fmt(r: dict) -> str:
    if r["rate"] is None:
        base = f"N/A（有效样本 0）"
    else:
        base = f"{r['num']}/{r['den']} = {r['rate']:.3f}"
    extra = []
    if r["n_unevaluable"]:
        extra.append(f"不可评 {r['n_unevaluable']}，下界 {r['lower_bound']:.3f}" if r["lower_bound"] is not None
                     else f"不可评 {r['n_unevaluable']}")
    if r["n_affected"]:
        ex = "N/A" if r["rate_excl_affected"] is None else f"{r['rate_excl_affected']:.3f}"
        extra.append(f"其中受前序影响 {r['n_affected']}，去掉后 {ex}")
    return base + ("；" + "；".join(extra) if extra else "")


def format_report(s: dict) -> str:
    L = [f"== 多轮评测：{s['mode']} / {s['phase']} ==", s["banner"]] if s["banner"] else [f"== 多轮评测：{s['mode']} / {s['phase']} =="]
    d = s["dataset"]
    L.append(f"数据：{d['dialogues']} 段 {d['turns']} 轮 {d['scope']}，摘要 {d['sha256']}；索引：{s['config']['index_scope']}；"
             f"日期 {','.join(s['config']['as_of'])}")
    for scope in ("core", "boundary"):
        m = s["metrics"][scope]
        L.append(f"\n[{scope}] {m['n_turns']} 轮" + ("（单独报告，不计入 core 的追问精确率和召回率）" if scope == "boundary" else ""))
        L.append(f"  补全正确率        {_fmt(m['completion'])}")
        L.append(f"  条件召回          {_fmt(m['slots']['recall'])}")
        for k, v in m["slots"]["recall"]["by_kind"].items():
            L.append(f"    · {k:<10}    {_fmt(v)}")
        L.append(f"  条件精确          {_fmt(m['slots']['precision'])}")
        L.append(f"  追问精确率        {_fmt(m['clarify']['precision'])}")
        L.append(f"  追问召回率        {_fmt(m['clarify']['recall'])}")
        L.append(f"  追问槽位正确      {_fmt(m['clarify']['slot_correct'])}")
        L.append(f"  追问选项完整      {_fmt(m['clarify']['options_complete'])}")
        pr = m["pollution"]
        L.append(f"  跨话题污染率      {_fmt(pr)}" + ("" if pr["pollution_rate"] is None else f"；污染率 {pr['pollution_rate']:.3f}"))
        L.append(f"  追问恢复成功率    {_fmt(m['recovery'])}")
        L.append(f"  换题取消正确      {_fmt(m['cancel'])}")
        L.append(f"  逐轮 Hit@6（实际带历史会话）{_fmt(m['hit6'])}")
        arm_labels = {"A": "A 原句(单轮改写)", "B": "B 补全句(单轮改写)", "C": "C 人工标准问句"}
        for name, key in (("追问轮", "arms_context"), ("全部提问轮", "arms_all_ask")):
            a = m[key]
            bc = a.get("bc_paired") or {"n": 0}
            bc_txt = (f"；B/C 同分母配对 {bc['n']} 轮（B {bc['b_num']}/{bc['n']} vs C {bc['c_num']}/{bc['n']}）"
                      if bc.get("n") else "")
            act = a.get("actual_session") or {}
            act_txt = ("N/A" if act.get("hit@6") is None else f"{act['num']}/{act['n']}={act['hit@6']:.3f}")
            L.append(f"  检索对照·{name}：{a['n_comparable']}/{a['n_turns']} 轮可比；" + "；".join(
                f"{arm_labels[k]} " + ("N/A" if v["hit@6"] is None else f"{v['num']}/{v['n']}={v['hit@6']:.3f}")
                for k, v in a["arms"].items()) + f"；实际带历史会话 {act_txt}" + bc_txt)
            if a["missing_gold"] and key == "arms_context":
                L.append(f"    C 组缺人工标准问句标注 {len(a['missing_gold'])} 轮：{', '.join(a['missing_gold'][:6])}…")
    if s["metrics"]["out_v1_observed"]:
        L.append(f"\n[out_v1] {len(s['metrics']['out_v1_observed'])} 轮只观察、不计分")
    st = s["state"]
    c_skips = st.get("cascade_skips") or []
    c_un = st.get("cancel_unevaluable") or []
    L.append(f"\n首次/直接错误 {len(st['direct_errors'])}，前序失败跳过 {len(c_skips)}，"
             f"未追问取消不可评 {len(c_un)}，受前序影响 {len(st['affected_turns'])}，"
             f"调用约定违例 {len(st['invariant_violations'])}（实际恢复样本 {st.get('resumed_turns', 0)} 轮）")
    for e in st["direct_errors"]:
        L.append(f"  ✗ [直接错误] {e['turn']}：{e['reason']}")
    for e in c_skips:
        L.append(f"  – [前序跳过] {e['turn']}：{e['reason']}（由 {','.join(e['by'])} 引起）")
    for e in c_un:
        L.append(f"  – [取消不可评] {e['turn']}：{e['reason']}（由 {','.join(e['by'])} 引起）")
    for e in st["invariant_violations"]:
        L.append(f"  ! {e['turn']}：{'；'.join(e['violations'])}")
    q = s["answer_quality"]
    if q:
        L.append(f"\n回答质量：{q['n_items']} 个有回答的轮次；未评 {len(q.get('unscored', []))}（暂停/异常/动作无法执行）")
        for scope in ("core", "boundary"):
            if scope in q:
                x = q[scope]
                f = lambda v: "N/A" if v is None else f"{v:.3f}"
                if q["judged"]:
                    miss = x.get("point_coverage_missing") or {}
                    miss_txt = "，".join(f"{k}={v}" for k, v in miss.items() if v)
                    lb_extra = (f"（分母 {x.get('point_coverage_den', 0)}，有效 {x.get('point_coverage_scored', 0)}"
                                + (f"，缺失：{miss_txt}" if miss_txt else "") + "）")
                    L.append(f"  [{scope}] 要点覆盖 {f(x.get('point_coverage'))}（下界 {f(x.get('point_coverage_lower_bound'))}{lb_extra}）"
                             f" 引用正确 {f(x.get('citation_precision'))} 误拒率 {f(x.get('false_refusal_rate'))} "
                             f"无依据断言 {f(x.get('ungrounded_claim_rate'))} 漏拒 {f(x.get('miss_refusal_rate'))}")
                else:
                    L.append(f"  [{scope}] 误拒率 {f(x.get('false_refusal_rate'))} 证据引用 {f(x.get('evidence_cited'))}；要点覆盖等需要 --judge（N/A）")
    c = s["calls"]
    L.append(f"\n调用次数：接口报告 {c['reported']}；实际观察 {c['observed_total']}（真实 {c['observed_real']}，缓存命中 {c['observed_cached']}）")
    t = s["timing"]
    L.append(f"耗时：{t['turns']} 轮，整轮 P50 {t['wall_p50']}s P95 {t['wall_p95']}s；非模型部分 P50 {t['non_model_p50']}s")
    tot = s["cost"]["total"]
    L.append(f"费用{'（模拟，非真实）' if s['cost']['simulated'] else ''}：合计 {tot['total']['cost']:.4f} 元；本地缓存省下 {tot['total']['saved']:.4f} 元")
    if s["replay"]:
        L.append(f"回放：缓存缺失的请求 {s['replay']['blocked'] or '无'}（已拦下，未发出）")
    for p in s["probes"]:
        L.append(f"探针 {p['name']}：{p['status']}" + (f"（{p['reason']}）" if p.get("reason") else ""))
    hdr = "通过条件" if s.get("quality_conclusion_allowed") else f"通过条件（质量结论不可用，不判定：{s.get('quality_conclusion_reason', '')}）"
    def _acc_mark(a: dict) -> str:
        if a["value"] is None:
            return "N/A"
        v = str(round(a["value"], 3))
        if a["pass"] is None:
            return f"{v}（不判定）"
        return f"{v}{'✓' if a['pass'] else '✗'}"
    L.append(hdr + "：" + "；".join(f"{a['name']}={_acc_mark(a)}" for a in s["acceptance"]))
    return "\n".join(L)


def result_path(args) -> Path:
    cfg = ""
    if args.mode != "sim" and runopts.custom_config():
        raw = json.dumps(llm_summary(), sort_keys=True).encode("utf-8")
        cfg = "-cfg" + hashlib.sha256(raw).hexdigest()[:6]
    dataset_suffix = {"revised": "-revised", "safety": "-safety"}.get(getattr(args, "dataset", "original"), "")
    name = f"multiturn-{args.mode}-{args.phase}" + ("" if args.mode == "sim" else f"-{settings.llm_preset}") + cfg \
           + dataset_suffix + (f"-{args.tag}" if args.tag else "")
    return results_dir(args.private) / f"{name}.json"


def select_dialogues(private: bool, only: list[str] | None, dataset: str = "original") -> list[dict]:
    dialogues = load_dialogues(private, dataset)
    errors = check_structure(dialogues)
    if errors:
        raise SystemExit("数据集结构校验没通过，先运行 python -m evals.check_multiturn：\n" + "\n".join(errors[:10]))
    if only:
        missing = set(only) - {d["id"] for d in dialogues}
        if missing:
            raise SystemExit(f"没有这些对话：{sorted(missing)}")
        dialogues = [d for d in dialogues if d["id"] in only]
    return dialogues


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="多轮对话评测（默认只读回放，不产生费用）")
    ap.add_argument("--mode", choices=MODES, default="replay", help="replay 只读回放缓存；sim 确定性模拟；live 真实调用（付费）")
    ap.add_argument("--phase", choices=PHASES, default="rewrite", help="rewrite 付费改写评测；full 完整回答评测")
    ap.add_argument("--private", action="store_true", help="全量索引 + 非公开对话；结果写到 evals/private/results/")
    ap.add_argument("--dataset", choices=DATASETS, default="original", help="original 旧版基线；revised 原表复核修订版；safety 安全海报复核版")
    ap.add_argument("--llm", choices=sorted(PRESETS), help="dev：千问；formal：DeepSeek。默认读 LLM_PRESET")
    ap.add_argument("--dialogue", action="append", help="只跑指定的对话编号，可重复")
    ap.add_argument("--judge", action="store_true", help="full 阶段加大模型评判（再多一笔评判费用）")
    ap.add_argument("--no-arms", action="store_true", help="不做 A/B/C 检索对照（省改写调用）")
    ap.add_argument("--no-probe", action="store_true", help="不跑守卫探针")
    ap.add_argument("--no-cache", action="store_true", help="live 时不复用也不写调用缓存")
    ap.add_argument("--tag", default="", help="结果文件加标记；不覆盖已有结果")
    ap.add_argument("--estimate", action="store_true", help="只估算费用，不连库、不调模型")
    ap.add_argument("--budget", type=float, help="live：预计费用超过这个数（元）时先确认")
    ap.add_argument("--yes", action="store_true", help="live：超过预算也不问")
    return ap.parse_args(argv)


def _display_path(p: Path) -> str:
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def _format_cost_estimate(est: dict) -> str:
    """区分调用次数上界与按历史平均用量折算的预估金额（避免把历史均值预估表述为严格金额上限）。"""
    parts = [f"{cost.ROLE_NAMES[r]} {v['provider']} 约 {v['calls']:g} 次 ≈ {v['cost']:.3f} 元"
             + ("（DeepSeek 高峰时段，价格翻倍）" if v["peak"] else "")
             for r, v in est.items() if r != "total"]
    return "按历史平均用量预估费用（非金额上限）：" + "；".join(parts) + f"。合计 ≈ {est['total']:.3f} 元"


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.llm:
        settings.llm_preset = args.llm
    dialogues = select_dialogues(args.private, args.dialogue, args.dataset)
    gold = load_gold(args.private)
    est = estimate_costs(dialogues, args.phase, not args.no_arms, args.judge and args.phase == "full",
                         not args.no_probe, gold=gold, no_cache=args.no_cache)
    if args.estimate:
        bd = est["breakdown"]
        print(f"{dataset_digest(dialogues, gold)}  阶段 {args.phase}")
        print(f"对照范围：arm_turns={bd['arm_turns_total']}（首轮 {bd['arm_turns_first']}、补全 {bd['arm_turns_context']}、"
              f"其他非首轮 {bd['arm_turns_other_followup']}；C 组人工标准问句 {bd['arms_c_gold_unique']}）")
        for preset in sorted(PRESETS):
            print(f"[{preset}｜默认允许首轮缓存] " + _format_cost_estimate(est[preset]))
            print(f"[{preset}｜--no-cache 调用上界] " + _format_cost_estimate(est[f"{preset}_no_cache"]))
        print(f"调用次数上界（默认缓存）：{est['calls_units']}；无缓存调用次数上界：{est['calls_units_no_cache']}")
        print("口径说明：rewrite 为调用次数上界；预计金额按 evals/pricing.json 历史平均用量与历史重试倍率预估，不构成严格金额上限")
        return 0
    out = result_path(args)
    if out.exists():
        raise SystemExit(f"结果文件已存在：{_display_path(out)}。换一个 --tag，不覆盖已有结果")
    if args.mode == "live":
        print(f"live 模式：真实调用，模型 " + "；".join(f"{cost.ROLE_NAMES[r]} {v.get('provider')}/{v.get('model')}"
                                                      for r, v in llm_summary().items()))
        print(_format_cost_estimate(est[settings.llm_preset]))
        runopts.confirm_budget(est[settings.llm_preset]["total"], args)

    from app.db import connect
    from app.retrieval.bm25 import build_index
    from app.retrieval.embed import get_embedder
    judge = args.judge and args.phase == "full"
    cache_roles = set() if args.no_cache else {"rewrite", "answer", "judge"}
    ctx = (offline.offline(args.mode, runopts.LLM_CACHE_DIR, cache_roles, offline.simulated_model)
           if args.mode != "live" else _live_cache(cache_roles))
    with ctx as (guard, _cc), connect() as conn:
        idx = build_index(conn, args.private)
        emb = lambda: get_embedder(settings.embedding_model)
        emb().encode(["warmup"])
        has_vec = conn.execute("SELECT EXISTS (SELECT 1 FROM embedding WHERE model = %s)", (settings.embedding_model,)).fetchone()[0]
        env = RunEnv(conn, idx, emb, settings.embedding_model, args.private, has_vec)
        run = execute(env, dialogues, gold, phase=args.phase, arms=not args.no_arms, probe=not args.no_probe)
        summary, _ = build_summary(run, {"tag": args.tag, "dataset": args.dataset, "cli": sys.argv[1:] if argv is None else list(argv)},
                                   mode=args.mode, phase=args.phase, dialogues=dialogues, gold=gold, env=env,
                                   guard=guard, judge=judge, partial_run=bool(args.dialogue))
    summary["estimate"] = est
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": finalize_rows(run["rows"])}, ensure_ascii=False, indent=1),
                   encoding="utf-8")                      # 先落盘再打印
    print(format_report(summary))
    print(f"\n结果已写入 {_display_path(out)}")
    return 0


@contextmanager
def _live_cache(roles: set[str]):
    with use_cache(runopts.LLM_CACHE_DIR, roles) as cc:
        yield None, cc


if __name__ == "__main__":
    sys.exit(main())
