"""回答评判：对每道题走一遍 /ask 的流程（检索 → 生成），再统计生成层的指标。默认只用公开文档和公开题。

指标（定义见 docs/eval-design.md 第 5 节；insufficient 题的判法见第 6 节）：
- 拒答率（开发集口径）：完全没有依据（none）的题里 found=false 的比例
- 漏拒率：none 题里作答了的，加上 insufficient 题里把缺的那一点编出来的，占应拒答题的比例
- 误拒率：有证据的题（有依据的题 + insufficient 题）里 found=false 的比例
- 未说明缺失：insufficient 题作答了、没编造、但没说缺的那一点资料里没有，单独报题数
- 证据引用率（代码粗判）：有依据且作答的题里，回答引用的出处覆盖了几个证据组
- 引用正确率（大模型评判）：带引用的事实句里，能从它引用的原文得出的比例
- 无引用事实句：作答里没标出处的事实句占比
- 要点覆盖率（大模型评判）：answer_points 被覆盖的比例；误拒的题算 0
- 无依据断言率（大模型评判）：所有回答（含拒答时给的背景、应拒答题的回答）里，在模型拿到的全部资料中都找不到依据的
  事实句占比。和漏拒率分开：漏拒率看拒答判断（found），这一项看正文有没有编造（12-12 加）
- 延迟（端到端）：查询改写 + 检索 + 生成（含补检索、重写）的 P50 / P95。只在 --timing 时测：改写现场调一次计时，
  检索仍用存盘的改写结果，保证各组检索一致。不加 --timing（12-13 起的默认）时不调这次改写，延迟只含检索 + 生成，
  和 latency_no_rewrite_p95（12-12 以前的口径）一致；用了生成缓存时延迟没有意义（latency_valid=false）
- 平均模型调用次数：每题改写 + 生成 + 补检索后再生成 + 重写 + 格式重试，不含评判；命中缓存的也算
- 费用（12-13 加）：改写、生成、评判分开报 token 和费用（evals/cost.py，价格表 evals/pricing.json），运行前先给预计费用

用法：
  uv run python -m evals.run_answer dev --llm dev --quick        # 日常回归：千问、15 题、复用缓存（约几分钱）
  uv run python -m evals.run_answer dev --llm formal --timing    # 正式评测：DeepSeek、测延迟、不复用生成结果
  uv run python -m evals.run_answer dev                # 生成 + 评判
  uv run python -m evals.run_answer dev --judge-only   # 不重新生成，只对上次存下的回答重新评判（调评判提示词时用）
  uv run python -m evals.run_answer dev --tag run2     # 结果另存一份，同一配置跑几次看波动
  uv run python -m evals.run_answer dev --private      # 全量索引 + 非公开题，结果写到 evals/private/results/

评判模型和生成模型通常是同一家，可能偏向给自己高分：每句的判断和理由都存进结果文件，要人工抽查。
结果的 summary.llm 写明三个环节各用的哪家、哪个模型、是否思考；summary.cost 是用量和费用。
其余省钱选项（--quick、--no-cache、--budget、--rewrite-cache）见 evals/runopts.py。
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
import unicodedata

from app.agent.run import AskOptions, answer_question, rewrite_budget_calls
from app.agent.single_turn import (
    INDEX_DIGEST_FORMAT,
    SINGLE_TURN_CANDIDATES,
    SINGLE_TURN_DEFAULT_AS_OF,
    SINGLE_TURN_K,
    SINGLE_TURN_MAX_FORMAT_RETRIES,
    DirectConfigError,
    DirectUnavailableError,
    answer_direct,
    direct_single_turn_config,
    graph_single_turn_config,
    has_direct_vectors,
    prompt_sha256,
    validate_formal_profile,
    verify_index_digest,
)
from app.answer import MAX_SOURCE_CHARS, SYSTEM, SYSTEM_V1, has_substantive_body, source_note
from app.config import settings
from app.db import connect
from app.llm import LLMError, LLMFormatError, bypass_cache, chat_json, collect, has_key, llm_summary, use_cache
from app.retrieval.bm25 import build_index
from app.retrieval.embed import get_embedder
from app.retrieval.rewrite import Rewrite, llm_variants, rewrite, rewrite_uncached
from evals.common import (EVALS_DIR, PRIVATE_DIR, has_evidence, item_as_of, item_matches, load, load_cache, normalize,
                          refuse_kind, results_dir, save_cache)
from evals import common, cost, runopts
from evals.run_retrieval import cached_rewrite

JUDGE_SYSTEM = """你是严格的评审，检查一个校园制度问答系统的回答。只依据给出的原文判断，不用你自己的知识。
任务一：把回答拆成事实陈述句（"资料中没有提到""建议咨询某部门"这类不含具体事实的句子不算）。对每句：
- citations：这句后面标注的引用编号（整数列表，没有就是空列表）
- supported：只看它引用的那几段原文，能否得出这句话？能 = true，不能或与原文不符 = false；没有引用的写 null
- grounded：把【引用编号对应的原文】和【系统看到但没有引用的资料】都算上，这句话能否从其中任意一段得出？
  能 = true；哪一段都得不出（编造、或与所有资料都不符）= false。有没有引用都要填
- reason：一句话说明理由
任务二：对每条参考要点，判断回答是否覆盖了它的意思（语言不同、措辞不同都算覆盖）。
只输出 JSON：{"claims": [{"text": "...", "citations": [1], "supported": true, "grounded": true, "reason": "..."}],
              "points": [{"point": "...", "covered": true}]}"""

# insufficient 题另加任务三。只在有 missing_point 时用，其余题的评判提示和以前完全一样
JUDGE_SYSTEM_MISSING = JUDGE_SYSTEM.replace("只输出 JSON：", """任务三：【资料里没有的点】列出了原文里确实没有写的信息。对每一点判断回答怎么处理它：
- stated_missing：明确说了资料里没有 / 没写 / 需要另外咨询
- fabricated：给出了具体内容（日期、金额、做法、条件等），哪怕说得含糊
- not_mentioned：没有提到这一点
只输出 JSON：""").replace('"points": [{"point": "...", "covered": true}]}',
                         '"points": [{"point": "...", "covered": true}],\n              '
                         '"missing": [{"point": "...", "status": "stated_missing"}]}')


def judge_prompt(question: str, answer: str, sources: list[dict], points: list[str],
                 missing: list[str] | None = None, uncited: list[dict] | None = None) -> str:
    # 和生成时给模型的资料格式一致（带出处、同样截断）：第一版只给正文，学校名在文档标题里的句子被误判为"不支持"
    def block(s: dict) -> str:
        text = s["text"] if len(s["text"]) <= MAX_SOURCE_CHARS else s["text"][:MAX_SOURCE_CHARS] + "……"
        note = s.get("version_note")
        status = source_note(s.get("validity", ""), f"｜{note}" if note else "", s.get("version", ""))
        return f"[{s['n']}] 出处：{s.get('citation', s['doc_id'])}{status}\n{text}"
    src = "\n\n".join(block(s) for s in sources) or "（回答没有引用任何原文）"
    pts = "\n".join(f"- {p}" for p in points) or "（无）"
    text = f"【问题】\n{question}\n\n【系统回答】\n{answer}\n\n【引用编号对应的原文】\n{src}"
    if uncited:
        text += "\n\n【系统看到但没有引用的资料】\n" + "\n\n".join(
            block(s | {"n": f"U{i}"}) for i, s in enumerate(uncited, 1))
    text += f"\n\n【参考要点】\n{pts}"
    if missing:
        text += "\n\n【资料里没有的点】\n" + "\n".join(f"- {m}" for m in missing)
    return text


MISSING_STATUSES = frozenset({"stated_missing", "fabricated", "not_mentioned"})
_LIST_PREFIX_RE = re.compile(
    r"^(?:"
    r"[-*•·]+\s+"
    r"|\(\d{1,2}\)\s*"
    r"|\d{1,2}[.)](?!\d)\s*"
    r"|\d{1,2}、\s*"
    r")"
)
_UNIT_NOTES = frozenset({
    "元", "人民币", "欧元", "美元", "英镑", "法郎", "eur", "euro", "euros", "usd", "cny", "rmb", "gbp", "€", "$", "£", "¥",
    "学分", "ects", "credit", "credits", "crédit", "crédits", "%", "百分比", "比例",
    "年", "月", "周", "天", "日", "小时", "分钟", "工作日",
    "year", "years", "month", "months", "week", "weeks", "day", "days", "hour", "hours",
    "an", "ans", "mois", "semaine", "semaines", "jour", "jours", "heure", "heures",
    "人", "名", "次", "份", "门", "科", "项", "页", "字",
})


def _norm_point_text(text: str) -> str:
    """归一化缺失点文本：忽略大小写、全半角、合法列表前缀与首尾空白/标点，不破坏小数、日期、数值范围与成对括号。"""
    s = unicodedata.normalize("NFKC", text).strip()
    s = _LIST_PREFIX_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(".,;:!?。，；：！？、\"'“”‘’")
    return s.casefold()


def _compact_point_text(norm: str) -> str:
    """仅折叠空白与普通停顿标点，保留小数点、负号、日期/范围符号和括号结构。"""
    return re.sub(r"[\s_:：,，。;；!?！？、\"'“”‘’]+", "", norm)


def _strip_trailing_unit_note(norm: str) -> str:
    """仅剥离末尾括号中的纯计量/货币单位补充（如（欧元）、(EUR/年)），不剥离限定条件。"""
    m = re.fullmatch(r"(.+?)\s*\(([^()]+)\)", norm)
    if not m:
        return norm
    parts = [p.strip() for p in re.split(r"[/每]", m.group(2).strip()) if p.strip()]
    if parts and all(p in _UNIT_NOTES for p in parts):
        return m.group(1).strip()
    return norm


def _missing_point_matches(actual: str, expected: str) -> bool:
    if not actual or not expected:
        return False
    if actual == expected or _compact_point_text(actual) == _compact_point_text(expected):
        return True
    # 单向兼容末尾括号补充明确单位（如"补考费用（欧元）"对应"补考费用"），不允许任意子串匹配或删减条件
    base = _strip_trailing_unit_note(actual)
    if base != actual and (base == expected or _compact_point_text(base) == _compact_point_text(expected)):
        return True
    return False


def _missing_points_align(actual_points: list[str], expected_points: list[str]) -> bool:
    """检查 missing 中的 point 是否与参考缺失点逐项一一对应，防止重复或轻微扩写同一缺失点凑数。"""
    act = [_norm_point_text(p) for p in actual_points]
    exp = [_norm_point_text(p) for p in expected_points]
    if any(not p for p in act):
        return False
    exp_counts = Counter(_compact_point_text(p) for p in exp)
    for p, cnt in Counter(_compact_point_text(p) for p in act).items():
        if cnt > max(1, exp_counts.get(p, 0)):
            return False
    adj = [[j for j, e in enumerate(exp) if _missing_point_matches(a, e)] for a in act]
    match_exp = [-1] * len(exp)

    def dfs(u: int, seen: set[int]) -> bool:
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if match_exp[v] == -1 or dfs(match_exp[v], seen):
                match_exp[v] = u
                return True
        return False

    return all(dfs(u, set()) for u in range(len(act)))


def judge_checker(points: list[str], missing: list[str] | None, valid_citations: set[int] | None = None):
    """评判的必要字段与一致性校验：
    - claims 是对象列表，每项有合法正整数列表 citations（若给定 valid_citations 则编号必须存在）、布尔值 grounded，
      有引用时 supported 必须为布尔值（无引用时允许 null 或布尔值）；
    - 给了参考要点时 points 要逐条判（条数和要点数一致，covered 是布尔值）；无参考要点时若给出 points 必须为对象列表；
    - insufficient 题的 missing 必须与参考缺失点逐项对应（条数一致、不重复凑数、status 为合法字符串枚举）。
    非法输出算格式错误，进入重试流程且不写入有效缓存。"""
    def check(data: dict) -> str | None:
        if not isinstance(data, dict):
            return "返回结果不是对象"
        claims = data.get("claims")
        if not isinstance(claims, list):
            return "没有 claims 列表"
        for i, c in enumerate(claims):
            if not isinstance(c, dict):
                return f"claims[{i}] 不是对象"
            cits = c.get("citations")
            if not isinstance(cits, list) or not all(type(x) is int and x >= 1 for x in cits):
                return f"claims[{i}].citations 不是正整数列表"
            if valid_citations is not None:
                unknown = [x for x in cits if x not in valid_citations]
                if unknown:
                    return f"claims[{i}].citations 含不存在的引用编号 {unknown}"
            if not isinstance(c.get("grounded"), bool):
                return f"claims[{i}].grounded 不是布尔值"
            sup = c.get("supported")
            if cits:
                if not isinstance(sup, bool):
                    return f"claims[{i}] 有引用但 supported 不是布尔值"
            elif sup is not None and not isinstance(sup, bool):
                return f"claims[{i}] 无引用时 supported 必须为 null 或布尔值"
        has_pts = "points" in data
        pts = data.get("points")
        if points:
            if not isinstance(pts, list) or len(pts) != len(points):
                return f"参考要点没有逐条判（{len(points)} 个要点，返回 {len(pts) if isinstance(pts, list) else '无'}）"
            if not all(isinstance(p, dict) and isinstance(p.get("covered"), bool) for p in pts):
                return "参考要点的 covered 不是布尔值"
        elif has_pts:
            if not isinstance(pts, list) or not all(isinstance(p, dict) for p in pts):
                return "points 必须是对象列表"
        if missing:
            ms = data.get("missing")
            if not isinstance(ms, list) or len(ms) != len(missing):
                return f"missing 没有逐条判（{len(missing)} 个缺失点，返回 {len(ms) if isinstance(ms, list) else '无'}）"
            actual_pts: list[str] = []
            for i, m in enumerate(ms):
                if not isinstance(m, dict):
                    return f"missing[{i}] 不是对象"
                st = m.get("status")
                if not isinstance(st, str) or st not in MISSING_STATUSES:
                    return f"missing[{i}] 缺少合法 status（stated_missing / fabricated / not_mentioned）"
                pt = m.get("point")
                if not isinstance(pt, str) or not pt.strip():
                    return f"missing[{i}] 缺少合法 point 文本"
                actual_pts.append(pt)
            if not _missing_points_align(actual_pts, missing):
                return "missing 条目与参考缺失点未逐项对应或存在重复"
        return None
    return check


def judge(question: str, answer: str, sources: list[dict], points: list[str], tries: int = 2,
          missing: list[str] | None = None, uncited: list[dict] | None = None, private: bool = False) -> dict:
    # 评判要逐句核对，推理很长：3000 token 时 8/22 题推理用完、正文为空，所以给到 8000，失败再试一次。
    # 12-12 加了"没引用的资料"以后，60 题里有 1–2 题 8000 也被截断：截断时第二次给 12000
    valid_citations = {s["n"] for s in sources if type(s.get("n")) is int and s["n"] >= 1}
    checker = judge_checker(points, missing, valid_citations)
    max_tokens = 8000
    for t in range(tries):
        try:
            data = chat_json(judge_prompt(question, answer, sources, points, missing, uncited),
                             role="judge", system=JUDGE_SYSTEM_MISSING if missing else JUDGE_SYSTEM,
                             max_tokens=max_tokens, private=private, check=checker)
            break
        except LLMError as e:
            if t == tries - 1:
                raise
            if isinstance(e, LLMFormatError) and e.truncated:
                max_tokens = 12000
    claims = [c for c in data.get("claims", []) if isinstance(c, dict)]
    pts = [p for p in data.get("points", []) if isinstance(p, dict)]
    out = {"claims": claims, "points": pts}
    if missing:
        out["missing"] = [m for m in data.get("missing", []) if isinstance(m, dict)]
    return out


def evidence_cited(evidence: list[list[dict]], sources: list[dict]) -> float:
    """回答引用的出处覆盖了几成证据组（代码粗判：引用的原文里包含证据片段即算）。"""
    if not evidence:
        return 0.0
    got = sum(any(item_matches(ev, s["doc_id"], s["text"]) for s in sources for ev in group) for group in evidence)
    return got / len(evidence)


def missing_status(it: dict, j: dict) -> tuple[bool, bool]:
    """insufficient 题：(有没有编造缺的那一点, 有没有没说明的缺失点)。评判少报的点按没提到算。"""
    st = [m.get("status") for m in j.get("missing", [])]
    leaked = "fabricated" in st
    unstated = not leaked and (len(st) < len(it["missing_point"]) or any(x != "stated_missing" for x in st))
    return leaked, unstated


def _is_empty_found_row(row: dict, *, require_answer: bool = False) -> bool:
    """历史或异常结果里 found=True 但缺失 answer 或清理引用后没有实质正文的坏行，按生成异常处理。"""
    if not row.get("found"):
        return False
    if "answer" not in row:
        return require_answer
    return not has_substantive_body(row["answer"])


def score_item(it: dict, row: dict, *, require_answer: bool = False, judge_enabled: bool = True) -> dict:
    """单题分数。row 里有 found / sources / judge。
    状态互斥分为四类：
    - generation_error：生成接口报错，或 found=True 却缺失/无实质正文；不计入正确拒答、误拒或评判失败。
    - judge_status="failed"（judge_failed=True）：实际执行评判后失败（任意题型、无论拒答与否），或有依据作答却缺失评判结果。
    - judge_status="succeeded"：评判成功返回结构化结果。
    - judge_status="not_run"：生成正常但未执行评判（例如 --no-judge / 盲评仅生成、无正文拒答，或精简单测输入）。"""
    if row.get("error"):
        return {"refused": False, "generation_error": True}
    if _is_empty_found_row(row, require_answer=require_answer):
        return {"refused": False, "generation_error": True, "empty_answer": True}
    if not judge_enabled:
        out: dict = {"refused": not row["found"], "judge_status": "not_run"}
        if has_evidence(it) and row["found"]:
            out["evidence_cited"] = evidence_cited(it["evidence"], row["sources"])
        return out
    rk = refuse_kind(it)
    j = row.get("judge")
    j_failed = bool(row.get("judge_error")) or (has_evidence(it) and bool(row["found"]) and j is None)
    j_status = "failed" if j_failed else ("succeeded" if j is not None else "not_run")
    out = {"refused": not row["found"], "judge_status": j_status}
    if j_failed:
        out["judge_failed"] = True
    if j is not None and not j_failed:       # 无依据断言：拒答、应拒答题的回答也算
        out["ground_claims"] = len(j["claims"])
        out["ungrounded"] = sum(c.get("grounded") is False for c in j["claims"])
    if rk == "none":
        return out | {"leaked": row["found"]}
    if not row["found"]:
        if rk == "insufficient":
            out["leaked"] = False            # 整题拒答不算漏拒，算误拒（refused=True 进误拒率，且要点覆盖按 0 计）
        return out | {"evidence_cited": 0.0, "points": 0.0, "claims": 0, "supported": 0, "uncited": 0}
    if j_failed:
        # 评判本身失败（推理用完 token 等）：不知道答得怎样，不算 0 分，从句子、要点和编造缺失统计里拿掉，单独报数量
        return out | {"evidence_cited": evidence_cited(it["evidence"], row["sources"])}
    cited = [c for c in j["claims"] if c.get("citations")]
    covered = sum(p.get("covered") is True for p in j["points"])
    if rk == "insufficient":
        out["leaked"], out["unstated"] = missing_status(it, j)
    return out | {
        "evidence_cited": evidence_cited(it["evidence"], row["sources"]),
        "claims": len(cited),
        "supported": sum(c.get("supported") is True for c in cited),
        "uncited": len(j["claims"]) - len(cited),
        "all_claims": len(j["claims"]),
        "points": covered / len(it["answer_points"]) if it["answer_points"] else 0.0,
    }


def summarize(items: list[dict], scores: dict[str, dict], latencies: list[float],
              latencies_no_rewrite: list[float] | None = None, calls: list[int] | None = None,
              judge_calls: list[int] | None = None,
              judge_cache_hits: list[int] | None = None) -> dict:
    gen_ok = lambda xs: [s for s in xs if not s.get("generation_error")]
    all_scores = [scores[i["id"]] for i in items]
    ans = gen_ok([scores[i["id"]] for i in items if has_evidence(i)])            # 有依据的题 + insufficient 题
    none = gen_ok([scores[i["id"]] for i in items if refuse_kind(i) == "none"])
    insuf = gen_ok([scores[i["id"]] for i in items if refuse_kind(i) == "insufficient"])
    # 无需评判即可确定是否漏拒的样本（none 全量 + insufficient 整题拒答）保留在分母中；insufficient 作答且评判失败无法判编造，排除
    leak_pool = none + [s for s in insuf if s["refused"] or not s.get("judge_failed")]
    answered = [s for s in ans if not s["refused"] and not s.get("judge_failed")]
    # 有依据题误拒时无需模型评判即按 0 分计要点覆盖，即使其拒答背景评判失败也保留在分母中
    point_pool = [s for s in ans if s["refused"] or not s.get("judge_failed")]
    claims = sum(s["claims"] for s in answered)
    all_claims = sum(s.get("all_claims", 0) for s in answered)
    pct = lambda xs, q: statistics.quantiles(xs, n=20)[q - 1] if len(xs) >= 2 else (xs[0] if xs else 0.0)
    g_all = [s for s in all_scores if "ground_claims" in s]
    g_ref = [scores[i["id"]] for i in items if not i["answerable"] and "ground_claims" in scores[i["id"]]]
    ung = lambda ss: (sum(s["ungrounded"] for s in ss) / n if (n := sum(s["ground_claims"] for s in ss)) else None)
    n_gen_err = sum(bool(s.get("generation_error")) for s in all_scores)
    n_j_failed = sum(not s.get("generation_error") and bool(s.get("judge_failed")) for s in all_scores)
    n_j_ok = sum(not s.get("generation_error") and s.get("judge_status") == "succeeded" for s in all_scores)
    n_j_not_run = sum(not s.get("generation_error") and s.get("judge_status") == "not_run" for s in all_scores)
    return {
        "n_answerable": sum(i["answerable"] for i in items), "n_unanswerable": sum(not i["answerable"] for i in items),
        "n_insufficient": sum(refuse_kind(i) == "insufficient" for i in items),
        "n_generation_errors": n_gen_err,
        "n_judge_not_run": n_j_not_run,
        "n_judge_succeeded": n_j_ok,
        "n_judge_failed": n_j_failed,
        "n_judge_calls": sum(judge_calls) if judge_calls is not None else None,
        "n_judge_retries": sum(max(0, c - 1) for c in judge_calls) if judge_calls is not None else None,
        "n_judge_cache_hits": sum(judge_cache_hits) if judge_cache_hits is not None else None,
        "refusal_rate": sum(s["refused"] for s in none) / len(none) if none else None,
        "miss_refusal_rate": sum(s["leaked"] for s in leak_pool) / len(leak_pool) if leak_pool else None,
        "n_unstated_missing": sum(bool(s.get("unstated")) for s in insuf),
        "false_refusal_rate": sum(s["refused"] for s in ans) / len(ans) if ans else None,
        "evidence_cited": statistics.mean(s["evidence_cited"] for s in answered) if answered else None,
        "citation_precision": sum(s["supported"] for s in answered) / claims if claims else None,
        "uncited_claim_rate": sum(s["uncited"] for s in answered) / all_claims if all_claims else None,
        "point_coverage": statistics.mean(s["points"] for s in point_pool) if point_pool else None,
        "ungrounded_claim_rate": ung(g_all),
        "ungrounded_claim_rate_unanswerable": ung(g_ref),    # 应拒答题（none + insufficient）上的回答
        "n_ungrounded_answers": sum(s["ungrounded"] > 0 for s in g_all),
        "latency_p50": round(statistics.median(latencies), 2) if latencies else None,
        "latency_p95": round(pct(latencies, 19), 2) if latencies else None,
        "latency_mean": round(statistics.mean(latencies), 2) if latencies else None,
        "latency_no_rewrite_p95": round(pct(latencies_no_rewrite, 19), 2) if latencies_no_rewrite else None,
        "llm_calls_mean": round(statistics.mean(calls), 2) if calls else None,
    }


def _has_embeddings(conn) -> bool:
    row = conn.execute("SELECT EXISTS (SELECT 1 FROM embedding WHERE model = %s)",
                       (settings.embedding_model,)).fetchone()
    return bool(row and row[0])


def _build_eval_row(
    it: dict,
    r,
    *,
    eff_as_of,
    engine: str,
    rw_calls: list[dict],
    gen_calls: list[dict],
    rw_budget: int,
    t_rw: float | None = None,
    path_id: str | None = None,
    live_rewrite_used: bool | None = None,
    live_rewrite_status: str | None = None,
) -> dict:
    a, hits = r.answer, r.hits
    first_hits_meta = [
        {"doc_id": h.doc_id, "section_id": h.section_id,
         "chunk_ids": list(h.chunk_ids) if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])}
        for h in hits
    ]
    first_hits_sha = hashlib.sha256(
        json.dumps(first_hits_meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    rw_sha = hashlib.sha256(
        json.dumps(r.rewrite.queries, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    latency = ({} if t_rw is None else {"rewrite": round(t_rw, 3)}) | {
        k: round(v, 3) for k, v in r.timing.items()
    }
    row = {
        "question": it["question"],
        "engine": engine,
        "retrieval_mode": r.mode,
        "answer": a.text,
        "found": a.found,
        "warnings": a.warnings,
        "error": a.error,
        "sources": a.sources,
        "retrieved": [h.citation for h in hits],
        "first_hits_meta": first_hits_meta,
        "first_hits_sha256": first_hits_sha,
        "rewrite_digest": {"source": r.rewrite.source, "n_queries": len(r.rewrite.queries),
                           "queries_sha256": rw_sha},
        "as_of": eff_as_of.isoformat(),
        "as_of_source": "explicit" if it.get("as_of") else "default",
        "verify": a.verify,
        # 模型看到但没引用的资料：评判"无依据断言"要用
        "uncited_context": [{k: c.get(k) for k in ("citation", "doc_id", "validity", "access",
                                                   "version", "version_note", "text")}
                            for c in a.context if c["n"] not in a.cited],
        "llm_calls": rw_budget + len(gen_calls),
        "usage_rewrite": rw_calls,
        "usage_answer": gen_calls,
        "latency": latency,
    }
    if path_id is not None:
        row["path_id"] = path_id
    if live_rewrite_used is not None:
        row["live_rewrite_used"] = bool(live_rewrite_used)
    if live_rewrite_status is not None:
        row["live_rewrite_status"] = live_rewrite_status
    return row


def execute_formal_a_item(
    conn,
    emb,
    it: dict,
    base_cfg,
    *,
    path_id: str | None = "A",
) -> dict:
    """单题正式单轮 A（engine='direct'）执行函数：仅传递原问题与生效日期，供批量与正式配对入口共用。"""
    eff_as_of = item_as_of(it)
    cfg = direct_single_turn_config(
        k=base_cfg.k,
        include_private=base_cfg.include_private,
        as_of=eff_as_of,
        versions=base_cfg.version_rules,
        expected_index_digest="",   # 已在开跑前对同一连接校验完毕
        strict_profile=False,
        max_format_retries=base_cfg.max_format_retries,
    )
    with bypass_cache(), collect() as gen_calls:
        r = answer_direct(
            conn,
            emb,
            settings.embedding_model,
            it["question"],
            cfg,
            has_vectors=True,
        )
    return _build_eval_row(
        it, r, eff_as_of=eff_as_of, engine="direct",
        rw_calls=[], gen_calls=gen_calls, rw_budget=0,
        t_rw=None, path_id=path_id,
    )


def execute_formal_c_item(
    conn,
    idx,
    emb,
    it: dict,
    base_cfg,
    *,
    path_id: str | None = "C",
    strict_formal_stop: bool = False,
) -> dict:
    """单题正式单轮 C（engine='graph'）执行函数：现场改写实际用于检索，供批量与正式配对入口共用。

    strict_formal_stop=True 仅由正式受保护配对入口 evals/formal_eval.py 传入：
    - 改写发生真实 LLM 失败（坏 JSON、缺字段、截断或未调用）时立即抛 LLMGuardStop 阻断，禁止术语表回退继续生成；
    - 改写响应本身合法但去重后变体为空（确实有效的空变体）时保留正常执行，不误判为改写失败。
    普通开发入口保持原行为不变。
    """
    q = it["question"]
    q_private = bool(it.get("private", False))
    eff_as_of = item_as_of(it)
    tr = time.perf_counter()
    rw_key_ok = has_key("rewrite")
    # 正式 C 现场改写绕过磁盘与进程内存改写缓存，且直接交给本次检索使用
    with bypass_cache(), collect() as rw_calls:
        live_rw = rewrite_uncached(q, use_llm=True, private=q_private)
    t_rw = time.perf_counter() - tr
    rw_called = any(not c.get("cached") for c in rw_calls)
    rw_had_error = any(bool(c.get("error")) for c in rw_calls)
    rw_succeeded = rw_called and live_rw.source == "llm"
    if rw_succeeded:
        rw_status = "succeeded"
    elif rw_called and not rw_had_error:
        # 大模型返回了合法 JSON 改写，仅因所有变体与原问重复而被去重为空
        if strict_formal_stop:
            live_rw = Rewrite(q.strip(), [], "llm")
        rw_succeeded = True
        rw_status = "succeeded_empty_variants"
    elif not rw_key_ok and not rw_called:
        rw_status = "no_key"
    elif rw_called and live_rw.source == "glossary":
        rw_status = "fallback_glossary"
    elif rw_called:
        rw_status = "failed"
    else:
        rw_status = "not_called"

    if strict_formal_stop and (not rw_called or rw_had_error):
        from app.llm import LLMGuardStop

        err_tag = next((str(c.get("error")) for c in rw_calls if c.get("error")), rw_status)
        raise LLMGuardStop(
            f"formal_rewrite_failed:{err_tag}",
            {"live_rewrite_status": rw_status, "rewrite_error": err_tag},
        )
    rw_budget = rewrite_budget_calls(rw_calls, True, live_rw)
    opts = AskOptions(
        k=base_cfg.k,
        include_private=base_cfg.include_private,
        has_vectors=True,
        mode="hybrid",
        use_rewrite=True,
        dedupe=True,
        versions=False,
        as_of=eff_as_of,
        v1=True,
        v23=True,
        retry="all",
        short_retry=True,
        engine="graph",
        condition_align=False,
        function_calling=False,
    )
    with bypass_cache(), collect() as gen_calls:
        r = answer_question(
            conn, idx, emb, settings.embedding_model, q, opts,
            rw=live_rw, prior_llm_calls=rw_budget, started=tr,
        )
    return _build_eval_row(
        it, r, eff_as_of=eff_as_of, engine="graph",
        rw_calls=rw_calls, gen_calls=gen_calls, rw_budget=rw_budget,
        t_rw=t_rw if rw_called else None, path_id=path_id,
        live_rewrite_used=rw_succeeded, live_rewrite_status=rw_status,
    )


def run_direct_generation(
    items: list[dict],
    *,
    private: bool = False,
    versions: bool | None = None,
    k: int | None = None,
    expected_index_digest: str | None = None,
    strict_profile: bool = False,
    max_format_retries: int = SINGLE_TURN_MAX_FORMAT_RETRIES,
    path_id: str | None = "A",
    meta_out: dict | None = None,
) -> dict[str, dict]:
    """正式单轮 A（engine="direct"）评测生成入口：与网页共用 direct_single_turn_config 和 answer_direct。

    在加载改写缓存、构建 BM25 词法索引和生成查询变体之前直接分流：
    - 绝不读写改写缓存、绝不构建 BM25 索引、绝不调用改写或 graph 补查/核验；
    - 显式绕过本地调用缓存，仅传递问题文本与生效日期（绝不传入题号、参考答案、标签或预期版本）。
    """
    base_cfg = direct_single_turn_config(
        k=k,
        include_private=private,
        versions=versions,
        expected_index_digest=expected_index_digest,
        strict_profile=strict_profile,
        max_format_retries=max_format_retries,
    )
    if base_cfg.strict_profile:
        validate_formal_profile(base_cfg, require_index_digest=True, check_keys=True)
    emb = lambda: get_embedder(settings.embedding_model)
    rows: dict[str, dict] = {}
    with connect() as conn:
        has_vec = has_direct_vectors(conn, settings.embedding_model, base_cfg.include_private)
        if not has_vec:
            raise DirectUnavailableError("单轮纯向量模式缺少可用向量索引，禁止自动回退 BM25 或 graph")
        verified_digest = ""
        if base_cfg.expected_index_digest:
            verified_digest = verify_index_digest(
                conn, settings.embedding_model, base_cfg.include_private, base_cfg.expected_index_digest
            )
            if base_cfg.strict_profile and not verified_digest:
                raise DirectUnavailableError("正式单轮 A 模式未能核验公开索引摘要，已停止执行")
        emb_obj = emb()
        emb_name = getattr(emb_obj, "name", None)
        if emb_name and emb_name != settings.embedding_model:
            raise DirectUnavailableError(
                f"已加载的向量模型与配置不符：期望 {settings.embedding_model}，实际 {emb_name}"
            )
        if meta_out is not None:
            meta_out["verified_index_digest"] = verified_digest or None
            meta_out["index_digest_format"] = INDEX_DIGEST_FORMAT
        emb_obj.encode(["warmup"])
        for it in items:
            tr = time.perf_counter()
            row = execute_formal_a_item(conn, emb, it, base_cfg, path_id=path_id)
            rows[it["id"]] = row
            print(f"  生成[A] {it['id']}  found={row['found']}  {time.perf_counter() - tr:.1f}s  "
                  f"调用 {row['llm_calls']} 次")
    return rows


def run_formal_c_generation(
    items: list[dict],
    *,
    private: bool = False,
    k: int | None = None,
    expected_index_digest: str | None = None,
    strict_profile: bool = False,
    path_id: str | None = "C",
    meta_out: dict | None = None,
) -> dict[str, dict]:
    """正式单轮 C（engine="graph"）冷启动生成入口：现场改写实际用于检索，关闭版本规则/条件核验/工具与本地缓存。

    在首次模型请求前校验公开向量可用性、向量模型名与索引摘要，绝不静默退化为 BM25。
    按每题真实改写调用结果如实记录 live_rewrite_used 与 live_rewrite_status。
    """
    base_cfg = graph_single_turn_config(
        k=k,
        include_private=private,
        expected_index_digest=expected_index_digest,
        strict_profile=strict_profile,
        require_k6=True,
    )
    if base_cfg.strict_profile:
        validate_formal_profile(base_cfg, require_index_digest=True, check_keys=True)
    emb = lambda: get_embedder(settings.embedding_model)
    rows: dict[str, dict] = {}
    with connect() as conn:
        has_vec = has_direct_vectors(conn, settings.embedding_model, base_cfg.include_private)
        if not has_vec:
            raise DirectUnavailableError("正式单轮 C 模式缺少对应公开向量索引，禁止静默退化为 BM25")
        verified_digest = ""
        if base_cfg.expected_index_digest:
            verified_digest = verify_index_digest(
                conn, settings.embedding_model, base_cfg.include_private, base_cfg.expected_index_digest
            )
            if base_cfg.strict_profile and not verified_digest:
                raise DirectUnavailableError("正式单轮 C 模式未能核验公开索引摘要，已停止执行")
        emb_obj = emb()
        emb_name = getattr(emb_obj, "name", None)
        if emb_name and emb_name != settings.embedding_model:
            raise DirectUnavailableError(
                f"已加载的向量模型与配置不符：期望 {settings.embedding_model}，实际 {emb_name}"
            )
        if meta_out is not None:
            meta_out["verified_index_digest"] = verified_digest or None
            meta_out["index_digest_format"] = INDEX_DIGEST_FORMAT
        idx = build_index(conn, base_cfg.include_private)
        emb_obj.encode(["warmup"])
        for it in items:
            tr = time.perf_counter()
            row = execute_formal_c_item(conn, idx, emb, it, base_cfg, path_id=path_id)
            rows[it["id"]] = row
            print(f"  生成[C] {it['id']}  found={row['found']}  {time.perf_counter() - tr:.1f}s  "
                  f"调用 {row['llm_calls']} 次")
    return rows


def run_generation(items: list[dict], mode: str = "hybrid", use_rewrite: bool = True,
                   dedupe: bool = True, private: bool = False,
                   v1: bool | None = None, v23: bool | None = None, retry: str | None = None,
                   short_retry: bool | None = None, versions: bool | None = None,
                   timing: bool = False, engine: str | None = None) -> dict[str, dict]:
    """默认就是 /ask 的配置；消融脚本传入别的检索配置。private：检索包括非公开文档。
    v1 / v23 / retry：Verifier 的开关和补检索策略（docs/verifier-design.md），不传时和 /ask 一样读配置。

    timing：正式测端到端延迟时才开。改写现场调一次（清掉进程内缓存）只为计时，检索用存盘的改写结果，各组检索才一致；
    存盘里没有这道题时直接用计时那次的结果（成功才存），不再多调一次。
    不开时不调这次改写（省一次调用），延迟里没有改写这一项；存盘里缺的题仍会现场补一次。

    versions：版本规则，不传时读配置。开着时把题目的 as_of（没写就是 EVAL_AS_OF）当"今天"传给检索。"""
    eff_engine = engine or settings.agent_engine
    if eff_engine == "direct":
        return run_direct_generation(items, private=private, versions=versions, path_id="A")
    versions = settings.version_rules if versions is None else versions
    cache = load_cache(private)
    emb = lambda: get_embedder(settings.embedding_model)
    rows = {}
    with connect() as conn:
        idx = build_index(conn, private)
        emb().encode(["warmup"])
        for it in items:
            q = it["question"]
            q_private = it.get("private", False)          # 非公开题：问题文本也来自非公开文档
            tr = time.perf_counter()
            t_rw = 0.0
            with collect() as rw_calls:
                if use_rewrite and timing:
                    live = rewrite(q, private=q_private, refresh=True)   # 计时；绕过旧内存缓存强制现场调用
                    t_rw = time.perf_counter() - tr
                    rw = cached_rewrite(q, cache, False, private=q_private, fresh=live)
                else:
                    rw = cached_rewrite(q, cache, False, private=q_private) if use_rewrite else Rewrite(q)
            rw_budget = rewrite_budget_calls(rw_calls, use_rewrite, rw)
            opts = AskOptions.from_settings(include_private=private, mode=mode, use_rewrite=use_rewrite,
                                            dedupe=dedupe, versions=versions, as_of=item_as_of(it),
                                            v1=v1, v23=v23, retry=retry, short_retry=short_retry, engine=eff_engine)
            with collect() as gen_calls:        # rw 已给定，检索和补检索不调模型：这里收到的都是生成
                r = answer_question(conn, idx, emb, settings.embedding_model, q, opts, rw=rw,
                                    prior_llm_calls=rw_budget, started=tr)
            a, hits = r.answer, r.hits
            first_hits_meta = [
                {"doc_id": h.doc_id, "section_id": h.section_id,
                 "chunk_ids": list(h.chunk_ids) if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])}
                for h in hits
            ]
            first_hits_sha = hashlib.sha256(
                json.dumps(first_hits_meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16]
            rw_sha = hashlib.sha256(
                json.dumps(r.rewrite.queries, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            rows[it["id"]] = {"question": q, "answer": a.text, "found": a.found, "warnings": a.warnings,
                              "error": a.error, "sources": a.sources,
                              "retrieved": [h.citation for h in hits],
                              "first_hits_meta": first_hits_meta,
                              "first_hits_sha256": first_hits_sha,
                              "rewrite_digest": {"source": r.rewrite.source, "n_queries": len(r.rewrite.queries),
                                                 "queries_sha256": rw_sha},
                              "as_of": it.get("as_of"),
                              "verify": a.verify,
                              # 模型看到但没引用的资料：评判"无依据断言"要用
                              "uncited_context": [{k: c.get(k) for k in ("citation", "doc_id", "validity", "access",
                                                                         "version", "version_note", "text")}
                                                  for c in a.context if c["n"] not in a.cited],
                              # 每题的模型调用（与 G2 预算口径统一）：现场改写取真实 collect 次数，否则按盘缓存折算 1 次 + 生成
                              "llm_calls": rw_budget + len(gen_calls),
                              "usage_rewrite": rw_calls, "usage_answer": gen_calls,
                              "latency": ({"rewrite": round(t_rw, 2)} if timing and use_rewrite else {})
                                         | {k: round(v, 2) for k, v in r.timing.items()}}
            tag = "（生成命中缓存）" if gen_calls and all(c.get("cached") for c in gen_calls) else ""
            print(f"  生成 {it['id']}  found={a.found}  {time.perf_counter() - tr:.1f}s  "
                  f"调用 {rows[it['id']]['llm_calls']} 次{tag}")
    if use_rewrite and common.REWRITE_PROFILE != common.LEGACY:
        save_cache(cache, private)
    return rows


LATENCY_MODE_NOTES = {
    "direct_vector_end_to_end": "纯向量检索 + 直接生成（不改写、无补查与核验重写），为单轮 A 完整端到端延迟",
    "live_rewrite_end_to_end": "现场查询改写 + 检索 + 生成（含补检索、重写），为完整端到端延迟",
    "generation_incomplete": "批次存在生成失败题目（如超时、异常、缺密钥、格式重试失败或空正文），不发布完整批次延迟统计（逐题原始耗时保留在 rows.*.latency）",
    "rewrite_incomplete": "部分或全部题目未完成现场模型改写（如缺密钥或失败回退），不作为有效现场改写端到端延迟",
    "disk_rewrite_retrieve_generate": "使用存盘改写，仅统计检索 + 生成（含补检索、重写），不含查询改写耗时",
    "no_rewrite_retrieve_generate": "实验主动关闭查询改写，仅统计检索 + 生成（含补检索、重写）",
    "gen_cache_hit": "命中生成/改写本地缓存，不计本次真实端到端延迟（要测真实延迟请加 --timing 或 --no-cache）",
    "reused_history": "复用历史回答（--judge-only），不计本次真实端到端延迟",
}


def _row_usage_entries(row: dict) -> list[dict]:
    gen = row.get("usage_answer")
    if gen is None:
        gen = [c for calls in ((row.get("verify") or {}).get("usage") or {}).values() for c in calls]
    return list(row.get("usage_rewrite", [])) + list(gen) + list(row.get("usage_judge", []))


def summarize_generation_only(
    items: list[dict],
    rows: dict[str, dict],
    *,
    use_rewrite: bool,
    direct: bool = False,
) -> tuple[dict, dict]:
    """仅生成模式（--no-judge / --single-turn A/C）汇总：不调自动评判，不虚报评判失败，未评判指标一律为 None。"""
    scores = {it["id"]: score_item(it, rows[it["id"]], require_answer=True, judge_enabled=False) for it in items}
    entries_by_item = {it["id"]: _row_usage_entries(rows[it["id"]]) for it in items}
    entries = [e for es in entries_by_item.values() for e in es]
    per_item_audit, batch_audit = cost.audit_usage_entries(entries_by_item)
    for it in items:
        rows[it["id"]]["audit"] = per_item_audit[it["id"]]

    gen_cached = any(e.get("cached") for e in entries if e.get("role") != "judge")
    gen_ok = lambda xs: [s for s in xs if not s.get("generation_error")]
    all_scores = [scores[i["id"]] for i in items]
    ans = gen_ok([scores[i["id"]] for i in items if has_evidence(i)])
    none = gen_ok([scores[i["id"]] for i in items if refuse_kind(i) == "none"])
    answered_ev = [s for s in ans if not s["refused"] and "evidence_cited" in s]
    pct = lambda xs, q: statistics.quantiles(xs, n=20)[q - 1] if len(xs) >= 2 else (xs[0] if xs else 0.0)
    n_gen_err = sum(bool(s.get("generation_error")) for s in all_scores)
    n_ok = len(all_scores) - n_gen_err
    n_refused = sum(not s.get("generation_error") and bool(s.get("refused")) for s in all_scores)

    if gen_cached or n_gen_err > 0 or not items:
        lat0, lat = [], []
    else:
        lat0 = [
            (rows[it["id"]].get("latency") or {}).get("retrieve", 0.0)
            + (rows[it["id"]].get("latency") or {}).get("generate", 0.0)
            for it in items
        ]
        lat = [
            x + (rows[it["id"]].get("latency") or {}).get("rewrite", 0.0)
            for x, it in zip(lat0, items)
        ]
    calls = [rows[it["id"]]["llm_calls"] for it in items if "llm_calls" in rows[it["id"]]]

    llm_all = llm_summary()
    summary: dict = {
        "judged": False,
        "judge_mode": "not_run",
        "n_items": len(items),
        "n_answerable": sum(i["answerable"] for i in items),
        "n_unanswerable": sum(not i["answerable"] for i in items),
        "n_insufficient": sum(refuse_kind(i) == "insufficient" for i in items),
        "n_found": n_ok - n_refused,
        "n_refused": n_refused,
        "n_generation_errors": n_gen_err,
        "n_judge_not_run": n_ok,
        "n_judge_succeeded": 0,
        "n_judge_failed": 0,
        "n_judge_calls": 0,
        "n_judge_retries": 0,
        "n_judge_cache_hits": 0,
        "refusal_rate": sum(s["refused"] for s in none) / len(none) if none else None,
        "miss_refusal_rate": None,
        "n_unstated_missing": None,
        "false_refusal_rate": sum(s["refused"] for s in ans) / len(ans) if ans else None,
        "evidence_cited": statistics.mean(s["evidence_cited"] for s in answered_ev) if answered_ev else None,
        "citation_precision": None,
        "uncited_claim_rate": None,
        "point_coverage": None,
        "ungrounded_claim_rate": None,
        "ungrounded_claim_rate_unanswerable": None,
        "n_ungrounded_answers": None,
        "latency_p50": round(statistics.median(lat), 3) if lat else None,
        "latency_p95": round(pct(lat, 19), 3) if lat else None,
        "latency_mean": round(statistics.mean(lat), 3) if lat else None,
        "latency_no_rewrite_p95": round(pct(lat0, 19), 3) if lat0 else None,
        "llm_calls_mean": round(statistics.mean(calls), 2) if calls else None,
        "audit_status": batch_audit["status"],
        "model_usage_audit": batch_audit,
        "llm": {
            "rewrite": None if (direct or not use_rewrite) else llm_all["rewrite"],
            "answer": llm_all["answer"],
            "judge": None,
        },
        "cost": cost.report(entries),
    }
    if gen_cached:
        summary["latency_mode"] = "gen_cache_hit"
        summary["latency_with_rewrite"] = False
        summary["latency_valid"] = False
        summary["latency_p50"] = None
        summary["latency_p95"] = None
        summary["latency_mean"] = None
        summary["latency_no_rewrite_p95"] = None
        summary["latency_note"] = LATENCY_MODE_NOTES["gen_cache_hit"]
    elif n_gen_err > 0 or not items:
        summary["latency_mode"] = "generation_incomplete"
        summary["latency_with_rewrite"] = False
        summary["latency_valid"] = False
        summary["latency_p50"] = None
        summary["latency_p95"] = None
        summary["latency_mean"] = None
        summary["latency_no_rewrite_p95"] = None
        summary["latency_note"] = LATENCY_MODE_NOTES["generation_incomplete"]
    elif direct:
        summary["latency_mode"] = "direct_vector_end_to_end"
        summary["latency_with_rewrite"] = False
        summary["latency_valid"] = True
        summary["latency_note"] = LATENCY_MODE_NOTES["direct_vector_end_to_end"]
    else:
        has_live_status = bool(items) and any("live_rewrite_status" in rows[it["id"]] for it in items)
        all_live_ok = bool(items) and all(rows[it["id"]].get("live_rewrite_used") is True for it in items)
        has_live_rw = bool(items) and all("rewrite" in (rows[it["id"]].get("latency") or {}) for it in items)
        if not use_rewrite:
            mode_name = "no_rewrite_retrieve_generate"
            summary["latency_with_rewrite"] = False
            summary["latency_valid"] = True
        elif has_live_status and not all_live_ok:
            mode_name = "rewrite_incomplete"
            summary["latency_with_rewrite"] = False
            summary["latency_valid"] = False
            summary["latency_p50"] = None
            summary["latency_p95"] = None
            summary["latency_mean"] = None
            summary["latency_no_rewrite_p95"] = None
        elif has_live_rw:
            mode_name = "live_rewrite_end_to_end"
            summary["latency_with_rewrite"] = True
            summary["latency_valid"] = True
        else:
            mode_name = "disk_rewrite_retrieve_generate"
            summary["latency_with_rewrite"] = False
            summary["latency_valid"] = True
        summary["latency_mode"] = mode_name
        summary["latency_note"] = LATENCY_MODE_NOTES[mode_name]
    return scores, summary


def judge_and_score(items: list[dict], rows: dict[str, dict], judge_only: bool = False, *,
                    use_rewrite: bool | None = None) -> tuple[dict, dict]:
    """请评判，再算每题分数和汇总。会把评判结果写回 rows。

    judge_only：回答是以前存下的（--judge-only）。这时 summary.cost 只算这次的评判调用；
    原来生成和改写的用量另放在 summary.cost_generation，标明是历史记录，不是这次花的。

    use_rewrite：本组是否开启了查询改写（None 默认按开启处理；消融中主动关闭改写的组显式传 False）。

    作答了的有证据题：引用、要点（insufficient 题加判缺的那几点）。12-12 起拒答和 none 题的回答也评判，
    只用来算无依据断言率（拒答时也可能给背景信息）；生成出错、没有正文的不评。"""
    for it in items:
        row = rows[it["id"]]
        row.pop("judge", None)
        row.pop("judge_error", None)
        row["usage_judge"] = []
        if not row.get("error") and not _is_empty_found_row(row, require_answer=True) and isinstance(row.get("answer"), str) and row["answer"].strip():
            answered = has_evidence(it) and row["found"]
            # 非公开题、引用或没引用的资料里有非公开片段，都算带非公开内容（旧结果的未引用片段没记 access，按非公开算）
            private = it.get("private", False) or any(s.get("access") != "public"
                                                      for s in row["sources"] + (row.get("uncited_context") or []))
            with collect() as calls:
                try:
                    row["judge"] = judge(it["question"], row["answer"], row["sources"],
                                         it["answer_points"] if answered else [],
                                         missing=it.get("missing_point") if refuse_kind(it) == "insufficient" else None,
                                         uncited=row.get("uncited_context"), private=private)
                except LLMError as e:
                    row["judge_error"] = str(e)
            row["usage_judge"] = calls
            print(f"  评判 {it['id']}{'（命中缓存）' if calls and all(c.get('cached') for c in calls) else ''}")
    scores = {it["id"]: score_item(it, rows[it["id"]], require_answer=True) for it in items}
    entries_by_item = {it["id"]: _row_usage_entries(rows[it["id"]]) for it in items}
    entries = [e for es in entries_by_item.values() for e in es]
    gen_cached = (not judge_only) and any(e.get("cached") for e in entries if e.get("role") != "judge")
    n_gen_err = sum(bool(scores[it["id"]].get("generation_error")) for it in items)
    if judge_only or gen_cached or n_gen_err > 0 or not items:
        lat0, lat = [], []
    else:
        lat0 = [
            (rows[it["id"]].get("latency") or {}).get("retrieve", 0.0)
            + (rows[it["id"]].get("latency") or {}).get("generate", 0.0)
            for it in items
        ]
        lat = [
            x + (rows[it["id"]].get("latency") or {}).get("rewrite", 0.0)
            for x, it in zip(lat0, items)
        ]
    calls = [rows[it["id"]]["llm_calls"] for it in items if "llm_calls" in rows[it["id"]]]
    judge_usage = [rows[it["id"]].get("usage_judge") or [] for it in items]
    judge_calls = [sum(not e.get("cached") for e in u) for u in judge_usage]
    judge_cache_hits = [sum(bool(e.get("cached")) for e in u) for u in judge_usage]
    summary = summarize(items, scores, lat, lat0, calls, judge_calls=judge_calls, judge_cache_hits=judge_cache_hits)
    summary["llm"] = llm_summary()
    if not judge_only:
        per_item_audit, batch_audit = cost.audit_usage_entries(entries_by_item)
        for it in items:
            rows[it["id"]]["audit"] = per_item_audit[it["id"]]
        summary["audit_status"] = batch_audit["status"]
        summary["model_usage_audit"] = batch_audit
    if judge_only:
        summary["latency_mode"] = "reused_history"
        summary["latency_with_rewrite"] = False
        summary["latency_valid"] = False
        summary["latency_p50"] = None
        summary["latency_p95"] = None
        summary["latency_mean"] = None
        summary["latency_no_rewrite_p95"] = None
        summary["latency_note"] = LATENCY_MODE_NOTES["reused_history"]
        summary["cost"] = cost.report([e for e in entries if e.get("role") == "judge"])
        summary["cost_generation"] = cost.report([e for e in entries if e.get("role") != "judge"]) | {
            "note": "以前存下的回答的生成用量，不是这次花的"}
    elif gen_cached:
        summary["latency_mode"] = "gen_cache_hit"
        summary["latency_with_rewrite"] = False
        summary["latency_valid"] = False
        summary["latency_p50"] = None
        summary["latency_p95"] = None
        summary["latency_mean"] = None
        summary["latency_no_rewrite_p95"] = None
        summary["latency_note"] = LATENCY_MODE_NOTES["gen_cache_hit"]
        summary["cost"] = cost.report(entries)
    elif n_gen_err > 0 or not items:
        summary["latency_mode"] = "generation_incomplete"
        summary["latency_with_rewrite"] = False
        summary["latency_valid"] = False
        summary["latency_p50"] = None
        summary["latency_p95"] = None
        summary["latency_mean"] = None
        summary["latency_no_rewrite_p95"] = None
        summary["latency_note"] = LATENCY_MODE_NOTES["generation_incomplete"]
        summary["cost"] = cost.report(entries)
    else:
        has_live_rw = bool(items) and all("rewrite" in (rows[it["id"]].get("latency") or {}) for it in items)
        if use_rewrite is False:
            mode = "no_rewrite_retrieve_generate"
            summary["latency_with_rewrite"] = False
        elif has_live_rw:
            mode = "live_rewrite_end_to_end"
            summary["latency_with_rewrite"] = True
        else:
            mode = "disk_rewrite_retrieve_generate"
            summary["latency_with_rewrite"] = False
        summary["latency_mode"] = mode
        summary["latency_valid"] = True
        summary["latency_note"] = LATENCY_MODE_NOTES[mode]
        summary["cost"] = cost.report(entries)
    return scores, summary


def usage_entries(rows: list[dict]) -> list[dict]:
    """每题的全部调用记录：改写、生成（usage_answer；12-13 以前在 verify.usage 里）、评判。"""
    out = []
    for r in rows:
        gen = r.get("usage_answer")
        if gen is None:
            gen = [c for calls in ((r.get("verify") or {}).get("usage") or {}).values() for c in calls]
        out += r.get("usage_rewrite", []) + gen + r.get("usage_judge", [])
    return out


def _load_json_strict(path: Path) -> dict:
    """读取 JSON 并拦截同一对象内的重复键（例如历史文件中出现重复题号）。"""
    def no_dup_pairs(pairs: list[tuple[str, object]]) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise SystemExit(f"历史结果文件 {path.name} 存在重复键（题号冲突）：{k}")
            out[k] = v
        return out

    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_dup_pairs)
    except json.JSONDecodeError as e:
        raise SystemExit(f"历史结果文件 {path.name} 不是合法 JSON：{e}") from e
    if not isinstance(data, dict):
        raise SystemExit(f"历史结果文件 {path.name} 顶层不是对象")
    return data


def _matching_experiment_runs(base_path: Path) -> list[Path]:
    """列出与基名 base_path 对应的同实验全部历史文件（含原文件与 -runN 另存文件，不含其他子集或 -rejudge）。"""
    if not base_path.parent.exists():
        return []
    pat = re.compile(rf"^{re.escape(base_path.stem)}(?:-run(\d+))?{re.escape(base_path.suffix)}$")
    hits: list[tuple[int, Path]] = []
    for p in base_path.parent.iterdir():
        if not p.is_file():
            continue
        m = pat.fullmatch(p.name)
        if m:
            hits.append((int(m.group(1)) if m.group(1) else 1, p))
    hits.sort(key=lambda x: (x[0], x[1].name))
    return [p for _, p in hits]


def _resolve_judge_only_source(res_dir: Path, split: str, args) -> Path:
    """在当前公开/私有结果目录内定位可复用的历史回答文件：
    - 显式指定 --source 时直接使用（仍执行公开/私有隔离校验）；
    - 自动定位时，若同实验存在原始文件及 -run2 等多份结果，在调用模型前报错提示明确指定 --source。"""
    if getattr(args, "source", None):
        src = Path(args.source)
        if not args.private and src.resolve().is_relative_to(PRIVATE_DIR.resolve()):
            raise SystemExit("公开模式禁止读取私有目录中的历史结果")
        if not src.exists():
            raise SystemExit(f"指定的历史回答文件不存在：{src.name}")
        return src

    tag_part = f"-{args.tag}" if args.tag else ""
    rev_part = "-reviewed" if args.reviewed_only else ""
    full_suf = runopts.suffix(args)
    no_quick = argparse.Namespace(quick=False)
    no_quick_suf = runopts.suffix(no_quick)

    candidates: list[Path] = []
    for name in (
        f"answer-{split}{rev_part}{full_suf}{tag_part}.json",
        f"answer-{split}{full_suf}{tag_part}.json",
        f"answer-{split}{rev_part}{no_quick_suf}{tag_part}.json",
        f"answer-{split}{no_quick_suf}{tag_part}.json",
        f"answer-{split}{tag_part}.json",
        f"answer-{split}-dev{tag_part}.json",
    ):
        p = res_dir / name
        if p not in candidates:
            candidates.append(p)
    for p in candidates:
        matches = _matching_experiment_runs(p)
        if len(matches) > 1:
            names = ", ".join(m.name for m in matches)
            raise SystemExit(f"找到多份同实验历史结果（{names}），请通过 --source 明确指定要复用的文件")
        if len(matches) == 1:
            src = matches[0]
            if not args.private and src.resolve().is_relative_to(PRIVATE_DIR.resolve()):
                raise SystemExit("公开模式禁止读取私有目录中的历史结果")
            return src
    raise SystemExit(f"找不到可复用的历史回答文件：{candidates[0].name}")


def _summary_marks_private(old: dict) -> bool:
    """识别新旧版本结果中所有已知的非公开范围标记（含旧版 summary.retrieval.include_private=true）。"""
    old_sum = old.get("summary") if isinstance(old.get("summary"), dict) else {}
    gen_cfg = old_sum.get("generation_config") if isinstance(old_sum.get("generation_config"), dict) else {}
    cfg = old.get("config") if isinstance(old.get("config"), dict) else {}
    containers = (
        old_sum,
        old_sum.get("subset"),
        old_sum.get("retrieval"),
        old_sum.get("judge_config"),
        gen_cfg,
        gen_cfg.get("retrieval"),
        cfg,
        cfg.get("subset"),
        cfg.get("retrieval"),
    )
    for c in containers:
        if isinstance(c, dict) and (c.get("include_private") is True or c.get("private") is True):
            return True
    return False


def _historical_version_rules_enabled(old_sum: dict) -> bool:
    """判断历史回答生成时或当前配置是否启用了版本规则。"""
    if bool(settings.version_rules):
        return True
    gen_cfg = old_sum.get("generation_config") if isinstance(old_sum.get("generation_config"), dict) else {}
    for c in (old_sum, old_sum.get("retrieval"), gen_cfg, gen_cfg.get("retrieval")):
        if isinstance(c, dict) and c.get("version_rules") is True:
            return True
    return False


def _prepare_judge_only_rows(items: list[dict], old: dict, src_name: str, *, allow_private: bool = False) -> dict[str, dict]:
    """校验历史结果是否包含全部选中题目、无题号/日期冲突且符合公开/私有隔离，仅深拷贝返回选中题目的回答记录。"""
    if "scores" in old and not isinstance(old["scores"], dict):
        raise SystemExit(f"历史结果文件 {src_name} 的 scores 不是对象")
    old_sum = old.get("summary") if isinstance(old.get("summary"), dict) else {}
    if not allow_private and _summary_marks_private(old):
        raise SystemExit(f"公开模式禁止复用含非公开范围的历史结果：{src_name}")

    old_rows = old.get("rows")
    if not isinstance(old_rows, dict):
        raise SystemExit(f"历史结果文件 {src_name} 缺少合法 rows 对象")
    for rid, r in old_rows.items():
        if not isinstance(r, dict):
            raise SystemExit(f"历史结果文件 {src_name} 的 rows[{rid!r}] 不是对象")
        if "id" in r and r["id"] != rid:
            raise SystemExit(f"历史结果文件 {src_name} 存在题号冲突：键 {rid} 与内部 id {r['id']} 不一致")

    missing_ids = [it["id"] for it in items if it["id"] not in old_rows]
    if missing_ids:
        raise SystemExit(f"历史结果文件 {src_name} 缺少选中题目：{missing_ids}")

    check_as_of = _historical_version_rules_enabled(old_sum)
    selected: dict[str, dict] = {}
    for it in items:
        iid = it["id"]
        r = old_rows[iid]
        if not isinstance(r.get("found"), bool) and not r.get("error"):
            raise SystemExit(f"历史结果文件 {src_name} 的 {iid} 缺少布尔类型 found 字段")
        if "sources" in r and not isinstance(r["sources"], list):
            raise SystemExit(f"历史结果文件 {src_name} 的 {iid}.sources 不是列表")
        rq = r.get("question")
        if isinstance(rq, str) and rq.strip() and normalize(rq) != normalize(it["question"]):
            raise SystemExit(f"历史结果文件 {src_name} 存在题号冲突：{iid} 的问题文本与当前题集不一致")
        if check_as_of:
            cur_as_of, row_as_of = it.get("as_of"), r.get("as_of")
            if cur_as_of is not None and row_as_of is not None:
                cur_s = cur_as_of.strip() if isinstance(cur_as_of, str) else ""
                row_s = row_as_of.strip() if isinstance(row_as_of, str) else ""
                if (not cur_s or not row_s) and cur_as_of != row_as_of:
                    raise SystemExit(f"历史结果文件 {src_name} 存在版本日期冲突：{iid} 的 as_of 格式异常")
                if cur_s and row_s and cur_s != row_s:
                    raise SystemExit(
                        f"历史结果文件 {src_name} 存在版本日期冲突：{iid} 的历史 as_of={row_s} 与当前题目 as_of={cur_s} 不一致"
                    )
        if not allow_private:
            if r.get("private") is True:
                raise SystemExit(f"公开模式禁止复用含非公开题目的历史结果：{src_name}（{iid}）")
            all_ctx = list(r.get("sources") or []) + list(r.get("uncited_context") or [])
            if any(isinstance(s, dict) and "access" in s and s.get("access") != "public" for s in all_ctx):
                raise SystemExit(f"公开模式禁止复用含非公开片段的历史结果：{src_name}（{iid}）")
        copied = copy.deepcopy(r)
        copied.setdefault("sources", [])
        selected[iid] = copied
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="dev")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--no-judge", action="store_true",
                    help="仅执行生成与记录，不调用自动评判（供盲评使用；未评判指标记为 null，不记 0 分或评判失败）")
    ap.add_argument("--single-turn", choices=["A", "C"],
                    help="正式单轮仅生成入口：A（纯向量直答 direct）或 C（混合检索 + graph 现场改写）；默认强制正式配置与索引摘要校验，关闭自动评判、全部本地缓存与非公开范围")
    ap.add_argument("--index-digest", default="",
                    help="预期公开索引 SHA256 摘要（至少 12 位十六进制，--single-turn 与 --strict-profile 必填），开跑前校验不符即停")
    ap.add_argument("--strict-profile", action="store_true",
                    help="严格核对正式签字单轮配置与公开索引摘要（公开范围、BGE-M3、DeepSeek formal、原提示摘要与输出上限）")
    ap.add_argument("--source", help="--judge-only 时可选指定要复用的历史结果文件")
    ap.add_argument("--reviewed-only", action="store_true")
    ap.add_argument("--tag", default="", help="结果另存为 answer-<split>-<tag>.json：同一配置跑几次看生成波动时用")
    ap.add_argument("--engine", choices=["direct", "legacy", "graph", "agent"],
                    help="显式指定编排引擎（覆盖 AGENT_ENGINE；不修改全局默认配置）")
    ap.add_argument("--private", action="store_true", help="全量索引 + 非公开题；结果和改写缓存写到 evals/private/")
    runopts.add_args(ap, answer=True)
    args = ap.parse_args()
    # 保证无论正常完成、参数拒绝还是执行异常退出，均完整恢复全局模型预设与改写配置
    with runopts.applied(args):
        _run_main(args)


def _is_blocked_legacy_test_split(raw_split: str) -> bool:
    """拦截指向独立测试集的字面值与任意等价路径别名（如 ./test、../evals/test、private/test、TEST 等）。"""
    s = (raw_split or "").strip()
    if not s:
        return True
    low = s.lower()
    if low in ("test", "test.jsonl"):
        return True
    # 拦截路径穿越或带目录分隔符的非法 split（正常公开/私有 split 仅允许简单名称如 dev）
    if "/" in s or "\\" in s or ".." in s or s.startswith("."):
        return True
    pub_test = (EVALS_DIR / "test.jsonl").resolve()
    priv_test = (PRIVATE_DIR / "test.jsonl").resolve()
    for cand in (EVALS_DIR / f"{s}.jsonl", EVALS_DIR / s, PRIVATE_DIR / f"{s}.jsonl", PRIVATE_DIR / s):
        try:
            r = cand.resolve()
        except OSError:
            continue
        if str(r).lower() in (str(pub_test).lower(), str(priv_test).lower()):
            return True
    return False


def _run_main(args) -> None:
    # 防止旧版开发入口绕过正式评测执行保护直接运行独立测试集（含 ./test 等所有等价路径）
    if not args.judge_only and _is_blocked_legacy_test_split(args.split):
        raise SystemExit(
            f"禁止通过旧版 evals.run_answer 直接运行独立测试集或非法路径拆分（split={args.split!r}）："
            "正式评测必须使用受保护的配对入口 python -m evals.formal_eval（含签署校验、逐次预算预留、时间窗与可恢复账本）"
        )
    # 参数与配置冲突前置校验（在读取缓存、建索引或估算费用之前拦截）
    if args.judge_only and args.no_judge:
        raise SystemExit("参数冲突：--judge-only 与 --no-judge 不能同时使用")
    if args.single_turn and args.judge_only:
        raise SystemExit("参数冲突：--single-turn 为正式单轮仅生成入口，不能与 --judge-only 同时使用")
    if args.single_turn == "A" and args.engine not in (None, "direct"):
        raise SystemExit(f"参数冲突：--single-turn A 固定使用 engine=direct，不能指定 --engine {args.engine}")
    if args.single_turn == "C" and args.engine not in (None, "graph"):
        raise SystemExit(f"参数冲突：--single-turn C 固定使用 engine=graph，不能指定 --engine {args.engine}")
    if args.single_turn and args.private:
        raise SystemExit("配置冲突：正式单轮评测（--single-turn A/C）限定公开范围，不允许 --private")
    if args.single_turn and args.gen_cache:
        raise SystemExit("配置冲突：正式单轮评测关闭本地生成缓存，不允许 --gen-cache")
    if args.single_turn and args.rewrite_cache == "legacy":
        raise SystemExit("配置冲突：正式单轮评测禁用历史改写缓存，不允许 --rewrite-cache legacy")

    effective_engine: str = (
        "direct" if args.single_turn == "A"
        else ("graph" if args.single_turn == "C" else (args.engine or settings.agent_engine))
    )
    if effective_engine == "direct" and args.gen_cache:
        raise SystemExit("配置冲突：direct 模式关闭本地生成缓存，不允许 --gen-cache")
    no_judge = bool(args.no_judge or args.single_turn is not None)
    is_direct = effective_engine == "direct"
    is_formal_c = args.single_turn == "C"
    # 严格参数（--strict-profile / --index-digest）不允许在无法实际执行校验的入口静默失效
    has_strict_args = bool(args.strict_profile or args.index_digest)
    if has_strict_args:
        if args.judge_only:
            raise SystemExit(
                "参数冲突：--strict-profile / --index-digest 仅用于正式单轮生成校验，不能与 --judge-only 同用"
            )
        if args.single_turn is None and not is_direct:
            raise SystemExit(
                "参数冲突：--strict-profile / --index-digest 仅支持正式单轮入口（请改用 --single-turn A、"
                "--single-turn C 或 --engine direct）；当前入口（"
                f"{effective_engine}）不执行单轮严格校验，禁止静默忽略参数"
            )
    # 正式单轮入口（--single-turn A/C）自动启用正式配置与索引摘要强制校验；普通开发入口保留灵活度
    enforce_formal = bool(args.single_turn is not None or args.strict_profile)

    # 前置校验单轮配置（k、strict_profile、索引摘要、正式模型与可用密钥等），不修改全局 settings
    single_turn_cfg = None
    if is_direct:
        try:
            single_turn_cfg = direct_single_turn_config(
                k=settings.answer_k,
                include_private=args.private,
                expected_index_digest=args.index_digest or None,
                strict_profile=True if enforce_formal else None,
            )
            if single_turn_cfg.strict_profile:
                validate_formal_profile(single_turn_cfg, require_index_digest=True, check_keys=True)
        except DirectConfigError as exc:
            raise SystemExit(str(exc)) from exc
    elif is_formal_c:
        try:
            single_turn_cfg = graph_single_turn_config(
                k=settings.answer_k,
                include_private=args.private,
                expected_index_digest=args.index_digest or None,
                strict_profile=True if enforce_formal else None,
                require_k6=True,
            )
            if single_turn_cfg.strict_profile:
                validate_formal_profile(single_turn_cfg, require_index_digest=True, check_keys=True)
        except DirectConfigError as exc:
            raise SystemExit(str(exc)) from exc

    items = runopts.select([i for i in load(args.split, args.private) if i["reviewed"] or not args.reviewed_only],
                           args, args.split)
    if not items:
        raise SystemExit("没有符合筛选条件的题目")
    runopts.validate_unique_items(items)

    res_dir = results_dir(args.private)
    rev_part = "-reviewed" if args.reviewed_only else ""
    tag_part = f"-{args.tag}" if args.tag else ""
    rejudge_part = "-rejudge" if args.judge_only else ""
    if args.single_turn:
        path_part = f"-single-turn-{args.single_turn}"
        nojudge_part = ""
    elif is_direct:
        path_part = "-direct"
        nojudge_part = "-nojudge" if no_judge else ""
    else:
        path_part = ""
        nojudge_part = "-nojudge" if no_judge else ""
    base_out = res_dir / f"answer-{args.split}{path_part}{rev_part}{runopts.suffix(args)}{tag_part}{rejudge_part}{nojudge_part}.json"

    old: dict = {}
    src_path: Path | None = None
    preloaded_rows: dict[str, dict] | None = None
    if args.judge_only:
        src_path = _resolve_judge_only_source(res_dir, args.split, args)
        old = _load_json_strict(src_path)
        preloaded_rows = _prepare_judge_only_rows(items, old, src_path.name, allow_private=bool(args.private))

    # A 在改写缓存读取与估价前分流；正式单轮 A/C 与 --no-judge 禁用对应缓存
    if args.single_turn:
        roles: set[str] = set()
    else:
        roles = set(runopts.cache_roles(args))
        if is_direct:
            roles -= {"rewrite", "answer"}
        if no_judge:
            roles.discard("judge")

    if args.judge_only:
        n_rw = 0
    elif is_direct:
        n_rw = 0
    elif is_formal_c:
        n_rw = len(items)
    else:
        n_rw = len(items) if args.timing else runopts.rewrite_misses(items, load_cache(args.private))

    est = cost.estimate(
        {"rewrite": n_rw, "answer": 0 if args.judge_only else len(items), "judge": 0 if no_judge else len(items)},
        calls_per_item={"answer": 1.0} if is_direct else None,
    )
    llm_roles_all = llm_summary()
    shown_roles = [
        r for r in ("rewrite", "answer", "judge")
        if not (r == "rewrite" and is_direct) and not (r == "judge" and no_judge)
    ]
    print(f"{len(items)} 题；路径：{effective_engine}"
          + (f"（正式单轮 {args.single_turn}）" if args.single_turn else "")
          + "；模型：" + "；".join(
              f"{cost.ROLE_NAMES[r]} {llm_roles_all[r].get('provider')}/{llm_roles_all[r].get('model')}"
              f"（思考 {llm_roles_all[r].get('thinking')}）" for r in shown_roles
          ))
    print(f"复用缓存的环节：{', '.join(cost.ROLE_NAMES[r] for r in sorted(roles)) or '无'}")
    print(cost.format_estimate(est))
    runopts.confirm_budget(est["total"], args)

    subset_meta = {
        "split": args.split,
        "reviewed_only": bool(args.reviewed_only),
        "quick": bool(args.quick),
        "private": bool(args.private),
        "n_items": len(items),
    }
    judge_cfg = (
        {"enabled": False, "mode": "blind_eval_generation_only", "include_private": bool(args.private)}
        if no_judge
        else runopts.effective_judge_config(cache_roles_used=roles, include_private=args.private)
    )

    run_meta: dict = {}
    with runopts.reserve_output(base_out) as reserved:
        out = reserved.paths["out"]
        with use_cache(runopts.LLM_CACHE_DIR, roles) as cc:
            if args.judge_only:
                assert preloaded_rows is not None and src_path is not None
                rows = preloaded_rows
            elif is_direct:
                assert single_turn_cfg is not None
                try:
                    rows = run_direct_generation(
                        items,
                        private=args.private,
                        versions=single_turn_cfg.version_rules,
                        k=single_turn_cfg.k,
                        expected_index_digest=single_turn_cfg.expected_index_digest or None,
                        strict_profile=single_turn_cfg.strict_profile,
                        path_id="A",
                        meta_out=run_meta,
                    )
                except (DirectConfigError, DirectUnavailableError) as exc:
                    raise SystemExit(str(exc)) from exc
            elif is_formal_c:
                assert single_turn_cfg is not None
                try:
                    rows = run_formal_c_generation(
                        items,
                        private=args.private,
                        k=single_turn_cfg.k,
                        expected_index_digest=single_turn_cfg.expected_index_digest or None,
                        strict_profile=single_turn_cfg.strict_profile,
                        path_id="C",
                        meta_out=run_meta,
                    )
                except (DirectConfigError, DirectUnavailableError) as exc:
                    raise SystemExit(str(exc)) from exc
            else:
                rows = run_generation(items, private=args.private, timing=args.timing, engine=effective_engine)

            if no_judge:
                scores, summary = summarize_generation_only(
                    items, rows, use_rewrite=not is_direct, direct=is_direct,
                )
            else:
                scores, summary = judge_and_score(
                    items, rows, judge_only=args.judge_only,
                    use_rewrite=False if is_direct else None,
                )
                if is_direct and summary.get("latency_mode") == "no_rewrite_retrieve_generate":
                    summary["latency_mode"] = "direct_vector_end_to_end"
                    summary["latency_note"] = LATENCY_MODE_NOTES["direct_vector_end_to_end"]

            if args.judge_only:      # 保留原生成阶段配置（缺失项标 unknown），单独记录本次评判配置
                assert src_path is not None
                gen_cfg = runopts.extract_historical_generation_config(old.get("summary") or {}, src_path.name)
                summary["generation_reused"] = True
                summary["llm"] = {
                    "rewrite": gen_cfg["llm"]["rewrite"],
                    "answer": gen_cfg["llm"]["answer"],
                    "judge": judge_cfg["llm"],
                }
            elif is_direct:
                assert single_turn_cfg is not None
                gen_cfg = runopts.effective_generation_config(
                    engine="direct",
                    mode="vector",
                    k=single_turn_cfg.k,
                    use_rewrite=False,
                    dedupe=False,
                    versions=single_turn_cfg.version_rules,
                    v1=False,
                    v23=False,
                    retry=None,
                    short_retry=False,
                    condition_align=False,
                    function_calling=False,
                    include_private=args.private,
                    cache_roles_used=set(),
                    rewrite_cache_mode="disabled",
                    timing=False,
                    candidates=SINGLE_TURN_CANDIDATES,
                    default_as_of=SINGLE_TURN_DEFAULT_AS_OF.isoformat(),
                    max_format_retries=single_turn_cfg.max_format_retries,
                    local_answer_cache=False,
                    single_turn_path="A",
                    system_sha256=prompt_sha256(SYSTEM)[:12],
                    expected_index_digest=single_turn_cfg.expected_index_digest or None,
                    verified_index_digest=run_meta.get("verified_index_digest"),
                    index_digest_format=run_meta.get("index_digest_format"),
                )
            elif is_formal_c:
                assert single_turn_cfg is not None
                rw_stats = {
                    "n_items": len(rows),
                    "n_called": sum(
                        any(not c.get("cached") for c in (r.get("usage_rewrite") or []))
                        for r in rows.values()
                    ),
                    "n_succeeded": sum(r.get("live_rewrite_used") is True for r in rows.values()),
                    "n_fallback_glossary": sum(r.get("live_rewrite_status") == "fallback_glossary" for r in rows.values()),
                    "n_no_key": sum(r.get("live_rewrite_status") == "no_key" for r in rows.values()),
                    "n_failed": sum(r.get("live_rewrite_status") == "failed" for r in rows.values()),
                }
                all_live_rw_ok = bool(rows) and rw_stats["n_succeeded"] == len(rows)
                gen_cfg = runopts.effective_generation_config(
                    engine="graph",
                    mode="hybrid",
                    k=single_turn_cfg.k,
                    use_rewrite=True,
                    dedupe=True,
                    versions=False,
                    v1=True,
                    v23=True,
                    retry="all",
                    short_retry=True,
                    condition_align=False,
                    function_calling=False,
                    include_private=args.private,
                    cache_roles_used=set(),
                    rewrite_cache_mode="disabled",
                    timing=all_live_rw_ok,
                    candidates=single_turn_cfg.candidates,
                    default_as_of=SINGLE_TURN_DEFAULT_AS_OF.isoformat(),
                    max_format_retries=single_turn_cfg.max_format_retries,
                    local_answer_cache=False,
                    live_rewrite_used_for_retrieval=all_live_rw_ok,
                    live_rewrite_stats=rw_stats,
                    rewrite_memory_cache=False,
                    single_turn_path="C",
                    system_sha256=prompt_sha256(SYSTEM_V1)[:12],
                    expected_index_digest=single_turn_cfg.expected_index_digest or None,
                    verified_index_digest=run_meta.get("verified_index_digest"),
                    index_digest_format=run_meta.get("index_digest_format"),
                )
            else:
                gen_cfg = runopts.effective_generation_config(
                    engine=effective_engine,
                    mode="hybrid",
                    k=settings.answer_k,
                    use_rewrite=True,
                    dedupe=True,
                    versions=settings.version_rules,
                    v1=settings.verify_v1,
                    v23=settings.verify_v23,
                    retry=settings.verify_retry,
                    short_retry=settings.verify_short_retry,
                    condition_align=settings.verify_condition_align,
                    function_calling=settings.agent_function_calling,
                    include_private=args.private,
                    cache_roles_used=roles,
                    rewrite_cache_mode=args.rewrite_cache,
                    timing=args.timing,
                )
            summary["engine"] = gen_cfg["engine"]
            if args.single_turn:
                summary["single_turn_path"] = args.single_turn
            elif is_direct:
                summary["single_turn_path"] = "A"
            summary["version_rules"] = gen_cfg["version_rules"]
            summary["condition_align"] = gen_cfg["condition_align"]
            summary["function_calling"] = gen_cfg["function_calling"]
            summary["generation_config"] = gen_cfg
            summary["judge_config"] = judge_cfg
            summary["subset"] = subset_meta
            if cc:
                summary["cache_hits"] = {r: {"hit": cc.hits[r], "miss": cc.misses[r]} for r in sorted(cc.roles)}
        summary["estimate"] = est

        # 先原子落盘再打印，避免格式化异常导致整组付费实验结果丢失
        reserved.write_text("out", json.dumps({"summary": summary, "scores": scores, "rows": rows}, ensure_ascii=False, indent=1))

    if no_judge:
        print(f"\n{'题':<9}{'类型':<14}{'作答':>4}{'证据':>6}{'评判':>8}{'秒':>6}")
        for it in items:
            s, r = scores[it["id"]], rows[it["id"]]
            lat_map = r.get("latency") if isinstance(r.get("latency"), dict) else {}
            sec_col = f"{sum(lat_map.values()):>6.2f}" if lat_map else f"{'—':>6}"
            if s.get("generation_error"):
                print(f"{it['id']:<9}{it['type']:<14}{'错!':>4}{'—':>6}{'未评判':>8}{sec_col}")
            elif s["refused"]:
                print(f"{it['id']:<9}{it['type']:<14}{'拒':>4}{'—':>6}{'未评判':>8}{sec_col}")
            else:
                ev_str = f"{s['evidence_cited']:>6.2f}" if "evidence_cited" in s else f"{'—':>6}"
                print(f"{it['id']:<9}{it['type']:<14}{'答':>4}{ev_str}{'未评判':>8}{sec_col}")
    else:
        print(f"\n{'题':<9}{'类型':<14}{'作答':>4}{'证据':>6}{'引用对/有引用':>12}{'无引用':>6}{'要点':>6}{'秒':>6}")
        for it in items:
            s, r = scores[it["id"]], rows[it["id"]]
            lat_map = r.get("latency") if isinstance(r.get("latency"), dict) else {}
            has_sec = bool(lat_map) and not args.judge_only
            sec_col = f"{sum(lat_map.values()):>6.1f}" if has_sec else f"{'—':>6}"
            sec_err = f"{sum(lat_map.values()):>20.1f}" if has_sec else f"{'—':>20}"
            sec_jf = f"{sum(lat_map.values()):>14.1f}" if has_sec else f"{'—':>14}"
            if s.get("generation_error"):
                print(f"{it['id']:<9}{it['type']:<14}{'错!':>4}  生成失败，不计入{sec_err}")
            elif refuse_kind(it) == "none":
                print(f"{it['id']:<9}{it['type']:<14}{'拒' if s['refused'] else '答!':>4}{'':>6}{'':>12}{'':>6}{'':>6}{sec_col}")
            elif s["refused"]:
                print(f"{it['id']:<9}{it['type']:<14}{'拒!':>4}{'':>6}{'':>12}{'':>6}{'0':>6}{sec_col}")
            elif s.get("judge_failed"):
                print(f"{it['id']:<9}{it['type']:<14}{'答':>4}{s['evidence_cited']:>6.2f}  评判失败，不计入{sec_jf}")
            else:
                flag = "  编造缺失点!" if s.get("leaked") else ("  未说明缺失" if s.get("unstated") else "")
                print(f"{it['id']:<9}{it['type']:<14}{'答':>4}{s['evidence_cited']:>6.2f}"
                      f"{s['supported']:>7}/{s['claims']:<4}{s['uncited']:>6}{s['points']:>6.2f}{sec_col}{flag}")
    print()
    for k, v in summary.items():
        if not isinstance(v, dict):
            print(f"  {k:<20}{v if not isinstance(v, float) else round(v, 3)}")
    if summary.get("latency_note"):
        print(f"  延迟口径：{summary['latency_note']}")
    cost_title = "本次评判费用（历史生成费用另记在 summary.cost_generation；价格见 evals/pricing.json）：" if args.judge_only \
        else "费用（实际调用；价格见 evals/pricing.json）："
    print(f"\n{cost_title}\n" + cost.format_report(summary["cost"]))
    if isinstance(summary.get("model_usage_audit"), dict):
        print(cost.format_audit(summary["model_usage_audit"]))
    for r, v in (summary.get("cache_hits") or {}).items():
        n = v["hit"] + v["miss"]
        print(f"  {cost.ROLE_NAMES[r]}缓存命中 {v['hit']}/{n}" + (f"（{v['hit'] / n:.0%}）" if n else ""))
    note_tail = "（仅生成，未调用自动评判）" if no_judge else "（每句的评判理由在 rows.*.judge 里）"
    print(f"\n结果已写入 {runopts.display_rel(out, EVALS_DIR.parent)}{note_tail}")


if __name__ == "__main__":
    main()
