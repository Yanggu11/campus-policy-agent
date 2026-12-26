"""共用问答入口（docs/agent-workflow.md 第 10 节 S1）：检索 → 生成 + Verifier。

/ask（app/main.py）和评测（evals/run_answer.py）都调 answer_question，原来两边各自拼"检索 + 补检索 + answer_verified"，
参数一处改了另一处容易忘。这一步只搬代码、不改行为：首轮证据、检索配置、补检索、Verifier 开关和计时方式都和原来一样。
以后接 LangGraph（S2）时在这里按 engine 分流，调用方不用改。
"""
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Literal

import psycopg

from app.agent.single_turn import (
    SINGLE_TURN_CANDIDATES,
    SINGLE_TURN_DEFAULT_AS_OF,
    SINGLE_TURN_ENGINE,
    SINGLE_TURN_K,
    SINGLE_TURN_VERSION_RULES,
    DirectConfigError,
    DirectUnavailableError,
    SingleTurnConfig,
    answer_direct,
    direct_single_turn_config,
    graph_single_turn_config,
)
from app.answer import Answer, answer_verified
from app.config import settings
from app.llm import collect
from app.retrieval.bm25 import BM25Index
from app.retrieval.embed import Embedder
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Mode, retrieve, retrieve_more
from app.retrieval.rewrite import Rewrite

Engine = Literal["direct", "legacy", "graph", "agent"]
ENGINES = ("direct", "legacy", "graph", "agent")


@dataclass
class AskOptions:
    """一次问答的配置。不传的项和 /ask 一样读 settings（from_settings）。"""
    k: int
    include_private: bool
    has_vectors: bool
    mode: Mode = "hybrid"
    use_rewrite: bool = True
    dedupe: bool = True                      # False 只给消融实验用（见 pipeline.retrieve）
    versions: bool = False                   # 版本规则（VERSION_RULES）
    as_of: date | None = None                # None：检索里按今天
    v1: bool = True
    v23: bool = True
    retry: str = "all"
    short_retry: bool = True
    engine: Engine = "graph"                 # graph（默认，S2 基线图 G1）/ legacy（独立原流程回滚）/ agent（S4 工具选择图 G2）
    condition_align: bool = False            # 放在末尾以保持所有历史位置参数调用兼容
    function_calling: bool = False           # T13：在 agent 路径按需启用标准 Function Calling（默认关闭）

    @classmethod
    def from_settings(cls, *, include_private: bool | None = None, has_vectors: bool = True,
                      k: int | None = None, **overrides) -> "AskOptions":
        """overrides 里值为 None 的项也读配置：评测脚本的开关默认是 None，表示"和 /ask 一样"。
        当解析后的 engine 为 direct 时，使用共用单轮配置（版本规则、条件核验、标准工具调用独立于全局设置，
        显式传入冲突参数直接报错）。"""
        eff_engine = overrides.get("engine") or settings.agent_engine
        if eff_engine == "direct":
            cfg = direct_single_turn_config(
                k=k,
                include_private=include_private,
                as_of=overrides.get("as_of"),
                versions=overrides.get("versions"),
                mode=overrides.get("mode"),
                use_rewrite=overrides.get("use_rewrite"),
                dedupe=overrides.get("dedupe"),
                v1=overrides.get("v1"),
                v23=overrides.get("v23"),
                condition_align=overrides.get("condition_align"),
                function_calling=overrides.get("function_calling"),
            )
            return cls(
                k=cfg.k,
                include_private=cfg.include_private,
                has_vectors=has_vectors,
                mode="vector",
                use_rewrite=False,
                dedupe=False,
                versions=cfg.version_rules,
                as_of=cfg.as_of,
                v1=False,
                v23=False,
                retry="none",
                short_retry=False,
                engine="direct",
                condition_align=False,
                function_calling=False,
            )
        base = dict(k=k or settings.answer_k,
                    include_private=settings.include_private if include_private is None else include_private,
                    has_vectors=has_vectors, versions=settings.version_rules,
                    v1=settings.verify_v1, v23=settings.verify_v23,
                    condition_align=settings.verify_condition_align,
                    function_calling=settings.agent_function_calling,
                    retry=settings.verify_retry,
                    short_retry=settings.verify_short_retry, engine=settings.agent_engine)
        base.update({key: v for key, v in overrides.items() if v is not None})
        return cls(**base)


@dataclass
class Prepared:
    """检索与改写阶段的输出（T08-M1 拆分入口）：供单轮 answer_prepared 与多轮 C1 共用。"""
    question: str
    rewrite: Rewrite
    hits: list[Hit]
    mode: Mode
    timing_retrieve: float
    rw_calls: list[dict] = field(default_factory=list)
    started: float = 0.0


@dataclass
class AskResult:
    answer: Answer
    rewrite: Rewrite                         # 实际拿去检索的几种说法
    hits: list[Hit]                          # 首轮前 k 条：检索指标只看这一层（补检索的不算）
    mode: Mode                               # 实际用的检索方式（没有向量时退回 bm25）
    timing: dict[str, float] = field(default_factory=dict)   # 秒，未取整：retrieve（rw 没传时含改写）、generate
    as_of: date | None = None                # 本次问答实际生效的基准日期


def rewrite_budget_calls(rw_calls: list[dict], use_rewrite: bool, rw: Rewrite) -> int:
    """统一折算改写阶段计入每题调用预算的次数（/ask 与评测共用）。

    - 现场实际发起过改写调用（成功、失败回退或命中本地 CallCache）：按 collect 记录数计，绝不重复叠加；
    - 未发起现场调用（命中盘缓存或进程内 lru_cache）：开启改写且来自大模型（或失败标记）折算 1 次模拟预算，
      使离线缓存评测与线上 /ask 预算口径一致；未开改写或无密钥记 0。
    - 真实付费统计仍看 usage_rewrite 中非 cached 条目，不受模拟折算影响。
    """
    if rw_calls:
        return len(rw_calls)
    return 1 if (use_rewrite and rw.source in ("llm", "none(llm 失败)")) else 0


def prepare_question(conn: psycopg.Connection, index: BM25Index, get_embedder: Callable[[], Embedder], model: str,
                     q: str, opts: AskOptions, rw: Rewrite | None = None, *,
                     started: float | None = None, clock: Callable[[], float] | None = None,
                     on_event: Callable[[dict], None] | None = None) -> Prepared:
    """第一阶段：查询改写与首轮混合检索（不生成回答）。"""
    if opts.engine == "direct":
        raise DirectConfigError("单轮 direct 模式绕过 prepare_question 与 BM25，请调用 answer_direct")
    if opts.engine not in ENGINES:
        raise ValueError(f"未知的编排引擎：{opts.engine}")
    _clock = time.perf_counter if clock is None else clock
    t0 = _clock()
    budget_started = t0 if started is None else started
    if on_event is not None:
        on_event({"stage": "retrieve", "status": "start", "engine": opts.engine})
    with collect() as rw_calls:
        res = retrieve(conn, index, get_embedder, model, q, opts.k, opts.mode, opts.use_rewrite, opts.include_private,
                       opts.has_vectors, rw=rw, dedupe=opts.dedupe, versions=opts.versions, as_of=opts.as_of)
    t1 = _clock()
    if on_event is not None:
        on_event({
            "stage": "retrieve",
            "status": "done",
            "engine": opts.engine,
            "mode": res.mode,
            "rewrite_source": res.rewrite.source,
            "hits": len(res.hits),
            "ms": round((t1 - t0) * 1000),
        })
    return Prepared(
        question=q,
        rewrite=res.rewrite,
        hits=res.hits,
        mode=res.mode,
        timing_retrieve=t1 - t0,
        rw_calls=list(rw_calls),
        started=budget_started,
    )


def answer_prepared(conn: psycopg.Connection, index: BM25Index, get_embedder: Callable[[], Embedder], model: str,
                    prepared: Prepared, opts: AskOptions, *,
                    question: str | None = None, hits: list[Hit] | None = None,
                    extra_note: str | Callable[[list[Hit]], str] = "",
                    prior_llm_calls: int | None = None, clock: Callable[[], float] | None = None,
                    on_event: Callable[[dict], None] | None = None) -> AskResult:
    """第二阶段：基于 prepare_question 的检索结果调用指定编排引擎生成并核查回答。"""
    if opts.engine == "direct":
        raise DirectConfigError("单轮 direct 模式绕过 answer_prepared，请调用 answer_direct")
    if opts.engine not in ENGINES:
        raise ValueError(f"未知的编排引擎：{opts.engine}")
    _clock = time.perf_counter if clock is None else clock
    q_ans = prepared.question if question is None else question
    use_hits = prepared.hits if hits is None else hits
    t1 = _clock()

    def more(queries: list[str], limit: int) -> list[Hit]:
        return retrieve_more(conn, index, get_embedder, model, prepared.question, prepared.rewrite, queries,
                             opts.include_private, opts.has_vectors, exclude=use_hits, limit=limit,
                             versions=opts.versions, as_of=opts.as_of)

    ev_kw = {"on_event": on_event} if on_event is not None else {}
    note_kw = {"extra_note": extra_note} if extra_note else {}
    cond_kw = {"condition_align": opts.condition_align} if opts.condition_align else {}
    if opts.engine == "graph":
        from app.agent.graph import answer_graph
        ans = answer_graph(
            q_ans, use_hits, more,
            v1=opts.v1, v23=opts.v23, retry=opts.retry, short_retry=opts.short_retry,
            **cond_kw,
            **note_kw,
            **ev_kw,
        )
    elif opts.engine == "agent":
        from app.agent.graph import answer_agent
        from app.agent.tools import ToolCtx
        # 外层已传入改写调用数时只累加本函数内新增调用（避免重复扣费）；否则统一按 rewrite_budget_calls 折算
        init_calls = (
            max(0, prior_llm_calls) + len(prepared.rw_calls)
            if prior_llm_calls is not None
            else rewrite_budget_calls(prepared.rw_calls, opts.use_rewrite, prepared.rewrite)
        )
        tool_ctx = ToolCtx.from_options(conn, index, get_embedder, model, q_ans, prepared.rewrite, use_hits, opts)
        ans = answer_agent(
            q_ans, use_hits, tool_ctx, more,
            v1=opts.v1, v23=opts.v23, retry=opts.retry, short_retry=opts.short_retry,
            **cond_kw,
            function_calling=opts.function_calling,
            initial_llm_calls=init_calls, started=prepared.started, clock=_clock,
            **ev_kw,
        )
    else:
        ans = answer_verified(
            q_ans, use_hits, more,
            v1=opts.v1, v23=opts.v23, retry=opts.retry, short_retry=opts.short_retry,
            **cond_kw,
            **ev_kw,
        )
    t2 = _clock()
    return AskResult(ans, prepared.rewrite, use_hits, prepared.mode,
                     {"retrieve": prepared.timing_retrieve, "generate": t2 - t1}, as_of=opts.as_of)


def answer_question(conn: psycopg.Connection, index: BM25Index | None, get_embedder: Callable[[], Embedder], model: str,
                    q: str, opts: AskOptions, rw: Rewrite | None = None, *,
                    prior_llm_calls: int | None = None, started: float | None = None,
                    clock: Callable[[], float] | None = None,
                    on_event: Callable[[dict], None] | None = None) -> AskResult:
    """rw：评测传入存盘的改写结果，保证各组检索一致；/ask 不传，检索时现场改写（计入 retrieve 耗时）。
    prior_llm_calls / started：由评测等外层入口传入已消耗的改写调用数和起点时刻，避免漏算或重复扣费。
    on_event：可选阶段进度回调（S6 SSE 用），只推送脱敏后的阶段元数据，不改变问答逻辑与返回值。"""
    if opts.engine == "direct":
        if rw is not None:
            raise DirectConfigError("单轮 direct 模式不使用查询改写结果（rw 必须为 None）")
        cfg = direct_single_turn_config(
            k=opts.k,
            include_private=opts.include_private,
            as_of=opts.as_of,
            versions=opts.versions,
            embedding_model=model,
            mode=opts.mode,
            use_rewrite=opts.use_rewrite,
            dedupe=opts.dedupe,
            v1=opts.v1,
            v23=opts.v23,
            condition_align=opts.condition_align,
            function_calling=opts.function_calling,
        )
        return answer_direct(
            conn, get_embedder, model, q, cfg,
            has_vectors=opts.has_vectors, clock=clock, on_event=on_event,
        )
    prepared = prepare_question(
        conn, index, get_embedder, model, q, opts, rw=rw,
        started=started, clock=clock, on_event=on_event,
    )
    return answer_prepared(
        conn, index, get_embedder, model, prepared, opts,
        prior_llm_calls=prior_llm_calls, clock=clock, on_event=on_event,
    )
