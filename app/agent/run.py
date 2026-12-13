"""共用问答入口（docs/agent-workflow.md 第 10 节 S1）：检索 → 生成 + Verifier。

/ask（app/main.py）和评测（evals/run_answer.py）都调 answer_question，原来两边各自拼"检索 + 补检索 + answer_verified"，
参数一处改了另一处容易忘。这一步只搬代码、不改行为：首轮证据、检索配置、补检索、Verifier 开关和计时方式都和原来一样。
以后接 LangGraph（S2）时在这里按 engine 分流，调用方不用改。
"""
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import psycopg

from app.answer import Answer, answer_verified
from app.config import settings
from app.retrieval.bm25 import BM25Index
from app.retrieval.embed import Embedder
from app.retrieval.hits import Hit
from app.retrieval.pipeline import Mode, retrieve, retrieve_more
from app.retrieval.rewrite import Rewrite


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

    @classmethod
    def from_settings(cls, *, include_private: bool | None = None, has_vectors: bool = True,
                      k: int | None = None, **overrides) -> "AskOptions":
        """overrides 里值为 None 的项也读配置：评测脚本的开关默认是 None，表示"和 /ask 一样"。"""
        base = dict(k=k or settings.answer_k,
                    include_private=settings.include_private if include_private is None else include_private,
                    has_vectors=has_vectors, versions=settings.version_rules,
                    v1=settings.verify_v1, v23=settings.verify_v23, retry=settings.verify_retry,
                    short_retry=settings.verify_short_retry)
        base.update({key: v for key, v in overrides.items() if v is not None})
        return cls(**base)


@dataclass
class AskResult:
    answer: Answer
    rewrite: Rewrite                         # 实际拿去检索的几种说法
    hits: list[Hit]                          # 首轮前 k 条：检索指标只看这一层（补检索的不算）
    mode: Mode                               # 实际用的检索方式（没有向量时退回 bm25）
    timing: dict[str, float] = field(default_factory=dict)   # 秒，未取整：retrieve（rw 没传时含改写）、generate


def answer_question(conn: psycopg.Connection, index: BM25Index, get_embedder: Callable[[], Embedder], model: str,
                    q: str, opts: AskOptions, rw: Rewrite | None = None) -> AskResult:
    """rw：评测传入存盘的改写结果，保证各组检索一致；/ask 不传，检索时现场改写（计入 retrieve 耗时）。"""
    t0 = time.perf_counter()
    res = retrieve(conn, index, get_embedder, model, q, opts.k, opts.mode, opts.use_rewrite, opts.include_private,
                   opts.has_vectors, rw=rw, dedupe=opts.dedupe, versions=opts.versions, as_of=opts.as_of)
    t1 = time.perf_counter()

    def more(queries: list[str], limit: int) -> list[Hit]:
        return retrieve_more(conn, index, get_embedder, model, q, res.rewrite, queries, opts.include_private,
                             opts.has_vectors, exclude=res.hits, limit=limit, versions=opts.versions, as_of=opts.as_of)

    ans = answer_verified(q, res.hits, more, v1=opts.v1, v23=opts.v23, retry=opts.retry, short_retry=opts.short_retry)
    t2 = time.perf_counter()
    return AskResult(ans, res.rewrite, res.hits, res.mode, {"retrieve": t1 - t0, "generate": t2 - t1})
