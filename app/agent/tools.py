"""Agent 只读工具层（docs/agent-workflow.md 第 4、6、7、10 节，S3）。

提供三个只读工具和请求校验，供后续 LangGraph 编排节点调用：
- validate_need：校验模型在 JSON 中提出的 need 列表（工具名、上下文编号、相邻学年、检索词、重复与数量上限）。
- search_more：包装现有 retrieve_more，换词补检索并与当前上下文去重。
- read_section：按上下文出处读取所在章节，长章节优先保留已命中核心块并向外补充相邻块。
- versions_for：包装 lookup_versions，把同族版本表压成 note，并将适用版本的对应段落补为新出处。

安全与边界：
- 模型只能引用当前上下文里的 1-based 来源编号，不能任意指定数据库 doc_id / section_id。
- 访问级别始终由 ToolCtx.include_private 决定，公开实例在 SQL 与元数据层双重隔离非公开文档。
- 工具内部异常一律捕获为 ToolResult(status="error")，不中断问答，错误信息不泄露文档原文。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Literal

import psycopg

from app.agent.run import AskOptions
from app.campuses import question_campus
from app.retrieval.bm25 import BM25Index
from app.retrieval.diversify import MAX_SECTION_CHARS, merge_sections
from app.retrieval.embed import Embedder
from app.retrieval.hits import Hit, fetch_hits
from app.retrieval.pipeline import _same, retrieve, retrieve_more
from app.retrieval.rewrite import Rewrite
from app.retrieval.versioning import _nearest_chunk, load_meta, lookup_versions, status_of

ToolName = Literal["search_more", "read_section", "lookup_versions", "stop"]
ToolStatus = Literal["ok", "no_new", "invalid", "duplicate", "error"]

VALID_TOOLS = frozenset({"search_more", "read_section", "lookup_versions", "stop"})
STOP_REASONS = frozenset({"out_of_scope", "not_in_documents"})
MAX_QUERY_CHARS = 80
MAX_TOOLS_PER_ROUND = 2
MAX_VERSION_HITS = 2

_YEAR_RE = re.compile(r"^(\d{4})-(\d{2})$")


def is_valid_academic_year(value: Any) -> bool:
    """学年必须符合 YYYY-YY 格式，且为相邻两年（如 2025-26、2099-00）。"""
    if not isinstance(value, str):
        return False
    m = _YEAR_RE.match(value.strip())
    if not m:
        return False
    y1, y2 = int(m.group(1)), int(m.group(2))
    return (y1 + 1) % 100 == y2


def _norm_query(q: str) -> str:
    return re.sub(r"\s+", " ", q).strip().lower()


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _safe_error(exc: Exception) -> str:
    """只返回异常类型名，不保留原始异常消息，避免在 error 或 trace 中泄露原文。"""
    return type(exc).__name__


@dataclass
class ToolCtx:
    """一次问答工具执行上下文，与 AskOptions 同源，三个只读工具共用。"""
    conn: psycopg.Connection
    index: BM25Index
    get_embedder: Callable[[], Embedder]
    model: str
    question: str
    rewrite: Rewrite
    context: list[Hit]
    include_private: bool = False
    has_vectors: bool = True
    versions: bool = False
    as_of: date | None = None

    @property
    def effective_as_of(self) -> date:
        return self.as_of or date.today()

    @classmethod
    def from_options(
        cls,
        conn: psycopg.Connection,
        index: BM25Index,
        get_embedder: Callable[[], Embedder],
        model: str,
        question: str,
        rewrite: Rewrite,
        context: list[Hit],
        opts: AskOptions,
    ) -> "ToolCtx":
        return cls(
            conn=conn,
            index=index,
            get_embedder=get_embedder,
            model=model,
            question=question,
            rewrite=rewrite,
            context=context,
            include_private=opts.include_private,
            has_vectors=opts.has_vectors,
            versions=opts.versions,
            as_of=opts.as_of,
        )


@dataclass
class Call:
    """经 validate_need 校验通过的工具调用或停止信号。"""
    tool: ToolName
    query: str | None = None
    source: int | None = None
    hit: Hit | None = None
    academic_year: str | None = None
    reason: str | None = None
    key: tuple[str, ...] = ()

    @property
    def is_stop(self) -> bool:
        return self.tool == "stop"

    def trace_args(self) -> dict[str, Any]:
        if self.tool == "search_more":
            return {"query": self.query}
        if self.tool == "read_section":
            return {"source": self.source, "section_id": self.hit.section_id if self.hit else ""}
        if self.tool == "lookup_versions":
            out: dict[str, Any] = {"source": self.source, "doc_id": self.hit.doc_id if self.hit else ""}
            if self.academic_year:
                out["academic_year"] = self.academic_year
            return out
        return {"reason": self.reason}


@dataclass
class ToolResult:
    """只读工具统一返回值：hits 为可引用新出处，note 为附加说明，info 供 trace 记账。"""
    hits: list[Hit] = field(default_factory=list)
    note: str = ""
    info: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    status: ToolStatus = "ok"
    needs_clarification: bool = False


def seed_used(rewrite: Rewrite | None = None) -> set[tuple[str, ...]]:
    """用首轮已检索过的查询词初始化 used 集合，避免 search_more 重复原查询词。"""
    used: set[tuple[str, ...]] = set()
    if rewrite is not None:
        for q in rewrite.queries:
            norm = _norm_query(q)
            if norm:
                used.add(("search_more", norm))
    return used


def validate_need(
    need: Any,
    context: list[Hit],
    used: set[tuple[str, ...]],
    *,
    fallback_queries: list[str] | None = None,
    max_calls: int = MAX_TOOLS_PER_ROUND,
) -> tuple[list[Call], list[dict[str, Any]]]:
    """校验模型提出的 need 列表，返回 (合法调用列表, 拒绝记录列表)。

    不原地修改调用方传入的 used；本轮内部的重复项会被自动拦截。
    stop 与工具调用严格区分：
    - 第一个合法项为 stop 时，直接返回 [stop]，忽略后续项；
    - 已有合法工具调用后再出现 stop，拒绝该 stop（避免同轮语义冲突）。
    """
    if need is None or need == []:
        return [], []
    if not isinstance(need, list):
        return [], [{"index": -1, "tool": None, "status": "invalid", "reason": "need_not_list"}]

    accepted: list[Call] = []
    rejected: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set(used)
    fallbacks = [q.strip() for q in (fallback_queries or []) if isinstance(q, str) and q.strip()]
    fb_idx = 0

    def reject(index: int, tool: Any, reason: str, status: ToolStatus = "invalid") -> None:
        rejected.append({"index": index, "tool": tool if isinstance(tool, str) else None,
                         "status": status, "reason": reason})

    for idx, item in enumerate(need):
        if not isinstance(item, dict):
            reject(idx, None, "item_not_dict")
            continue

        tool = item.get("tool")
        if not isinstance(tool, str) or tool not in VALID_TOOLS:
            reject(idx, tool, "unknown_tool")
            continue

        # 已接受 stop 时，后续所有请求一概忽略
        if accepted and accepted[0].is_stop:
            reject(idx, tool, "ignored_after_stop")
            continue

        if tool == "stop":
            reason = item.get("reason")
            if not isinstance(reason, str) or reason not in STOP_REASONS:
                reject(idx, tool, "invalid_stop_reason")
                continue
            if accepted:
                reject(idx, tool, "stop_mixed_with_tools")
                continue
            key = ("stop", reason)
            accepted.append(Call(tool="stop", reason=reason, key=key))
            seen.add(key)
            continue

        if len(accepted) >= max_calls:
            reject(idx, tool, "exceeded_round_limit")
            continue

        if tool == "search_more":
            raw_q = item.get("query")
            query: str | None = None
            if raw_q is None or (isinstance(raw_q, str) and not raw_q.strip()):
                # 没写 query 时按设计退回 missing_queries（跳过已用过或超长的项）
                while fb_idx < len(fallbacks):
                    cand = fallbacks[fb_idx]
                    fb_idx += 1
                    if len(cand) <= MAX_QUERY_CHARS and ("search_more", _norm_query(cand)) not in seen:
                        query = cand
                        break
                if query is None:
                    reject(idx, tool, "empty_query")
                    continue
            elif not isinstance(raw_q, str):
                reject(idx, tool, "invalid_query_type")
                continue
            else:
                query = raw_q.strip()
                if len(query) > MAX_QUERY_CHARS:
                    reject(idx, tool, "query_too_long")
                    continue

            key = ("search_more", _norm_query(query))
            if key in seen:
                reject(idx, tool, "duplicate_call", status="duplicate")
                continue
            seen.add(key)
            accepted.append(Call(tool="search_more", query=query, key=key))
            continue

        # read_section 与 lookup_versions 必须通过当前上下文 1-based source 编号指定
        src = item.get("source")
        if not _is_strict_int(src) or src < 1 or src > len(context):
            reject(idx, tool, "invalid_source")
            continue
        target_hit = context[src - 1]

        if tool == "read_section":
            sec_key = target_hit.section_id or (target_hit.chunk_ids[0] if target_hit.chunk_ids else "")
            if not sec_key:
                reject(idx, tool, "missing_section_id")
                continue
            key = ("read_section", sec_key)
            if key in seen:
                reject(idx, tool, "duplicate_call", status="duplicate")
                continue
            seen.add(key)
            accepted.append(Call(tool="read_section", source=src, hit=target_hit, key=key))
            continue

        if tool == "lookup_versions":
            raw_year = item.get("academic_year")
            ay: str | None = None
            if raw_year is not None and raw_year != "":
                if not is_valid_academic_year(raw_year):
                    reject(idx, tool, "invalid_academic_year")
                    continue
                ay = raw_year.strip()
            if not target_hit.doc_id:
                reject(idx, tool, "missing_doc_id")
                continue
            key = ("lookup_versions", target_hit.doc_id, ay or "")
            if key in seen:
                reject(idx, tool, "duplicate_call", status="duplicate")
                continue
            seen.add(key)
            accepted.append(Call(tool="lookup_versions", source=src, hit=target_hit, academic_year=ay, key=key))

    return accepted, rejected


# ---------- 三个只读工具 ----------

def _merge_search_hits(
    context: list[Hit],
    base_hits: list[Hit],
    query_hits: list[Hit],
    limit: int,
    reserve: int,
) -> tuple[list[Hit], int, int]:
    """合并原查询扩池候选与显式新词候选：先保原查询 (limit - reserve) 席，再给新词独有结果预留 reserve 席，不足互补。"""
    picked: list[Hit] = []
    from_base = 0
    from_query = 0

    def add(h: Hit, src: str) -> bool:
        nonlocal from_base, from_query
        if len(picked) < limit and not any(_same(h, x) for x in [*context, *picked]):
            picked.append(h)
            if src == "base":
                from_base += 1
            else:
                from_query += 1
            return True
        return False

    base_cap = max(0, limit - reserve)
    for h in base_hits:
        if len(picked) >= base_cap:
            break
        add(h, "base")

    q_added = 0
    for h in query_hits:
        if q_added >= reserve or len(picked) >= limit:
            break
        if add(h, "query"):
            q_added += 1

    # 任一方不足时由另一方补满至 limit
    for h in base_hits:
        add(h, "base")
    for h in query_hits:
        add(h, "query")
    return picked, from_base, from_query


def search_more(ctx: ToolCtx, queries: list[str], limit: int = 4, *, per_query: int = 3) -> ToolResult:
    """换检索词补检索：无新词时沿用 retrieve_more 原行为；显式指定新词时为新词独有结果预留名额。"""
    t0 = time.perf_counter()
    if not _is_strict_int(limit) or limit <= 0:
        return ToolResult(status="invalid", info={"tool": "search_more", "status": "invalid",
                                                  "reason": "invalid_limit", "added": 0, "ms": 0})
    if not isinstance(queries, list) or any(not isinstance(q, str) for q in queries):
        return ToolResult(status="invalid", info={"tool": "search_more", "status": "invalid",
                                                  "reason": "invalid_queries", "added": 0, "ms": 0})
    clean: list[str] = []
    seen_q: set[str] = set()
    for raw in queries:
        q = raw.strip()
        if not q:
            continue
        if len(q) > MAX_QUERY_CHARS:
            return ToolResult(status="invalid", info={"tool": "search_more", "status": "invalid",
                                                      "reason": "query_too_long", "added": 0, "ms": 0})
        nq = _norm_query(q)
        if nq not in seen_q:
            seen_q.add(nq)
            clean.append(q)

    try:
        base_hits = retrieve_more(
            ctx.conn, ctx.index, ctx.get_embedder, ctx.model,
            ctx.question, ctx.rewrite, [],
            ctx.include_private, ctx.has_vectors,
            exclude=ctx.context, limit=limit,
            versions=ctx.versions, as_of=ctx.as_of,
        )
        if not clean:
            # 无新增检索词：完全保留原有扩池行为
            hits = [h for h in base_hits if not any(_same(h, old) for old in ctx.context)]
            from_base, from_query = len(hits), 0
        else:
            query_hits: list[Hit] = []
            campus = question_campus(ctx.question)
            for eq in clean:
                query_hits.extend(
                    retrieve(
                        ctx.conn, ctx.index, ctx.get_embedder, ctx.model,
                        eq, per_query, "hybrid", False,
                        ctx.include_private, ctx.has_vectors,
                        rw=Rewrite(eq), versions=ctx.versions, as_of=ctx.as_of,
                        campus=campus,
                    ).hits
                )
            # 1 个新词预留 1 席，多词最多预留 limit // 2 席（limit=1 时给新词 1 席），不足由原查询补满
            reserve = min(len(clean), max(1, limit // 2))
            hits, from_base, from_query = _merge_search_hits(ctx.context, base_hits, query_hits, limit, reserve)

        ms = round((time.perf_counter() - t0) * 1000)
        status: ToolStatus = "ok" if hits else "no_new"
        return ToolResult(
            hits=hits,
            status=status,
            info={"tool": "search_more", "args": {"queries": clean, "limit": limit},
                  "status": status, "added": len(hits),
                  "from_base": from_base, "from_query": from_query, "ms": ms},
        )
    except Exception as exc:  # noqa: BLE001  工具异常不中断主流程
        ms = round((time.perf_counter() - t0) * 1000)
        err = _safe_error(exc)
        return ToolResult(
            status="error",
            error=err,
            info={"tool": "search_more", "args": {"queries": clean, "limit": limit},
                  "status": "error", "added": 0, "ms": ms, "error": err},
        )


def _prioritize_section_chunks(
    all_rows: list[tuple[str, int]],
    anchor_cids: list[str],
) -> list[tuple[str, float]]:
    """长章节排序策略：先保已命中的核心块（按原顺序），再按到最近核心块的 seq 距离由近及远补相邻块。

    同距离时优先后续块（条件、例外常写在条款之后），再取前序块。
    返回的 (chunk_id, synthetic_score) 直接交给 fetch_hits + merge_sections 按分数装入上限再按 seq 拼接。
    """
    seq_by_cid = {cid: seq for cid, seq in all_rows}
    anchor_set = [cid for cid in anchor_cids if cid in seq_by_cid]
    anchor_seqs = [seq_by_cid[cid] for cid in anchor_set]

    ordered: list[str] = list(dict.fromkeys(anchor_set))
    rest = [(cid, seq) for cid, seq in all_rows if cid not in ordered]
    if anchor_seqs:
        def dist_key(item: tuple[str, int]) -> tuple[int, int, int]:
            _, seq = item
            best = min(anchor_seqs, key=lambda a: (abs(seq - a), 0 if seq > a else 1))
            return (abs(seq - best), 0 if seq > best else 1, seq)
        rest.sort(key=dist_key)
    ordered.extend(cid for cid, _ in rest)

    total = len(ordered)
    return [(cid, float(total - i)) for i, cid in enumerate(ordered)]


def read_section(ctx: ToolCtx, hit: Hit, *, max_chars: int = MAX_SECTION_CHARS) -> ToolResult:
    """按上下文出处读取其所在整节（不跨节、不读上级节）；长章节保留核心块并补充相邻块。"""
    t0 = time.perf_counter()
    if not isinstance(hit, Hit) or (not hit.section_id and not hit.chunk_ids and not hit.chunk_id):
        return ToolResult(status="invalid", info={"tool": "read_section", "status": "invalid",
                                                  "reason": "invalid_hit", "added": 0, "ms": 0})
    if not _is_strict_int(max_chars) or max_chars <= 0:
        return ToolResult(status="invalid", info={"tool": "read_section", "status": "invalid",
                                                  "reason": "invalid_max_chars", "added": 0, "ms": 0})

    try:
        section_id = hit.section_id
        access_sql = "" if ctx.include_private else " AND v.access = 'public'"
        if not section_id:
            probe_cid = hit.chunk_ids[0] if hit.chunk_ids else hit.chunk_id
            row = ctx.conn.execute(
                f"""SELECT c.section_id
                    FROM chunk c
                    JOIN section s ON s.section_id = c.section_id
                    JOIN document_version v ON v.doc_id = s.doc_id
                    WHERE c.chunk_id = %s{access_sql}""",
                (probe_cid,),
            ).fetchone()
            section_id = row[0] if row else ""

        if not section_id:
            ms = round((time.perf_counter() - t0) * 1000)
            return ToolResult(
                status="no_new",
                info={"tool": "read_section", "args": {"section_id": ""},
                      "status": "no_new", "reason": "section_not_found", "added": 0, "ms": ms},
            )

        rows = ctx.conn.execute(
            f"""SELECT c.chunk_id, c.seq
                FROM chunk c
                JOIN section s ON s.section_id = c.section_id
                JOIN document_version v ON v.doc_id = s.doc_id
                WHERE c.section_id = %s{access_sql}
                ORDER BY c.seq, c.chunk_id""",
            (section_id,),
        ).fetchall()

        if not rows:
            ms = round((time.perf_counter() - t0) * 1000)
            return ToolResult(
                status="no_new",
                info={"tool": "read_section", "args": {"section_id": section_id},
                      "status": "no_new", "reason": "section_not_found", "added": 0, "ms": ms},
            )

        # 当前上下文里该节已经包含的块
        anchor_cids = list(dict.fromkeys([*(hit.chunk_ids or []), *([hit.chunk_id] if hit.chunk_id else [])]))
        existing_cids = set(anchor_cids)
        for h in ctx.context:
            if h.section_id == section_id:
                existing_cids.update(h.chunk_ids or ([h.chunk_id] if h.chunk_id else []))

        all_cids = [cid for cid, _ in rows]
        if all(cid in existing_cids for cid in all_cids):
            ms = round((time.perf_counter() - t0) * 1000)
            return ToolResult(
                status="no_new",
                info={"tool": "read_section", "args": {"section_id": section_id},
                      "status": "no_new", "reason": "already_complete",
                      "added": 0, "total_chunks": len(all_cids), "ms": ms},
            )

        prioritized = _prioritize_section_chunks(rows, anchor_cids)
        fetched = fetch_hits(ctx.conn, prioritized, ctx.include_private, campus=question_campus(ctx.question))
        if not fetched:
            ms = round((time.perf_counter() - t0) * 1000)
            return ToolResult(
                status="no_new",
                info={"tool": "read_section", "args": {"section_id": section_id},
                      "status": "no_new", "reason": "section_not_found", "added": 0, "ms": ms},
            )

        merged_list = merge_sections(fetched, max_chars=max_chars)
        merged = merged_list[0]
        added_chunks = [cid for cid in merged.chunk_ids if cid not in existing_cids]
        if not added_chunks:
            ms = round((time.perf_counter() - t0) * 1000)
            return ToolResult(
                status="no_new",
                info={"tool": "read_section", "args": {"section_id": section_id},
                      "status": "no_new", "reason": "max_chars_full",
                      "added": 0, "total_chunks": len(all_cids), "ms": ms},
            )

        # 保留原出处的得分、版本标注和 also_in，避免扩展正文后丢失版本提醒
        merged.score = hit.score
        merged.also_in = list(hit.also_in)
        merged.version_code = hit.version_code
        merged.version_note = hit.version_note
        merged.added_by_version = hit.added_by_version

        ms = round((time.perf_counter() - t0) * 1000)
        return ToolResult(
            hits=[merged],
            status="ok",
            info={
                "tool": "read_section",
                "args": {"section_id": section_id},
                "status": "ok",
                "added": 1,
                "added_chunks": len(added_chunks),
                "total_chunks": len(all_cids),
                "truncated": len(merged.chunk_ids) < len(all_cids),
                "ms": ms,
            },
        )
    except Exception as exc:  # noqa: BLE001
        ms = round((time.perf_counter() - t0) * 1000)
        err = _safe_error(exc)
        return ToolResult(
            status="error",
            error=err,
            info={"tool": "read_section", "args": {"section_id": hit.section_id},
                  "status": "error", "added": 0, "ms": ms, "error": err},
        )


def _format_version_note(data: dict[str, Any]) -> str:
    """把 lookup_versions 返回的结构化版本表压缩成一段给模型看的附加说明（不是可引用出处）。"""
    title = data.get("family_title") or data.get("family_id") or ""
    as_of = data.get("as_of") or ""
    ay = data.get("academic_year") or ""
    applicable = data.get("applicable") or []
    lines = [f"【同族版本核查】文档族：{title}（基准日 {as_of}，目标学年 {ay}）"]
    for v in data.get("versions", []):
        parts = [v["doc_id"]]
        if v.get("lang"):
            parts.append(v["lang"])
        if v.get("academic_year"):
            parts.append(f"{v['academic_year']} 学年")
        if v.get("issued_on"):
            parts.append(f"发布 {v['issued_on']}")
        if v.get("effective_from") or v.get("effective_to"):
            parts.append(f"生效 {v.get('effective_from') or '…'}~{v.get('effective_to') or '…'}")
        parts.append(f"状态：{v.get('status', 'unknown')}")
        if v.get("note"):
            parts.append(v["note"])
        lines.append("- " + "｜".join(parts))
    if applicable:
        lines.append("适用版本：" + "、".join(applicable))
    else:
        lines.append(f"适用版本：无（截至 {as_of} 资料中未找到适用于 {ay} 学年的版本）")
    if data.get("needs_clarification"):
        lines.append("提示：同一文档族存在多个并行有效批次，需分别说明并请用户确认所属学年或批次。")
    return "\n".join(lines)


def versions_for(ctx: ToolCtx, hit: Hit, academic_year: str | None = None) -> ToolResult:
    """查出处所在文档族的各版本状态与适用版本；版本说明放 note，适用版本的新段落放 hits。"""
    t0 = time.perf_counter()
    if not isinstance(hit, Hit) or not hit.doc_id:
        return ToolResult(status="invalid", info={"tool": "lookup_versions", "status": "invalid",
                                                  "reason": "invalid_hit", "added": 0, "ms": 0})
    ay: str | None = None
    if academic_year is not None and academic_year != "":
        if not is_valid_academic_year(academic_year):
            return ToolResult(status="invalid", info={"tool": "lookup_versions", "status": "invalid",
                                                      "reason": "invalid_academic_year", "added": 0, "ms": 0})
        ay = academic_year.strip()

    as_of = ctx.effective_as_of
    try:
        data = lookup_versions(
            ctx.conn, doc_id=hit.doc_id, as_of=as_of,
            academic_year=ay, include_private=ctx.include_private,
        )
        if not data.get("found"):
            ms = round((time.perf_counter() - t0) * 1000)
            return ToolResult(
                hits=[],
                note="",
                status="no_new",
                info={"tool": "lookup_versions", "args": {"doc_id": hit.doc_id, "academic_year": ay},
                      "status": "no_new", "found": False, "added": 0, "ms": ms},
            )

        note = _format_version_note(data)
        needs_clar = bool(data.get("needs_clarification"))
        applicable: list[str] = list(data.get("applicable") or [])

        # 从适用版本中取对应段落（复用 _nearest_chunk，按块和节去重，不重复已有段落）
        new_hits: list[Hit] = []
        if applicable and ctx.has_vectors:
            like_cid = hit.chunk_ids[0] if hit.chunk_ids else hit.chunk_id
            if like_cid:
                meta = load_meta(ctx.conn, ctx.include_private)
                existing_chunks = {c for h in ctx.context for c in (h.chunk_ids or ([h.chunk_id] if h.chunk_id else []))}
                existing_sections = {h.section_id for h in ctx.context if h.section_id}
                skip_tr: set[str] = set()
                ordered_applicable = sorted(
                    (d for d in applicable if d in meta),
                    key=lambda d: (meta[d].lang != hit.lang, d),
                )

                for target_doc in ordered_applicable:
                    if len(new_hits) >= MAX_VERSION_HITS:
                        break
                    if target_doc == hit.doc_id or target_doc in skip_tr:
                        continue
                    cid = _nearest_chunk(ctx.conn, target_doc, like_cid, ctx.model)
                    if cid is None or cid in existing_chunks:
                        continue
                    got = fetch_hits(ctx.conn, [(cid, hit.score)], ctx.include_private, campus=question_campus(ctx.question))
                    if not got:
                        continue
                    g = got[0]
                    if g.section_id and g.section_id in existing_sections:
                        continue
                    st = status_of(meta[target_doc], meta, as_of, ay)
                    g.version_code = st.code
                    g.version_note = st.note
                    g.added_by_version = True
                    new_hits.append(g)
                    existing_chunks.add(cid)
                    if g.section_id:
                        existing_sections.add(g.section_id)
                    if meta[target_doc].translation_of:
                        skip_tr.add(meta[target_doc].translation_of)

        ms = round((time.perf_counter() - t0) * 1000)
        return ToolResult(
            hits=new_hits,
            note=note,
            status="ok",
            needs_clarification=needs_clar,
            info={
                "tool": "lookup_versions",
                "args": {"doc_id": hit.doc_id, "academic_year": ay, "as_of": as_of.isoformat()},
                "status": "ok",
                "found": True,
                "family_id": data.get("family_id"),
                "version_count": len(data.get("versions") or []),
                "applicable": applicable,
                "needs_clarification": needs_clar,
                "added": len(new_hits),
                "has_note": bool(note),
                "ms": ms,
            },
        )
    except Exception as exc:  # noqa: BLE001
        ms = round((time.perf_counter() - t0) * 1000)
        err = _safe_error(exc)
        return ToolResult(
            status="error",
            error=err,
            info={"tool": "lookup_versions", "args": {"doc_id": hit.doc_id, "academic_year": ay},
                  "status": "error", "added": 0, "ms": ms, "error": err},
        )


def execute_call(ctx: ToolCtx, call: Call, *, search_limit: int = 4) -> ToolResult:
    """按校验后的 Call 分发执行对应只读工具，便于后续 LangGraph 节点统一调用。"""
    if call.tool == "stop":
        return ToolResult(
            status="ok",
            info={"tool": "stop", "args": {"reason": call.reason}, "status": "ok", "added": 0, "ms": 0},
        )
    if call.tool == "search_more":
        queries = [call.query] if call.query else []
        return search_more(ctx, queries, limit=search_limit)
    if call.tool == "read_section":
        if call.hit is None:
            return ToolResult(status="invalid", info={"tool": "read_section", "status": "invalid",
                                                      "reason": "missing_hit", "added": 0, "ms": 0})
        return read_section(ctx, call.hit)
    if call.tool == "lookup_versions":
        if call.hit is None:
            return ToolResult(status="invalid", info={"tool": "lookup_versions", "status": "invalid",
                                                      "reason": "missing_hit", "added": 0, "ms": 0})
        return versions_for(ctx, call.hit, call.academic_year)
    return ToolResult(status="invalid", info={"tool": str(call.tool), "status": "invalid",
                                              "reason": "unknown_tool", "added": 0, "ms": 0})
