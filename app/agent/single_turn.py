"""T16 共用单轮配置与纯向量直答执行函数（docs/decisions/014-single-turn.md）。

网页同步接口（/ask）、流式接口（/ask/stream）与正式评测（evals/run_answer.py）共同读取本模块的配置并调用
同一个执行入口：
- A（engine="direct"）：原问只编码一次 → vector_search(36) → fetch_hits（公开权限与校区过滤）→ 原序取前 6
  （可选受控版本后处理，正式值关闭、不向网页开放）→ generate(SYSTEM, sufficiency=False, max_format_retries=1)。
  不调用改写、BM25、表格额外召回、融合、通用去重、graph 补查、条件核验、V2/V3 核验重写或标准工具调用，
  并显式绕过本地调用缓存。
- C（engine="graph"）：固定沿用 E48 对照配置（混合检索 + graph，关闭版本规则、条件核验与标准工具调用），
  由本模块提供统一的配置对象，保证三入口一致且不污染全局 settings。
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Callable, Literal
from urllib.parse import urlparse

import psycopg

from app.answer import SYSTEM, SYSTEM_V1, SYSTEM_V1_SHORT, generate
from app.campuses import question_campus
from app.config import settings
from app.llm import bypass_cache, collect, has_key, role_config
from app.retrieval.embed import Embedder
from app.retrieval.hits import Hit, fetch_hits
from app.retrieval.rewrite import PROMPT as REWRITE_PROMPT, Rewrite
from app.retrieval.vector import vector_search
from app.retrieval.versioning import apply_versions

if TYPE_CHECKING:
    from app.agent.run import AskResult

SINGLE_TURN_ENGINE = "direct"
SINGLE_TURN_K = 6
SINGLE_TURN_CANDIDATES = 36
SINGLE_TURN_DEFAULT_AS_OF = date(2026, 12, 11)
SINGLE_TURN_VERSION_RULES = False
SINGLE_TURN_MAX_FORMAT_RETRIES = 1

FORMAL_EMBEDDING_MODEL = "BAAI/bge-m3"
FORMAL_ANSWER_PROVIDER = "deepseek"
FORMAL_ANSWER_HOST = "api.deepseek.com"
FORMAL_ANSWER_MODEL = "deepseek-flash"
FORMAL_ANSWER_THINKING = "default"
FORMAL_ANSWER_MAX_TOKENS = 3000

# 来自 docs/release-signoff.md 的提示词 SHA256 前缀（运行时动态计算当前提示词摘要并比对，绝不硬编码通过）
SIGNED_DIRECT_SYSTEM_SHA256_PREFIX = "86c3b5950c56"
SIGNED_GRAPH_SYSTEM_V1_SHA256_PREFIX = "41494af14b9b"
SIGNED_GRAPH_SYSTEM_SHORT_SHA256_PREFIX = "6a0c0d0164da"
SIGNED_REWRITE_PROMPT_SHA256_PREFIX = "0fccef2611a7"

INDEX_DIGEST_FORMAT = "single_turn_index_v2"

_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{12,64}$")


class DirectConfigError(ValueError):
    """单轮直答配置冲突或不满足签字约束（如 k != 6、开启禁用分支、严格模式下模型/提示词不符）。"""


class DirectUnavailableError(RuntimeError):
    """单轮纯向量执行前提不满足（缺少可用向量、向量模型不符或索引摘要不符），绝不静默回退 BM25 或 graph。"""


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SingleTurnConfig:
    """网页与正式评测共用的单轮配置（A = direct，C = graph）。"""

    path: Literal["A", "C"] = "A"
    engine: Literal["direct", "graph"] = "direct"
    k: int = SINGLE_TURN_K
    candidates: int = SINGLE_TURN_CANDIDATES
    include_private: bool = False
    version_rules: bool = SINGLE_TURN_VERSION_RULES
    condition_align: bool = False
    function_calling: bool = False
    as_of: date = SINGLE_TURN_DEFAULT_AS_OF
    as_of_explicit: bool = False
    embedding_model: str = FORMAL_EMBEDDING_MODEL
    max_format_retries: int = SINGLE_TURN_MAX_FORMAT_RETRIES
    local_answer_cache: bool = False
    expected_index_digest: str = ""
    strict_profile: bool = False

    def summary(self) -> dict:
        """可安全写入日志与评测结果的脱敏配置摘要（不含密钥与本地路径）。"""
        return {
            "path": self.path,
            "engine": self.engine,
            "k": self.k,
            "candidates": self.candidates,
            "include_private": self.include_private,
            "version_rules": self.version_rules,
            "condition_align": self.condition_align,
            "function_calling": self.function_calling,
            "as_of": self.as_of.isoformat(),
            "as_of_source": "explicit" if self.as_of_explicit else "default",
            "default_as_of": SINGLE_TURN_DEFAULT_AS_OF.isoformat(),
            "embedding_model": self.embedding_model,
            "max_format_retries": self.max_format_retries,
            "local_answer_cache": self.local_answer_cache,
            "system_sha256": prompt_sha256(SYSTEM if self.engine == "direct" else SYSTEM_V1)[:12],
            "index_digest_format": INDEX_DIGEST_FORMAT,
            "expected_index_digest": self.expected_index_digest[:12] if self.expected_index_digest else None,
        }


def direct_single_turn_config(
    *,
    k: int | None = None,
    candidates: int = SINGLE_TURN_CANDIDATES,
    include_private: bool | None = None,
    as_of: date | None = None,
    versions: bool | None = None,
    embedding_model: str | None = None,
    expected_index_digest: str | None = None,
    strict_profile: bool | None = None,
    max_format_retries: int = SINGLE_TURN_MAX_FORMAT_RETRIES,
    mode: str | None = None,
    use_rewrite: bool | None = None,
    dedupe: bool | None = None,
    v1: bool | None = None,
    v23: bool | None = None,
    condition_align: bool | None = None,
    function_calling: bool | None = None,
    local_answer_cache: bool | None = None,
) -> SingleTurnConfig:
    """构造单轮 A（engine="direct"）共用配置；显式传入冲突参数立即报错。

    - versions 独立于全局 settings.version_rules：未显式传入时固定为 SINGLE_TURN_VERSION_RULES (False)。
    - as_of 显式值优先，未传入时固定为 SINGLE_TURN_DEFAULT_AS_OF (2026-12-11)。
    - k 必须为 6，非 6 时抛 DirectConfigError。
    """
    eff_k = SINGLE_TURN_K if k is None else int(k)
    if eff_k != SINGLE_TURN_K:
        raise DirectConfigError(f"单轮 direct（A）模式要求 k={SINGLE_TURN_K}，当前配置为 k={eff_k}")
    if int(candidates) != SINGLE_TURN_CANDIDATES:
        raise DirectConfigError(
            f"单轮 direct（A）模式要求候选数 candidates={SINGLE_TURN_CANDIDATES}，当前为 {candidates}"
        )
    if mode is not None and mode != "vector":
        raise DirectConfigError(f"单轮 direct（A）模式仅支持纯向量检索，不接受 mode={mode!r}")
    if use_rewrite is True:
        raise DirectConfigError("单轮 direct（A）模式禁止开启查询改写（use_rewrite=True）")
    if dedupe is True:
        raise DirectConfigError("单轮 direct（A）模式禁止开启通用去重（dedupe=True）")
    if v1 is True:
        raise DirectConfigError("单轮 direct（A）模式禁止开启 V1 充分性补检索（v1=True）")
    if v23 is True:
        raise DirectConfigError("单轮 direct（A）模式禁止开启 V2/V3 核验重写（v23=True）")
    if condition_align is True:
        raise DirectConfigError("单轮 direct（A）模式禁止开启条件核验（condition_align=True）")
    if function_calling is True:
        raise DirectConfigError("单轮 direct（A）模式禁止开启标准工具调用（function_calling=True）")
    if local_answer_cache is True:
        raise DirectConfigError("单轮 direct（A）模式关闭本地生成缓存（local_answer_cache=True 不允许）")
    if max_format_retries < 0 or max_format_retries > 1:
        raise DirectConfigError(f"单轮 direct（A）模式格式重试次数仅允许 0 或 1，当前为 {max_format_retries}")

    eff_digest = (settings.single_turn_index_digest if expected_index_digest is None else expected_index_digest).strip().lower()
    if eff_digest and not _HEX_DIGEST_RE.fullmatch(eff_digest):
        raise DirectConfigError("单轮索引校验摘要格式无效（需为 12–64 位十六进制 SHA256）")

    return SingleTurnConfig(
        path="A",
        engine="direct",
        k=eff_k,
        candidates=SINGLE_TURN_CANDIDATES,
        include_private=settings.include_private if include_private is None else bool(include_private),
        version_rules=SINGLE_TURN_VERSION_RULES if versions is None else bool(versions),
        condition_align=False,
        function_calling=False,
        as_of=as_of if as_of is not None else SINGLE_TURN_DEFAULT_AS_OF,
        as_of_explicit=as_of is not None,
        embedding_model=settings.embedding_model if embedding_model is None else embedding_model,
        max_format_retries=int(max_format_retries),
        local_answer_cache=False,
        expected_index_digest=eff_digest,
        strict_profile=settings.single_turn_strict_profile if strict_profile is None else bool(strict_profile),
    )


def graph_single_turn_config(
    *,
    k: int | None = None,
    include_private: bool | None = None,
    as_of: date | None = None,
    embedding_model: str | None = None,
    expected_index_digest: str | None = None,
    strict_profile: bool | None = None,
    versions: bool | None = None,
    condition_align: bool | None = None,
    function_calling: bool | None = None,
    require_k6: bool = False,
) -> SingleTurnConfig:
    """构造正式单轮 C（engine="graph"）共用配置：混合检索 + graph，关闭版本规则、条件核验与标准工具调用。"""
    if versions is True:
        raise DirectConfigError("正式单轮 C 模式固定关闭版本规则（version_rules=False）")
    if condition_align is True:
        raise DirectConfigError("正式单轮 C 模式固定关闭条件核验（condition_align=False）")
    if function_calling is True:
        raise DirectConfigError("正式单轮 C 模式固定关闭标准工具调用（function_calling=False）")

    eff_k = SINGLE_TURN_K if k is None else int(k)
    if require_k6 and eff_k != SINGLE_TURN_K:
        raise DirectConfigError(f"正式单轮 C 模式要求 k={SINGLE_TURN_K}，当前配置为 k={eff_k}")
    eff_digest = (settings.single_turn_index_digest if expected_index_digest is None else expected_index_digest).strip().lower()
    if eff_digest and not _HEX_DIGEST_RE.fullmatch(eff_digest):
        raise DirectConfigError("单轮索引校验摘要格式无效（需为 12–64 位十六进制 SHA256）")

    return SingleTurnConfig(
        path="C",
        engine="graph",
        k=eff_k,
        candidates=max(30, eff_k * 6),
        include_private=settings.include_private if include_private is None else bool(include_private),
        version_rules=False,
        condition_align=False,
        function_calling=False,
        as_of=as_of if as_of is not None else SINGLE_TURN_DEFAULT_AS_OF,
        as_of_explicit=as_of is not None,
        embedding_model=settings.embedding_model if embedding_model is None else embedding_model,
        max_format_retries=SINGLE_TURN_MAX_FORMAT_RETRIES,
        local_answer_cache=False,
        expected_index_digest=eff_digest,
        strict_profile=settings.single_turn_strict_profile if strict_profile is None else bool(strict_profile),
    )


def validate_formal_profile(
    cfg: SingleTurnConfig,
    *,
    check_llm: bool = True,
    check_prompts: bool = True,
    require_index_digest: bool = False,
    check_keys: bool = False,
) -> dict:
    """按定版清单（docs/release-signoff.md）逐项核对正式单轮配置，任何不符立即报错。"""
    errors: list[str] = []
    if cfg.include_private:
        errors.append("正式单轮配置仅允许公开范围（include_private=False）")
    if cfg.k != SINGLE_TURN_K:
        errors.append(f"正式单轮配置要求 k={SINGLE_TURN_K}，当前为 {cfg.k}")
    if cfg.engine == "direct" and cfg.candidates != SINGLE_TURN_CANDIDATES:
        errors.append(f"单轮 A 要求 candidates={SINGLE_TURN_CANDIDATES}，当前为 {cfg.candidates}")
    if cfg.version_rules:
        errors.append("正式单轮配置要求关闭版本规则（version_rules=False）")
    if cfg.condition_align:
        errors.append("正式单轮配置要求关闭条件核验（condition_align=False）")
    if cfg.function_calling:
        errors.append("正式单轮配置要求关闭标准工具调用（function_calling=False）")
    if cfg.local_answer_cache:
        errors.append("正式单轮配置要求关闭本地生成缓存（local_answer_cache=False）")
    if cfg.embedding_model != FORMAL_EMBEDDING_MODEL:
        errors.append(f"向量模型不符：期望 {FORMAL_EMBEDDING_MODEL}，当前为 {cfg.embedding_model}")
    if require_index_digest and not cfg.expected_index_digest:
        errors.append("正式单轮配置缺少预期公开索引摘要（请通过 --index-digest 或 SINGLE_TURN_INDEX_DIGEST 提供）")

    prompt_digests: dict[str, str] = {}
    if check_prompts:
        if cfg.engine == "direct":
            sys_sha = prompt_sha256(SYSTEM)
            prompt_digests["system"] = sys_sha[:12]
            if not sys_sha.startswith(SIGNED_DIRECT_SYSTEM_SHA256_PREFIX):
                errors.append(
                    f"直接生成提示词 SYSTEM 摘要不符：期望前缀 {SIGNED_DIRECT_SYSTEM_SHA256_PREFIX}，当前为 {sys_sha[:12]}"
                )
        else:
            v1_sha = prompt_sha256(SYSTEM_V1)
            short_sha = prompt_sha256(SYSTEM_V1_SHORT)
            rw_sha = prompt_sha256(REWRITE_PROMPT)
            prompt_digests.update(system_v1=v1_sha[:12], system_v1_short=short_sha[:12], rewrite=rw_sha[:12])
            if not v1_sha.startswith(SIGNED_GRAPH_SYSTEM_V1_SHA256_PREFIX):
                errors.append(f"SYSTEM_V1 摘要不符：期望前缀 {SIGNED_GRAPH_SYSTEM_V1_SHA256_PREFIX}，当前为 {v1_sha[:12]}")
            if not short_sha.startswith(SIGNED_GRAPH_SYSTEM_SHORT_SHA256_PREFIX):
                errors.append(
                    f"SYSTEM_V1_SHORT 摘要不符：期望前缀 {SIGNED_GRAPH_SYSTEM_SHORT_SHA256_PREFIX}，当前为 {short_sha[:12]}"
                )
            if not rw_sha.startswith(SIGNED_REWRITE_PROMPT_SHA256_PREFIX):
                errors.append(f"REWRITE_PROMPT 摘要不符：期望前缀 {SIGNED_REWRITE_PROMPT_SHA256_PREFIX}，当前为 {rw_sha[:12]}")

    llm_checked: dict[str, dict] = {}
    if check_llm:
        roles_to_check = ("answer",) if cfg.engine == "direct" else ("rewrite", "answer")
        for role in roles_to_check:
            rc = role_config(role)
            llm_checked[role] = rc.public()
            host = urlparse(rc.base_url).hostname
            if rc.provider != FORMAL_ANSWER_PROVIDER or host != FORMAL_ANSWER_HOST:
                errors.append(
                    f"{role} 供应商/主机不符：期望 {FORMAL_ANSWER_PROVIDER}@{FORMAL_ANSWER_HOST}，当前为 {rc.provider}@{host}"
                )
            if rc.model != FORMAL_ANSWER_MODEL:
                errors.append(f"{role} 模型不符：期望 {FORMAL_ANSWER_MODEL}，当前为 {rc.model}")
            if rc.thinking != FORMAL_ANSWER_THINKING:
                errors.append(f"{role} 思考模式不符：期望 {FORMAL_ANSWER_THINKING}，当前为 {rc.thinking}")
            if check_keys and not has_key(role):
                errors.append(f"{role} 环节缺少可用模型密钥（{rc.provider}），已在生成前停止")
        if int(settings.answer_max_tokens) != FORMAL_ANSWER_MAX_TOKENS:
            errors.append(
                f"answer_max_tokens 不符：期望 {FORMAL_ANSWER_MAX_TOKENS}，当前为 {settings.answer_max_tokens}"
            )

    if errors:
        raise DirectConfigError("单轮正式配置核验失败：" + "；".join(errors))
    return {"prompts": prompt_digests, "llm": llm_checked, "embedding_model": cfg.embedding_model}


def has_direct_vectors(conn: psycopg.Connection, model: str, include_private: bool) -> bool:
    """检查当前权限范围内是否存在指定向量模型的可用嵌入（公开模式下忽略仅属于非公开文档的向量）。"""
    access = "" if include_private else " AND v.access = 'public'"
    row = conn.execute(
        "SELECT EXISTS ("
        "SELECT 1 FROM embedding e "
        "JOIN chunk c ON c.chunk_id = e.chunk_id "
        "JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id "
        f"WHERE e.model = %s{access}"
        ")",
        (model,),
    ).fetchone()
    return bool(row and row[0])


def compute_index_digest(conn: psycopg.Connection, model: str, include_private: bool) -> str:
    """对当前可见范围的完整检索/引用状态计算确定性 SHA256 摘要（single_turn_index_v2）。

    覆盖所有影响检索排序、回答输入文本、引用出处与版本归属的字段：
    - document_family：family_id、title、publisher、doc_kind
    - document_version：doc_id、family_id、lang、translation_of、version_label、effective_from、effective_to、
      validity、academic_year、issued_on、access、source_url、sha256、version_status
    - version_supersedes：双方均在当前权限范围内的取代关系与状态
    - section + chunk + embedding：chunk_id、section_id、doc_id、seq、lang、content_hash、md5(text)、
      scope、section.kind、heading、path、page_start、page_end 与 md5(vector::text)
    """
    access_where = "" if include_private else " WHERE v.access = 'public'"
    access_and = "" if include_private else " AND v.access = 'public'"
    families = conn.execute(
        "SELECT DISTINCT f.family_id, f.title, f.publisher, f.doc_kind "
        "FROM document_family f "
        "JOIN document_version v ON v.family_id = f.family_id"
        f"{access_where} ORDER BY f.family_id"
    ).fetchall()
    docs = conn.execute(
        "SELECT v.doc_id, v.family_id, v.lang, v.translation_of, v.version_label, "
        "v.effective_from::text, v.effective_to::text, v.validity, v.academic_year, "
        "v.issued_on, v.access, v.source_url, v.sha256, v.version_status "
        f"FROM document_version v{access_where} ORDER BY v.doc_id"
    ).fetchall()
    supersedes_where = "" if include_private else " WHERE vn.access = 'public' AND vo.access = 'public'"
    supersedes = conn.execute(
        "SELECT vs.doc_id, vs.supersedes, vs.status "
        "FROM version_supersedes vs "
        "JOIN document_version vn ON vn.doc_id = vs.doc_id "
        "JOIN document_version vo ON vo.doc_id = vs.supersedes"
        f"{supersedes_where} ORDER BY vs.doc_id, vs.supersedes"
    ).fetchall()
    chunks = conn.execute(
        "SELECT c.chunk_id, c.section_id, s.doc_id, c.seq, c.lang, c.content_hash, md5(c.text), "
        "c.scope, s.kind, s.heading, s.path, s.page_start, s.page_end, md5(e.vector::text) "
        "FROM chunk c "
        "JOIN section s ON s.section_id = c.section_id "
        "JOIN document_version v ON v.doc_id = s.doc_id "
        "LEFT JOIN embedding e ON e.chunk_id = c.chunk_id AND e.model = %s "
        f"WHERE 1=1{access_and} ORDER BY c.chunk_id",
        (model,),
    ).fetchall()
    payload = {
        "format": INDEX_DIGEST_FORMAT,
        "model": model,
        "include_private": bool(include_private),
        "families": [list(r) for r in families],
        "docs": [list(r) for r in docs],
        "supersedes": [list(r) for r in supersedes],
        "chunks": [
            [
                cid, sid, did, seq, lang, ch, text_md5, scope or {},
                kind, heading, list(path) if path is not None else [], page_start, page_end, vec_md5,
            ]
            for cid, sid, did, seq, lang, ch, text_md5, scope, kind, heading, path, page_start, page_end, vec_md5
            in chunks
        ],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_index_digest(
    conn: psycopg.Connection,
    model: str,
    include_private: bool,
    expected_digest: str,
) -> str:
    """校验当前数据库索引摘要是否与预期一致，不匹配时立即报 DirectUnavailableError。"""
    want = expected_digest.strip().lower()
    if not want:
        return ""
    if not _HEX_DIGEST_RE.fullmatch(want):
        raise DirectConfigError("预期的索引摘要格式无效")
    actual = compute_index_digest(conn, model, include_private)
    matched = (actual == want) if len(want) == 64 else actual.startswith(want)
    if not matched:
        raise DirectUnavailableError(
            f"当前索引与单轮配置不符（期望摘要前缀 {want[:12]}，实际 {actual[:12]}），已停止执行"
        )
    return actual


def answer_direct(
    conn: psycopg.Connection,
    get_embedder: Callable[[], Embedder],
    model: str,
    q: str,
    cfg: SingleTurnConfig,
    *,
    has_vectors: bool | None = None,
    clock: Callable[[], float] | None = None,
    on_event: Callable[[dict], None] | None = None,
) -> "AskResult":
    """网页与正式评测共用的单轮 A（纯向量直接生成）执行函数。

    执行边界（严格对齐 E48 A 组与决策 014）：
    1. 校验配置（k=6、candidates=36、禁用条件核验/工具/本地缓存；strict_profile 时核对模型与提示词）。
    2. 校验向量可用性与可选索引摘要；缺向量、模型不符或索引不符直接抛 DirectUnavailableError，绝不回退 BM25 或 C。
    3. 仅将原问题编码一次 → vector_search(36) → fetch_hits（权限与校区过滤）→ 原序取前 6。
    4. 仅当受控参数 cfg.version_rules=True 时，对这 6 条执行 apply_versions 后至多取 6 条；正式值关闭。
    5. 在 bypass_cache() 上下文内调用原 generate(q, hits, sufficiency=False, max_format_retries=cfg.max_format_retries)。
    6. 空命中沿用 generate 原无证据行为（0 次模型调用）。
    """
    from app.agent.run import AskResult

    if cfg.engine != "direct":
        raise DirectConfigError(f"answer_direct 仅接受 engine='direct'，当前为 {cfg.engine!r}")
    if cfg.k != SINGLE_TURN_K or cfg.candidates != SINGLE_TURN_CANDIDATES:
        raise DirectConfigError(f"单轮 direct 配置不符：k={cfg.k}, candidates={cfg.candidates}")
    if cfg.condition_align or cfg.function_calling or cfg.local_answer_cache:
        raise DirectConfigError("单轮 direct 禁止开启条件核验、标准工具调用或本地生成缓存")
    if model != cfg.embedding_model:
        raise DirectUnavailableError(f"向量模型与单轮配置不符：期望 {cfg.embedding_model}，当前为 {model}")
    if cfg.strict_profile:
        validate_formal_profile(cfg, require_index_digest=True)

    if has_vectors is False:
        raise DirectUnavailableError("单轮纯向量模式缺少可用向量索引，禁止自动回退 BM25 或 graph")
    if has_vectors is None and not has_direct_vectors(conn, model, cfg.include_private):
        raise DirectUnavailableError("单轮纯向量模式缺少可用向量索引，禁止自动回退 BM25 或 graph")
    if cfg.expected_index_digest:
        verify_index_digest(conn, model, cfg.include_private, cfg.expected_index_digest)

    emb = get_embedder()
    emb_name = getattr(emb, "name", None)
    if emb_name and emb_name != model:
        raise DirectUnavailableError(f"已加载的向量模型与配置不符：期望 {model}，实际 {emb_name}")

    _clock = time.perf_counter if clock is None else clock
    if on_event is not None:
        on_event({"stage": "retrieve", "status": "start", "engine": "direct"})

    t0 = _clock()
    campus = question_campus(q)
    vecs = emb.encode([q])
    if len(vecs) != 1:
        raise DirectUnavailableError(f"原问向量编码结果数量异常：{len(vecs)}")
    ranked = vector_search(conn, vecs[0], model, cfg.candidates, cfg.include_private)
    hits: list[Hit] = fetch_hits(conn, ranked, cfg.include_private, campus=campus)[: cfg.k]
    if cfg.version_rules and hits:
        hits = apply_versions(
            conn,
            copy.deepcopy(hits),
            q,
            cfg.as_of,
            model,
            cfg.include_private,
            campus=campus,
        )[: cfg.k]
    t1 = _clock()

    if on_event is not None:
        on_event({
            "stage": "retrieve",
            "status": "done",
            "engine": "direct",
            "mode": "vector",
            "rewrite_source": "none",
            "hits": len(hits),
            "ms": round((t1 - t0) * 1000),
        })
        on_event({"stage": "generate", "status": "start", "round": 1, "engine": "direct"})

    t2 = _clock()
    with bypass_cache(), collect() as gen_calls:
        ans = generate(
            q,
            hits,
            sufficiency=False,
            max_format_retries=cfg.max_format_retries,
        )
    t3 = _clock()

    ans.verify = {
        "engine": "direct",
        "v1": False,
        "v23": False,
        "retry_policy": None,
        "short_retry": None,
        "version_rules": bool(cfg.version_rules),
        "condition_align": False,
        "function_calling": False,
        "as_of": cfg.as_of.isoformat(),
        "timing": {"generate_1": round(t3 - t2, 2)},
        "usage": {"generate_1": gen_calls} if gen_calls else {},
    }

    if on_event is not None:
        on_event({
            "stage": "generate",
            "status": "done",
            "round": 1,
            "engine": "direct",
            "sufficiency": None,
            "found": ans.found,
            "error": bool(ans.error),
            "ms": round((t3 - t2) * 1000),
        })

    return AskResult(
        ans,
        Rewrite(q, [], "none"),
        hits,
        "vector",
        {"retrieve": t1 - t0, "generate": t3 - t2},
        as_of=cfg.as_of,
    )


def _cli_main() -> None:
    """只读工具：从指定的独立公开库计算 single_turn_index_v2 摘要（供签字登记，勿对未核验目标库自证）。"""
    import argparse
    from app.db import connect

    ap = argparse.ArgumentParser(description="单轮公开索引只读摘要核对工具")
    ap.add_argument("action", choices=["digest"], help="digest：输出当前 DATABASE_URL 公开范围的 single_turn_index_v2 摘要")
    ap.add_argument("--model", default=settings.embedding_model, help="向量模型名（默认读取 EMBEDDING_MODEL）")
    args = ap.parse_args()
    if args.action == "digest":
        with connect() as conn:
            has_vec = has_direct_vectors(conn, args.model, include_private=False)
            digest = compute_index_digest(conn, args.model, include_private=False)
        print(json.dumps({
            "format": INDEX_DIGEST_FORMAT,
            "model": args.model,
            "include_private": False,
            "has_public_vectors": has_vec,
            "sha256": digest,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli_main()
