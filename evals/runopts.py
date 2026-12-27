"""评测脚本共用的省钱选项：选模型组合、快速回归集、调用缓存、费用上限。

  --llm dev      三个环节都用千问（日常开发）；--llm formal 都用 DeepSeek（正式评测）。不写时读 .env 的 LLM_PRESET
  --quick        只跑快速回归集（evals/quick-<split>.txt，--private 时再加 evals/private/quick-<split>.txt）
  --rewrite-cache legacy   用 12-13 以前存的改写结果（deepseek-v4-flash），和以前的检索数字对比时用
回答层另有：
  --timing       正式测端到端延迟：现场调一次真实改写计时，并关掉生成缓存
  --no-cache     生成和评判都不用缓存（稳定性实验 --tag 时也会自动关掉生成缓存）
  --gen-cache    formal 模式下也复用生成结果（默认只有 dev 模式复用）
  --budget 元    预计费用超过它时先问一句再跑（默认 dev 0.3 元、formal 1.0 元）；--yes 不问
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

from app.config import settings
from app.llm import PRESETS, llm_summary
from evals import common
from evals.common import EVALS_DIR, PRIVATE_DIR, current_profile

LLM_CACHE_DIR = PRIVATE_DIR / "cache" / "llm"     # 里面有非公开原文，只放 git 忽略的 evals/private/


def add_args(ap, answer: bool = False) -> None:
    ap.add_argument("--llm", choices=sorted(PRESETS), help="dev：三个环节都用千问；formal：都用 DeepSeek。默认读 LLM_PRESET")
    ap.add_argument("--quick", action="store_true", help="只跑快速回归集（15 题左右）")
    ap.add_argument("--rewrite-cache", choices=["current", "legacy"], default="current",
                    help="legacy：用 12-13 以前存的改写（deepseek-v4-flash），缺的题不补")
    if answer:
        ap.add_argument("--timing", action="store_true", help="正式测延迟：现场调一次真实改写计时，关掉生成缓存")
        ap.add_argument("--no-cache", action="store_true", help="生成和评判都不用缓存")
        ap.add_argument("--gen-cache", action="store_true", help="formal 模式下也复用生成结果")
        ap.add_argument("--budget", type=float, help="预计费用超过这个数（元）时先确认")
        ap.add_argument("--yes", action="store_true", help="超过预算也不问，直接跑")


def apply(args) -> None:
    if args.llm:
        settings.llm_preset = args.llm
    common.REWRITE_PROFILE = common.LEGACY if args.rewrite_cache == "legacy" else None


@contextmanager
def applied(args):
    """在当前作用域内临时应用命令行预设与改写配置；无论正常返回、参数退出还是运行异常均恢复原值。"""
    old_preset = settings.llm_preset
    old_profile = common.REWRITE_PROFILE
    try:
        apply(args)
        yield
    finally:
        settings.llm_preset = old_preset
        common.REWRITE_PROFILE = old_profile


def quick_ids(split: str, private: bool) -> set[str]:
    ids = set()
    for p in [EVALS_DIR / f"quick-{split}.txt"] + ([PRIVATE_DIR / f"quick-{split}.txt"] if private else []):
        if p.exists():
            ids |= {l.split("#")[0].strip() for l in p.read_text(encoding="utf-8").splitlines()} - {""}
    if not ids:
        raise SystemExit(f"没有快速回归集：evals/quick-{split}.txt")
    return ids


def select(items: list[dict], args, split: str) -> list[dict]:
    if not args.quick:
        return items
    ids = quick_ids(split, args.private)
    return [i for i in items if i["id"] in ids]


def rewrite_misses(items: list[dict], cache: dict) -> int:
    """改写缓存里缺几道题（这些题运行时会现场调改写）。没有改写密钥时不会调用，记 0。"""
    from app.llm import has_key
    from evals.run_retrieval import reusable
    return sum(not reusable(i["question"], cache) for i in items) if has_key("rewrite") else 0


def cache_roles(args) -> set[str]:
    """哪些环节复用缓存。评判：输入完全一样就复用（formal 也复用）。生成和改写：只在 dev 模式（或 --gen-cache）复用；
    测延迟（--timing）、稳定性实验（--tag）、--no-cache 时不复用。"""
    if args.no_cache:
        return set()
    roles = {"judge"}
    gen = (settings.llm_preset == "dev" or args.gen_cache) and not args.timing and not getattr(args, "tag", "")
    return roles | ({"answer", "rewrite"} if gen else set())


def custom_config() -> bool:
    """模型配置是不是偏离了预设：单独覆盖了某个环节，或者改了某家的默认模型名。"""
    from app.config import Settings
    from app.llm import ROLES
    if any(getattr(settings, f"{r}_{k}") for r in ROLES for k in ("provider", "model", "thinking")):
        return True
    return any(getattr(settings, f) != Settings.model_fields[f].default for f in ("deepseek_model", "qwen_model"))


def suffix(args) -> str:
    """结果文件名后缀：快速回归集加 -quick，dev 模式加 -dev，正式结果不加；
    模型配置偏离预设时再加 -cfg<配置摘要>，不同配置的结果不会互相覆盖。"""
    s = ("-quick" if args.quick else "") + ("" if settings.llm_preset == "formal" else f"-{settings.llm_preset}")
    if custom_config():
        from app.llm import llm_summary
        raw = json.dumps(llm_summary(), sort_keys=True).encode("utf-8")
        s += "-cfg" + hashlib.sha256(raw).hexdigest()[:6]
    return s


def confirm_budget(estimate_total: float, args) -> None:
    budget = args.budget if args.budget is not None else (0.3 if settings.llm_preset == "dev" else 1.0)
    if estimate_total <= budget or args.yes:
        return
    msg = f"预计 {estimate_total:.3f} 元，超过预算 {budget} 元。"
    if not sys.stdin.isatty():
        raise SystemExit(msg + "非交互运行：加 --yes 或调高 --budget 再跑")
    if input(msg + "继续吗？[y/N] ").strip().lower() != "y":
        raise SystemExit("已取消")


def unique_output_path(path: Path) -> Path:
    """若目标结果文件已存在，自动编号另存为 -run2、-run3…，绝不静默覆盖历史结果。"""
    if not path.exists():
        return path
    n = 2
    while True:
        cand = path.with_name(f"{path.stem}-run{n}{path.suffix}")
        if not cand.exists():
            return cand
        n += 1


def unique_output_group(paths: dict[str, Path]) -> dict[str, Path]:
    """多文件输出（如消融的 .md / .json 与各组回答文件）整组防覆盖：任一文件已存在时整组统一加 -runN。"""
    if all(not p.exists() for p in paths.values()):
        return dict(paths)
    n = 2
    while True:
        cand = {k: p.with_name(f"{p.stem}-run{n}{p.suffix}") for k, p in paths.items()}
        if all(not p.exists() for p in cand.values()):
            return cand
        n += 1


class ReservedOutputs:
    """使用 OS 级 O_CREAT|O_EXCL 原子独占预占一组输出路径，消除并发/交错运行覆盖窗口。

    - 若任一目标文件已被占用或已存在，释放已占部分并整组统一递增 -runN 重试，保证多文件编号一致；
    - 通过 write_text(key, text) 原子写入并标记已提交；
    - 退出上下文时，自动清理尚未写入内容的空占位文件，避免异常中断留下垃圾空文件。
    """

    def __init__(self, paths: dict[str, Path]):
        self.paths = paths
        self._committed: set[str] = set()

    def write_text(self, key: str, content: str) -> Path:
        target = self.paths[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        self._committed.add(key)
        return target

    def cleanup_uncommitted(self) -> None:
        for k, p in self.paths.items():
            if k not in self._committed:
                p.unlink(missing_ok=True)


def _try_claim_group(paths: dict[str, Path]) -> bool:
    claimed: list[Path] = []
    try:
        for p in paths.values():
            p.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            claimed.append(p)
        return True
    except FileExistsError:
        for p in claimed:
            p.unlink(missing_ok=True)
        return False


@contextmanager
def reserve_outputs(paths: dict[str, Path]):
    """原子预占一组输出路径（整组同编号），离开作用域时自动清理未提交的空占位文件。"""
    n = 1
    while True:
        cand = dict(paths) if n == 1 else {k: p.with_name(f"{p.stem}-run{n}{p.suffix}") for k, p in paths.items()}
        if _try_claim_group(cand):
            reserved = ReservedOutputs(cand)
            break
        n += 1
    try:
        yield reserved
    finally:
        reserved.cleanup_uncommitted()


@contextmanager
def reserve_output(path: Path):
    """原子预占单个输出路径，返回 (ReservedOutputs, key='out') 的便捷封装。"""
    with reserve_outputs({"out": path}) as reserved:
        yield reserved


def display_rel(path: Path, base: Path) -> str:
    return str(path.relative_to(base)) if path.is_relative_to(base) else path.name


def validate_unique_items(items: list[dict]) -> None:
    seen: set[str] = set()
    dups: list[str] = []
    for it in items:
        iid = it["id"]
        if iid in seen and iid not in dups:
            dups.append(iid)
        seen.add(iid)
    if dups:
        raise SystemExit(f"选中题目存在重复题号：{dups}")


def effective_retrieval_config(*, mode: str, k: int, use_rewrite: bool, dedupe: bool,
                               versions: bool, include_private: bool,
                               diag_k: int | None = None, refresh: bool | None = None,
                               candidates: int | None = None, direct_vector: bool | None = None,
                               table_branch: bool | None = None, rrf: bool | None = None,
                               diversify: bool | None = None) -> dict:
    """记录实际执行的检索配置（不含密钥或任何文件系统路径）。"""
    cfg: dict = {
        "mode": mode,
        "k": int(k),
        "use_rewrite": bool(use_rewrite),
        "dedupe": bool(dedupe),
        "version_rules": bool(versions),
        "embedding_model": settings.embedding_model,
        "include_private": bool(include_private),
    }
    if candidates is not None:
        cfg["candidates"] = int(candidates)
    if direct_vector is not None:
        cfg["direct_vector"] = bool(direct_vector)
    if table_branch is not None:
        cfg["table_branch"] = bool(table_branch)
    if rrf is not None:
        cfg["rrf"] = bool(rrf)
    if diversify is not None:
        cfg["diversify"] = bool(diversify)
    if diag_k is not None:
        cfg["diag_k"] = int(diag_k)
    if refresh is not None:
        cfg["refresh_rewrite"] = bool(refresh and use_rewrite)
    return cfg


def effective_generation_config(*, engine: str, mode: str, k: int, use_rewrite: bool, dedupe: bool,
                                versions: bool, v1: bool, v23: bool, retry: str | None, short_retry: bool,
                                condition_align: bool, function_calling: bool, include_private: bool,
                                cache_roles_used: set[str], rewrite_cache_mode: str,
                                timing: bool = False, candidates: int | None = None,
                                default_as_of: str | None = None, max_format_retries: int | None = None,
                                local_answer_cache: bool | None = None,
                                live_rewrite_used_for_retrieval: bool | None = None,
                                rewrite_memory_cache: bool | None = None,
                                single_turn_path: str | None = None,
                                system_sha256: str | None = None,
                                expected_index_digest: str | None = None,
                                verified_index_digest: str | None = None,
                                index_digest_format: str | None = None,
                                live_rewrite_stats: dict | None = None) -> dict:
    """按真实执行路径记录生效的生成阶段配置（排除密钥与私有路径）。"""
    is_direct = engine == "direct"
    if is_direct:
        mode = "vector"
        use_rewrite = False
        dedupe = False
        v1 = False
        v23 = False
        condition_align = False
        function_calling = False
    eff_fc = bool(engine == "agent" and function_calling)
    eff_cond = bool(v23 and condition_align)
    eff_retry = retry if (v1 and not eff_fc) else None
    eff_short = bool(short_retry and v1 and not eff_fc)
    llm_cfg = llm_summary()
    use_disk_rw = use_rewrite and rewrite_cache_mode != "disabled"
    prof_name = current_profile()[0] if use_disk_rw else None
    active_cache_roles = sorted(
        r for r in cache_roles_used
        if r in ("rewrite", "answer")
        and not is_direct
        and not (r == "answer" and eff_fc)
        and not (r == "rewrite" and not use_rewrite)
    )
    ret_extra = {}
    if is_direct:
        ret_extra = {
            "candidates": 36 if candidates is None else int(candidates),
            "direct_vector": True,
            "table_branch": False,
            "rrf": False,
            "diversify": False,
        }
    elif candidates is not None:
        ret_extra = {"candidates": int(candidates)}

    cache_cfg: dict = {
        "rewrite_disk_cache": rewrite_cache_mode if use_rewrite else "disabled",
        "rewrite_profile": prof_name,
        "llm_call_cache_roles": active_cache_roles,
        "timing_live_rewrite": bool(timing and use_rewrite),
    }
    if local_answer_cache is not None or is_direct:
        cache_cfg["local_answer_cache"] = False if is_direct else bool(local_answer_cache)
    if live_rewrite_used_for_retrieval is not None:
        cache_cfg["live_rewrite_used_for_retrieval"] = bool(live_rewrite_used_for_retrieval)
    if live_rewrite_stats is not None:
        cache_cfg["live_rewrite_stats"] = dict(live_rewrite_stats)
    if rewrite_memory_cache is not None:
        cache_cfg["rewrite_memory_cache"] = bool(rewrite_memory_cache)

    out: dict = {
        "engine": engine,
        "version_rules": bool(versions),
        "condition_align": eff_cond,
        "function_calling": eff_fc,
        "verifier": {
            "v1": bool(v1),
            "v23": bool(v23),
            "retry": eff_retry,
            "short_retry": eff_short,
        },
        "retrieval": effective_retrieval_config(
            mode=mode, k=k, use_rewrite=use_rewrite, dedupe=dedupe,
            versions=versions, include_private=include_private,
            **ret_extra,
        ),
        "answer_max_tokens": int(settings.answer_max_tokens),
        "llm": {
            "rewrite": llm_cfg["rewrite"] if use_rewrite else None,
            "answer": llm_cfg["answer"],
        },
        "cache": cache_cfg,
    }
    if single_turn_path is not None:
        out["single_turn_path"] = single_turn_path
    if default_as_of is not None:
        out["default_as_of"] = default_as_of
    if max_format_retries is not None:
        out["max_format_retries"] = int(max_format_retries)
    if system_sha256 is not None:
        out["system_sha256"] = system_sha256
    if index_digest_format is not None:
        out["index_digest_format"] = index_digest_format
    if expected_index_digest:
        out["expected_index_digest"] = expected_index_digest[:12]
    if verified_index_digest:
        out["verified_index_digest"] = verified_index_digest
    return out


def effective_judge_config(*, cache_roles_used: set[str], include_private: bool) -> dict:
    """记录本次评判阶段的实际执行配置（排除密钥与私有路径）。"""
    return {
        "llm": llm_summary()["judge"],
        "judge_cache_enabled": "judge" in cache_roles_used,
        "include_private": bool(include_private),
        "timeout": float(settings.judge_timeout),
    }


_ALLOWED_LLM_FIELDS = ("provider", "host", "model", "thinking")
_ALLOWED_CACHE_ROLES = frozenset({"rewrite", "answer", "judge"})


def _is_safe_identifier(s: str, *, allow_org_slash: bool = False) -> bool:
    """拒绝绝对路径、反斜杠、父目录穿越、连接串凭证等敏感字符串。"""
    if not s or "\\" in s or "://" in s or "@" in s or ".." in s:
        return False
    if s.startswith("/") or s.endswith("/"):
        return False
    slashes = s.count("/")
    return slashes <= (1 if allow_org_slash else 0)


def _safe_scalar(val, *, allowed_types=(str, bool, int, float), disallow_path: bool = False,
                 allow_org_slash: bool = False):
    if val is None:
        return None
    if isinstance(val, bool):
        return val if bool in allowed_types else "unknown"
    if not isinstance(val, allowed_types):
        return "unknown"
    if disallow_path and isinstance(val, str) and not _is_safe_identifier(val, allow_org_slash=allow_org_slash):
        return "unknown"
    return val


def _sanitize_llm_role(val):
    """仅按公开白名单提取历史模型配置字段，过滤 api_key、base_url、私有路径等敏感或未知键。"""
    if val is None:
        return None
    if not isinstance(val, dict):
        return "unknown"
    cleaned = {}
    for k in _ALLOWED_LLM_FIELDS:
        if k not in val:
            continue
        v = val[k]
        if v is None and k in ("host", "model", "thinking"):
            cleaned[k] = None
        elif isinstance(v, str) and _is_safe_identifier(v, allow_org_slash=(k == "model")):
            cleaned[k] = v
    return cleaned if cleaned else "unknown"


def _sanitize_cache_config(val):
    """仅按允许白名单提取历史缓存配置，过滤 path/dir 等文件系统路径字段。"""
    if not isinstance(val, dict):
        return "unknown"
    cleaned: dict = {}
    if "rewrite_disk_cache" in val:
        v = _safe_scalar(val["rewrite_disk_cache"], allowed_types=(str,), disallow_path=True)
        if v != "unknown":
            cleaned["rewrite_disk_cache"] = v
    if "rewrite_profile" in val:
        v = val["rewrite_profile"]
        if v is None or (isinstance(v, str) and "/" not in v and "\\" not in v):
            cleaned["rewrite_profile"] = v
    if "llm_call_cache_roles" in val and isinstance(val["llm_call_cache_roles"], list):
        roles = sorted({r for r in val["llm_call_cache_roles"] if isinstance(r, str) and r in _ALLOWED_CACHE_ROLES})
        cleaned["llm_call_cache_roles"] = roles
    for bk in ("timing_live_rewrite", "refresh", "judge_cache_enabled",
               "local_answer_cache", "live_rewrite_used_for_retrieval", "rewrite_memory_cache"):
        if bk in val and isinstance(val[bk], bool):
            cleaned[bk] = val[bk]
    return cleaned if cleaned else "unknown"


def extract_historical_generation_config(old_summary: dict, source_name: str) -> dict:
    """从历史结果提取原生成阶段配置：
    - 仅按白名单字段提取，防止密钥、连接串或私有路径透传至新报告；
    - 历史未记录或非允许格式的项统一标记为 'unknown'；
    - 仅记录纯源文件名，不含目录路径。"""
    src_gen = old_summary.get("generation_config")
    base = dict(src_gen) if isinstance(src_gen, dict) else {}
    old_llm = base.get("llm") if isinstance(base.get("llm"), dict) else (
        old_summary.get("llm") if isinstance(old_summary.get("llm"), dict) else {}
    )
    old_ver = base.get("verifier") if isinstance(base.get("verifier"), dict) else (
        old_summary.get("verifier") if isinstance(old_summary.get("verifier"), dict) else {}
    )
    old_ret = base.get("retrieval") if isinstance(base.get("retrieval"), dict) else (
        old_summary.get("retrieval") if isinstance(old_summary.get("retrieval"), dict) else {}
    )

    def pick(key: str, *, allowed_types=(str, bool, int, float), disallow_path: bool = False):
        if key in base:
            return _safe_scalar(base[key], allowed_types=allowed_types, disallow_path=disallow_path)
        if key in old_summary:
            return _safe_scalar(old_summary[key], allowed_types=allowed_types, disallow_path=disallow_path)
        return "unknown"

    ver_rules = pick("version_rules", allowed_types=(bool,))
    ret_ver = _safe_scalar(old_ret["version_rules"], allowed_types=(bool,)) if "version_rules" in old_ret else ver_rules
    raw_cache = base["cache"] if "cache" in base else old_summary.get("cache")
    return {
        "engine": pick("engine", allowed_types=(str,), disallow_path=True),
        "version_rules": ver_rules,
        "condition_align": pick("condition_align", allowed_types=(bool,)),
        "function_calling": pick("function_calling", allowed_types=(bool,)),
        "verifier": {
            "v1": _safe_scalar(old_ver["v1"], allowed_types=(bool,)) if "v1" in old_ver else "unknown",
            "v23": _safe_scalar(old_ver["v23"], allowed_types=(bool,)) if "v23" in old_ver else "unknown",
            "retry": _safe_scalar(old_ver["retry"], allowed_types=(str,), disallow_path=True) if "retry" in old_ver else "unknown",
            "short_retry": _safe_scalar(old_ver["short_retry"], allowed_types=(bool,)) if "short_retry" in old_ver else "unknown",
        },
        "retrieval": {
            "mode": _safe_scalar(old_ret["mode"], allowed_types=(str,), disallow_path=True) if "mode" in old_ret else "unknown",
            "k": _safe_scalar(old_ret["k"], allowed_types=(int,)) if "k" in old_ret else "unknown",
            "use_rewrite": _safe_scalar(old_ret["use_rewrite"], allowed_types=(bool,)) if "use_rewrite" in old_ret else "unknown",
            "dedupe": _safe_scalar(old_ret["dedupe"], allowed_types=(bool,)) if "dedupe" in old_ret else "unknown",
            "version_rules": ret_ver,
            "embedding_model": _safe_scalar(old_ret["embedding_model"], allowed_types=(str,), disallow_path=True, allow_org_slash=True) if "embedding_model" in old_ret else "unknown",
            "include_private": _safe_scalar(old_ret["include_private"], allowed_types=(bool,)) if "include_private" in old_ret else "unknown",
        },
        "answer_max_tokens": pick("answer_max_tokens", allowed_types=(int,)),
        "llm": {
            "rewrite": _sanitize_llm_role(old_llm["rewrite"]) if "rewrite" in old_llm else "unknown",
            "answer": _sanitize_llm_role(old_llm["answer"]) if "answer" in old_llm else "unknown",
        },
        "cache": _sanitize_cache_config(raw_cache) if raw_cache is not None else "unknown",
        "reused_from": Path(source_name).name,
    }
