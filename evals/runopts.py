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
import hashlib
import json
import sys

from app.config import settings
from app.llm import PRESETS
from evals import common
from evals.common import EVALS_DIR, PRIVATE_DIR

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
