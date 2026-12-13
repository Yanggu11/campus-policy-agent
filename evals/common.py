"""评测集的读取和"证据是否命中"的判断。格式说明见 docs/eval-design.md 第 4 节。

公开题在 evals/<split>.jsonl（进仓库）；用非公开文档出的题和给公开题补的非公开证据在 evals/private/（git 忽略）：
- evals/private/<split>.jsonl：非公开题，格式同上；
- evals/private/<split>-extra-evidence.json：{题号: {"组号（从 0 起）": [证据, ...]}}，全量索引上给公开题补非公开来源，
  原文片段不进仓库。
加载非公开部分（private=True）时，评测结果和改写缓存也都写到 evals/private/ 下，不写进仓库。
"""
import json
import re
import unicodedata
from datetime import date
from pathlib import Path

EVALS_DIR = Path(__file__).parent
PRIVATE_DIR = EVALS_DIR / "private"
TYPES = {"fact", "semantic", "cross_lingual", "conflict", "multi_hop", "version", "unanswerable"}
LANGS = {"zh", "en", "fr"}
SPLITS = {"dev", "test"}
REFUSE_KINDS = {"none", "insufficient"}
TAGS = {"exact"}
REQUIRED = ["id", "split", "type", "lang", "question", "answerable", "evidence", "answer_points", "author", "reviewed"]

# 不能出测试题的文档（docs/eval-design.md 第 6 节"测试集方案"第 1、6 条）。开发集证据里出现过的文档另外由 check 算出
# 题目没写 as_of 时当作哪天问的：开发集出题的日子。固定下来，评测结果才不随运行日期变
EVAL_AS_OF = date(2026, 12, 11)


def item_as_of(it: dict) -> date:
    return date.fromisoformat(it["as_of"]) if it.get("as_of") else EVAL_AS_OF


TEST_EXCLUDED = {
    "cl-056": "就是欢迎手册 cl-050 第 17 页，cl-050 开发集用过",
    "cl-092": "解析后没有正文",
    "cl-033": "只有 427 字",
    **{d: "防疫相关，划给开发集出版本题" for d in ("cl-106", "cl-107", "cl-108", "cl-109", "cl-134")},
}


def normalize(text: str) -> str:
    """小写、统一全半角和引号、合并空白：原文片段和检索结果用同一套规范化再比较。"""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load(split: str, private: bool = False) -> list[dict]:
    """读题。每题加一个内存里的字段 private：是否来自 evals/private/（不写回文件）。

    private=True 时合并非公开题，并把 extra-evidence 里的证据补进公开题对应的组（补进来的证据标 _extra=True）。
    """
    items = [it | {"private": False} for it in _read_jsonl(EVALS_DIR / f"{split}.jsonl")]
    if not private:
        return items
    path = PRIVATE_DIR / f"{split}.jsonl"
    if path.exists():
        items += [it | {"private": True} for it in _read_jsonl(path)]
    extra_path = PRIVATE_DIR / f"{split}-extra-evidence.json"
    extra = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.exists() else {}
    by_id = {it["id"]: it for it in items}
    for iid, groups in extra.items():
        if iid not in by_id:
            raise ValueError(f"{extra_path.name}：没有题 {iid}")
        it = by_id[iid]
        it["evidence"] = [list(g) for g in it["evidence"]]          # 复制一份，不改原始数据
        for g, evs in groups.items():
            it["evidence"][int(g)] += [ev | {"_extra": True} for ev in evs]
    return items


def has_evidence(it: dict) -> bool:
    """有证据的题算检索指标：有依据的题，以及只有部分依据的 insufficient 拒答题。"""
    return bool(it["evidence"])


def refuse_kind(it: dict) -> str | None:
    """应拒答题的种类；开发集早期的拒答题没写 refuse_kind，按 none 算。"""
    return None if it["answerable"] else it.get("refuse_kind", "none")


def results_dir(private: bool) -> Path:
    """含非公开题的结果写到 evals/private/results/，不进仓库。"""
    return (PRIVATE_DIR if private else EVALS_DIR) / "results"


def cache_path(private: bool) -> Path:
    return (PRIVATE_DIR if private else EVALS_DIR) / "cache" / "rewrite.json"


# 改写缓存按"改写配置"分开存（12-13 起）：供应商、模型、思考模式、提示词、术语表任何一项变了都是另一份，
# 对比模型时不会误用另一个模型的改写。12-13 以前存的（deepseek-v4-flash，提示词版本有新有旧）归到 LEGACY，
# 只在 --rewrite-cache legacy 时用，用来和以前的检索数字对比；LEGACY 缺的题不补（那个模型已经下线）。
LEGACY = "legacy-deepseek-v4-flash"
LEGACY_META = {"provider": "deepseek", "model": "deepseek-v4-flash", "thinking": "default",
               "note": "12-13 以前的改写缓存，按问题存，没记提示词版本；模型已下线"}
REWRITE_PROFILE: str | None = None       # 命令行 --rewrite-cache legacy 时设成 LEGACY；None = 按当前配置


def current_profile() -> tuple[str, dict]:
    if REWRITE_PROFILE == LEGACY:
        return LEGACY, LEGACY_META
    from app.retrieval.rewrite import rewrite_profile
    return rewrite_profile()


def _read_profiles(p: Path) -> dict:
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("format") != 2:                       # 旧格式：问题 → 改写，全部算 LEGACY
        return {LEGACY: {"meta": LEGACY_META, "items": data}}
    return data["profiles"]


def load_cache(private: bool, profile: str | None = None) -> dict:
    """某个改写配置的缓存（问题 → 改写）。非公开模式先读公开缓存再叠上非公开缓存：公开题在两种索引上用同一份改写结果。"""
    name = profile or current_profile()[0]
    cache = {}
    for p in [cache_path(False)] + ([cache_path(True)] if private else []):
        cache |= _read_profiles(p).get(name, {}).get("items", {})
    return cache


def save_cache(cache: dict, private: bool, profile: str | None = None) -> None:
    """非公开模式只写非公开缓存：里面有非公开题的问题原文。别的配置的缓存原样保留。"""
    name, meta = (profile, LEGACY_META if profile == LEGACY else {}) if profile else current_profile()
    p = cache_path(private)
    profiles = _read_profiles(p)
    profiles[name] = {"meta": meta or profiles.get(name, {}).get("meta", {}), "items": cache}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"format": 2, "profiles": profiles}, ensure_ascii=False, indent=1), encoding="utf-8")


def item_matches(ev: dict, doc_id: str, text: str) -> bool:
    return ev["doc_id"] == doc_id and normalize(ev["quote"]) in normalize(text)


def group_ranks(evidence: list[list[dict]], hits: list) -> list[int | None]:
    """每个证据组第一次被命中的名次（从 1 开始），没命中为 None。

    hits 只需要有 doc_id 和 text 两个属性（检索结果 Hit）。组内任意一条命中即可。
    """
    ranks = []
    for group in evidence:
        rank = next((i for i, h in enumerate(hits, 1)
                     if any(item_matches(ev, h.doc_id, h.text) for ev in group)), None)
        ranks.append(rank)
    return ranks


def retrieval_scores(ranks: list[int | None], ks=(1, 3, 6)) -> dict:
    """单题的检索分数。Hit@k：所有证据组都在前 k；Recall@6：前 6 覆盖的组占比；RR：任一组最早命中名次的倒数。"""
    got = [r for r in ranks if r is not None]
    out = {f"hit@{k}": float(bool(ranks) and all(r is not None and r <= k for r in ranks)) for k in ks}
    out["recall@6"] = sum(r <= 6 for r in got) / len(ranks) if ranks else 0.0
    out["rr"] = 1 / min(got) if got else 0.0
    return out
