"""评测集的读取和"证据是否命中"的判断。格式说明见 docs/eval-design.md 第 4 节。"""
import json
import re
import unicodedata
from pathlib import Path

EVALS_DIR = Path(__file__).parent
TYPES = {"fact", "semantic", "cross_lingual", "conflict", "multi_hop", "unanswerable"}
LANGS = {"zh", "en", "fr"}
SPLITS = {"dev", "test"}
REQUIRED = ["id", "split", "type", "lang", "question", "answerable", "evidence", "answer_points", "author", "reviewed"]


def normalize(text: str) -> str:
    """小写、统一全半角和引号、合并空白：原文片段和检索结果用同一套规范化再比较。"""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip()


def load(split: str) -> list[dict]:
    path = EVALS_DIR / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
