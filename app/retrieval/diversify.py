"""检索结果去重：让前 k 条尽量是不同的信息。

搜 "visa" 时前 5 条里真正不同的只有 3 条，名额被三种重复占掉：
同一节被切成几块都命中、同一页的法语版和英语版都命中、一份不太相关的文件反复出现。
后面接大模型生成回答时，前 k 条就是它能看到的全部材料，所以要去重。

做法（按顺序）：
1. 同一节只留一条：取最高分，把这一节命中的几块按原文顺序拼起来。
   拼接后最长 MAX_SECTION_CHARS 字：按得分从高到低挑块，放不下的丢掉，再按原文顺序拼。
   原来是先按原文顺序拼完再在生成时截前 1500 字，得分高的块排在后面就被截掉了：
   dev-043 的"8 个实验室"在一条 10737 字的结果里，检索评测算命中，生成时模型根本没看到（2026-12-10）
2. 翻译合并：两份文档互为翻译、且网页章节位置相同（#hN）时，只有具备可靠的跨语言对齐依据
   （正文长度接近，且满足标题一致、共享精确锚点或高比例同源词重叠之一）才合成一条，另一种语言记在 also_in 里；
   无法确认时保留两段，避免因网页增删小节或换序导致的错位误合并（如 cl-016#h12 与 cl-017#h12）。
   PDF 的章节 id 按标题生成，两种语言不同，暂不合并（显式段落级对齐留到后续版本）。
3. 每份文档最多 per_doc 条，避免一份文件霸榜
"""
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Callable

from app.retrieval.hits import Hit

MAX_SECTION_CHARS = 1700   # 一条结果最长多少字，生成时模型看到的就是这些；单个 chunk 最长约 1660 字，不会被截
SEP = " … "
MAX_TRANSLATION_LEN_RATIO = 1.65  # 译文长度比上限：拦截"单节并两节"粒度不等和拼接块数不对称

# 仅包含英法基础语法功能词（不含业务/校园专词），用于跨语言词干与标题规范化比对
_FUNC_WORDS = frozenset({
    "an", "as", "at", "by", "in", "my", "of", "on", "or", "to",
    "the", "and", "for", "with", "from", "into", "over", "your", "our", "this", "that", "these", "those",
    "are", "was", "were", "have", "has", "had", "will", "can", "may", "must", "not", "but", "you", "they",
    "their", "them", "what", "when", "where", "which", "how", "who", "all", "any", "more", "also", "other",
    "au", "de", "du", "en", "la", "le", "un",
    "les", "des", "une", "sur", "aux", "par", "pour", "avec", "dans", "son", "ses", "mon", "mes", "nos", "vos",
    "qui", "que", "est", "sont", "etre", "avoir", "faire", "peut", "vous", "votre", "nous", "notre", "leur", "leurs",
    "tout", "tous", "toute", "toutes", "cette", "elle", "elles", "mais", "comme", "aussi", "ainsi", "entre", "chez",
    "sous", "vers", "plus",
})
_URL_OR_EMAIL = re.compile(r"https?://\S+|\b[\w.-]+@[\w.-]+\.\w+\b", re.I)
_NUMBER = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_AMT_NUM = r"(?:\d{1,3}(?:[ \u00a0\u202f.,]\d{3})+|\d+)(?:[.,]\d+)?"
_AMT_CUR = r"(?:€|euros?\b|EUR\b|欧元)"
_AMT_SEP = r"(?:[-–—~～]|to\b|à\b|et\b|and\b|至|到)"
_AMT_RANGE_RIGHT = re.compile(rf"(?<!\d)({_AMT_NUM})\s*{_AMT_SEP}\s*(?:€\s*)?({_AMT_NUM})\s*{_AMT_CUR}", re.I)
_AMT_RANGE_LEFT = re.compile(rf"(?:€|EUR\b)\s*({_AMT_NUM})\s*{_AMT_SEP}\s*(?:€\s*)?({_AMT_NUM})(?!\d)", re.I)
_AMT_LEFT = re.compile(rf"(?:€|EUR\b)\s*({_AMT_NUM})(?!\d)", re.I)
_AMT_RIGHT = re.compile(rf"(?<!\d)({_AMT_NUM})\s*{_AMT_CUR}", re.I)


def _position(section_id: str) -> str:
    return section_id.split("#", 1)[1] if "#" in section_id else section_id


def _strip_prefix(text: str) -> str:
    """去掉 chunk 开头的 [章节路径]，拼接同一节的后续几块时用。"""
    return text.split("] ", 1)[1] if text.startswith("[") and "] " in text else text


def _fold(text: str) -> str:
    """去重音转小写 ASCII，便于跨英法比对同源词和专有名词。"""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()


def _heading_words(path: list[str]) -> list[str]:
    heading = _fold(path[-1] if path else "")
    return [w for w in re.findall(r"[a-z0-9]+", heading) if len(w) > 1 and w not in _FUNC_WORDS]


def _cognate_stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", _fold(text)) if w not in _FUNC_WORDS}


def _exact_anchors(text: str) -> set[str]:
    """语言无关的精确锚点：URL、邮箱、多位数或带分隔符的数字（金额/日期/电话/学分）。"""
    out = {"U:" + m.group(0).lower().rstrip(".,;:)\"'>") for m in _URL_OR_EMAIL.finditer(text)}
    for m in _NUMBER.finditer(text):
        num = m.group(0)
        if len(num) >= 2 or any(c in num for c in ".,:/-"):
            out.add("N:" + num.replace(",", "."))
    return out


def _norm_amount(raw: str) -> str:
    """将不同语言的金额写法规范为统一数值串（如 105,00 € / €105.00 -> 105，30 000 € / €30,000 -> 30000）。"""
    s = re.sub(r"[ \u00a0\u202f]+", "", raw)
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+", s) else s.replace(",", ".")
    elif "." in s and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    try:
        out = format(Decimal(s).normalize(), "f")
        return out.rstrip("0").rstrip(".") if "." in out else out
    except InvalidOperation:
        return s


def _amounts(text: str) -> set[str]:
    """抽取带货币单位（€ / euro / EUR / 欧元）的金额集合，含区间两侧（如 55 à 200 €、€55 to €200）。"""
    out: set[str] = set()
    for pat in (_AMT_RANGE_RIGHT, _AMT_RANGE_LEFT):
        for m in pat.finditer(text):
            out.add(_norm_amount(m.group(1)))
            out.add(_norm_amount(m.group(2)))
    for pat in (_AMT_LEFT, _AMT_RIGHT):
        for m in pat.finditer(text):
            out.add(_norm_amount(m.group(1)))
    return out


def _aligned_translation(a: Hit, b: Hit) -> bool:
    """判断同编号的英法网页章节是否具备可靠的对齐依据；无法确认时返回 False（保留两段）。

    先拦截实质金额冲突（如法文写 200€、英文写 €55 to €200），再通过经全部 18 对公开网页核验的条件判断：
    1. 若任一侧含金额且双方规范化金额集合不同，保留双方，避免合并丢失冲突信息；
    2. 正文长度比 <= 1.65（拦截单节并两节或同节拼接块数不对称）；
    3. 以下三项至少满足其一：
       - 去冠词/介词后的章节标题一致（如 Le wifi / Wi-Fi、Les résidences / Residences），且正文有词干或锚点呼应；
       - 共享 >= 2 个精确锚点且覆盖双方锚点并集的 50% 以上，并有正文词干呼应；
       - 正文共享 >= 5 个同源词干且对称 Jaccard >= 0.20（高于全量 1,033 组负样本最大值 0.1875）。
    """
    b1, b2 = _strip_prefix(a.text).strip(), _strip_prefix(b.text).strip()
    if not b1 or not b2:
        return False
    amt1, amt2 = _amounts(b1), _amounts(b2)
    if (amt1 or amt2) and amt1 != amt2:
        return False
    if max(len(b1), len(b2)) / min(len(b1), len(b2)) > MAX_TRANSLATION_LEN_RATIO:
        return False

    s1, s2 = _cognate_stems(b1), _cognate_stems(b2)
    b_shared = s1 & s2
    b_jacc = len(b_shared) / len(s1 | s2) if (s1 and s2) else 0.0

    a1, a2 = _exact_anchors(b1), _exact_anchors(b2)
    a_shared = a1 & a2

    hw1, hw2 = _heading_words(a.path), _heading_words(b.path)
    same_heading = bool(hw1 and ("".join(hw1) == "".join(hw2) or {w[:5] for w in hw1} == {w[:5] for w in hw2}))
    if same_heading and (b_jacc >= 0.10 or bool(a_shared)):
        return True

    a_jacc = len(a_shared) / len(a1 | a2) if (a1 and a2) else 0.0
    if len(a_shared) >= 2 and a_jacc >= 0.50 and b_jacc >= 0.15:
        return True

    return len(b_shared) >= 5 and b_jacc >= 0.20


def merge_sections(hits: list[Hit], max_chars: int = MAX_SECTION_CHARS) -> list[Hit]:
    by_section: dict[str, Hit] = {}
    parts: dict[str, list[Hit]] = {}
    order = []
    for h in hits:                                    # hits 已按分数从高到低
        if h.section_id not in by_section:
            by_section[h.section_id] = h
            parts[h.section_id] = [h]
            order.append(h.section_id)
        else:
            parts[h.section_id].append(h)
    for sid in order:
        if len(parts[sid]) == 1:
            continue
        best, rest = parts[sid][0], parts[sid][1:]
        chosen, total = [best], len(best.text)
        for h in rest:                                # 按得分挑，放得下才要
            extra = len(SEP) + len(_strip_prefix(h.text))
            if total + extra <= max_chars:
                chosen.append(h)
                total += extra
        best.chunk_ids = [h.chunk_id for h in chosen]
        first, *others = [h.text for h in sorted(chosen, key=lambda h: h.seq)]
        best.text = SEP.join([first] + [_strip_prefix(t) for t in others])
    return [by_section[sid] for sid in order]


def merge_translations(hits: list[Hit]) -> list[Hit]:
    kept: list[Hit] = []
    for h in hits:
        twin = next((g for g in kept
                     if h.translation_of and g.translation_of
                     and (h.translation_of == g.doc_id or g.translation_of == h.doc_id)
                     and _position(h.section_id) == _position(g.section_id)
                     and h.source_url.startswith("http") and g.source_url.startswith("http")
                     and _aligned_translation(h, g)), None)
        if twin:
            twin.also_in.append(h.citation)
        else:
            kept.append(h)
    return kept


def cap_per_doc(hits: list[Hit], per_doc: int | Callable[[str], int]) -> list[Hit]:
    count: dict[str, int] = {}
    out = []
    for h in hits:
        limit = per_doc(h.doc_id) if callable(per_doc) else per_doc
        if count.get(h.doc_id, 0) < limit:
            out.append(h)
            count[h.doc_id] = count.get(h.doc_id, 0) + 1
    return out


def diversify(hits: list[Hit], k: int, per_doc: int | Callable[[str], int] = 2) -> list[Hit]:
    return cap_per_doc(merge_translations(merge_sections(hits)), per_doc)[:k]
