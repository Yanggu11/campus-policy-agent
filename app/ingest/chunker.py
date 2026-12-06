"""章节 → 检索单元（chunk）。规则：不跨章节；300–800 字符；相邻块重叠一句；开头带章节路径。"""
import re

from app.ingest.models import Chunk, Section
from app.ingest.privacy import scrub

LO, HI = 300, 800

_FR = {"le", "la", "les", "des", "du", "est", "et", "en", "pour", "dans", "une", "sont", "au", "aux", "vous"}
_EN = {"the", "and", "of", "to", "is", "for", "in", "are", "you", "your", "with", "be", "on", "this"}


def detect_lang(text: str, default: str) -> str:
    """文档语言是 fr+en 时逐段判断：数法语和英语常用词哪个多。单语文档直接用文档语言。"""
    if default in ("fr", "en"):
        return default
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", text.lower())
    fr, en = sum(w in _FR for w in words), sum(w in _EN for w in words)
    return "en" if en > fr else "fr"


def split_sentences(text: str) -> list[str]:
    """按句末标点切；'•' 开头的列表项也单独成句。"""
    text = re.sub(r"\s*•\s*", "\n• ", text)
    parts = re.split(r"(?<=[.!?;:])\s+|\n", text)
    return [p.strip() for p in parts if p.strip()]


def _hard_split(sentence: str, size: int = HI) -> list[str]:
    """单句超过上限时按词硬切（例如没有标点的长表格行）。"""
    words, out, buf = sentence.split(), [], ""
    for w in words:
        if len(buf) + len(w) + 1 > size and buf:
            out.append(buf)
            buf = ""
        buf = f"{buf} {w}".strip()
    return out + ([buf] if buf else [])


def pack(sentences: list[str], lo: int = LO, hi: int = HI) -> list[str]:
    """把句子装箱：攒到超过上限就封一块，下一块以上一块的最后一句开头（重叠一句）。"""
    pieces = [p for s in sentences for p in (_hard_split(s) if len(s) > hi else [s])]
    blocks, cur = [], []
    for s in pieces:
        if cur and len(" ".join(cur + [s])) > hi and len(" ".join(cur)) >= lo:
            blocks.append(" ".join(cur))
            cur = [cur[-1]] if len(cur) > 1 else []
        cur.append(s)
    if cur:
        blocks.append(" ".join(cur))
    return blocks


def chunk_section(sec: Section, doc_lang: str) -> list[Chunk]:
    body = scrub(" ".join(sec.text).strip())   # 私人邮箱换成占位符
    if not body:
        return []
    if sec.kind == "figure":                     # 图示整块保留，不拆
        blocks = [body]
    elif sec.kind == "table":                    # 表格一行一块（每行已带表头）
        blocks = [scrub(t) for t in sec.text]
    else:
        blocks = pack(split_sentences(body))
    prefix = "[" + " › ".join(sec.path[1:] or sec.path) + "] "
    chunks = []
    for i, b in enumerate(blocks):
        text = prefix + b
        chunks.append(Chunk(f"{sec.section_id}:{i}", sec.section_id, i, text,
                            detect_lang(b, doc_lang), len(text)))
    return chunks
