"""分词：BM25 的效果一大半取决于"词"怎么切（见学习库 概念/BM25.md 第四节）。

- 法语：小写 → 拆省略形式（l'absence → absence）→ 去停用词 → Snowball 词干化（rattrapages → rattrapag）→ 去重音
- 英语：小写 → 去停用词 → Snowball 词干化 → 去重音
- 中文：jieba 分词（不做词干化）
- 带连字符的词（VLS-TS）同时保留整体和各部分
文档按自己的语言处理；查询语言未知，同时走法语和英语两套规则，结果合并。
"""
import re
import unicodedata

import jieba
import snowballstemmer

jieba.setLogLevel(60)  # 关掉 jieba 首次加载词典时的日志

_STEM = {"fr": snowballstemmer.stemmer("french"), "en": snowballstemmer.stemmer("english")}

STOP = {
    "fr": set("le la les un une des du de d l au aux et ou en dans sur pour par avec sans ce ces cet cette "
              "est sont être a ont il elle ils elles on se sa son ses leur leurs qui que quoi dont où ne pas "
              "plus ou y à été être lors ainsi tout tous toute toutes".split()),
    "en": set("the a an and or of to in on for by with without is are be been was were it its this that "
              "these those as at from your you their they we our not no can may must will which who".split()),
}
_ZH_STOP = set("的 了 和 是 在 有 吗 呢 么 什么 怎么 如何 哪些 需要 可以 我 你 吧 啊".split())

_ELISION = re.compile(r"\b(?:[ldjmnstc]|qu)['’]", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9àâäçéèêëîïôöûùüÿœæ]+(?:[-+][a-z0-9àâäçéèêëîïôöûùüÿœæ]*)*")
_CJK = re.compile(r"[一-鿿]+")


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _latin_tokens(text: str, lang: str) -> list[str]:
    text = _ELISION.sub(" ", text.lower())
    out = []
    for w in _WORD.findall(text):
        compound = bool(re.search(r"[-+]", w))
        parts = [w] + ([p for p in re.split(r"[-+]", w) if p] if compound else [])
        for p in parts:
            if p in STOP[lang] or (len(p) < 2 and not p.isdigit()):
                continue
            # 缩写和编号不做词干化：法语词干器会把 VLS-TS 砍成 vls-t、vl、t
            keep = compound or len(p) <= 3 or not p.isalpha()
            out.append(strip_accents(p if keep else _STEM[lang].stemWord(p)))
    return out


def _cjk_tokens(text: str) -> list[str]:
    return [t for seg in _CJK.findall(text) for t in jieba.lcut(seg) if t.strip() and t not in _ZH_STOP]


def tokenize_doc(text: str, lang: str) -> list[str]:
    """文档（chunk）分词：lang 是这一块的语言，fr 或 en。"""
    return _latin_tokens(text, lang) + _cjk_tokens(text)


def tokenize_query(text: str) -> list[str]:
    """查询分词：不知道语言，法语和英语规则都走一遍，去重后合并；中文部分用 jieba。"""
    seen, out = set(), []
    for t in _latin_tokens(text, "fr") + _latin_tokens(text, "en") + _cjk_tokens(text):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out
