"""入库、检索和追问共用校区名称。根据章节适用范围过滤，保留未限定校区的内容。"""
from __future__ import annotations

import re

CAMPUS_VILLENEUVE = "Villeneuve d'Ascq"
CAMPUS_LENS = "Lens"
CAMPUSES = (CAMPUS_VILLENEUVE, CAMPUS_LENS)

# 用于判断文本提到了哪个校区的专有地名/标识（不包含学院名，避免把面向所有校区的学院信息误限定为某校区）
_CAMPUS_PATTERNS: dict[str, re.Pattern[str]] = {
    CAMPUS_VILLENEUVE: re.compile(
        r"Villeneuve(?:[-\s]*d['’]?Ascq)?(?![A-Za-z0-9])|Cit[ée]\s+Scientifique|(?<!\d)4\s+cantons|主校区", re.I),
    CAMPUS_LENS: re.compile(
        r"(?<![A-Za-z0-9])Lens(?![A-Za-z0-9])|Souvraz|朗斯", re.I),
}


def campuses_in_text(text: str) -> list[str]:
    """返回文本中明确提到的校区（按固定顺序；没提到返回空列表）。"""
    if not text:
        return []
    return [c for c in CAMPUSES if _CAMPUS_PATTERNS[c].search(text)]


def single_campus_in_text(text: str) -> str | None:
    """文本明确且只涉及一个校区时返回该校区；未提及或同时提到多个时返回 None。"""
    found = campuses_in_text(text)
    return found[0] if len(found) == 1 else None


def question_campus(question: str) -> str | None:
    """用户问题明确指向唯一校区时返回标准名，用于检索时的校区适用性过滤。"""
    return single_campus_in_text(question)


# 校区名称/通用词在问题里用于限定适用范围；检索词只需承载实际事项（受伤、火灾、地址等），
# 否则仅重复地址的地图、药房页面会凭校区名在 BM25 里压过安全须知等真正说明流程的段落。
_SCOPE_TERMS_RE = re.compile(
    r"Villeneuve[-\s]*d['’]?Ascq|Villeneuve(?![A-Za-z0-9])|Cit[ée]\s+Scientifique|(?<!\d)4\s+cantons"
    r"|(?<![A-Za-z0-9])Lens(?![A-Za-z0-9])|(?<![A-Za-z0-9])campus(?![A-Za-z0-9])|主校区|朗斯",
    re.I,
)


def strip_campus_terms(text: str) -> str:
    """从 BM25 检索词中去掉校区名/通用词（校区条件已由 scope 过滤负责）。"""
    cleaned = re.sub(r"\s+", " ", _SCOPE_TERMS_RE.sub(" ", text)).strip()
    return cleaned or text
