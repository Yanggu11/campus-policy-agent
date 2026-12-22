"""T12 通用条件与版本对齐核验（纯代码，零模型调用）。

设计原则：
1. 仅使用正常线上流程可获取的信息：用户问题、可选会话条件、回答正文、所引证据正文与出处/版本元数据。
2. 不硬编码文档编号、具体学院名、具体日期或样本答案；组织/学院/校区/栏目等区分项全部从证据结构与问题中动态发现。
3. 兼容项目实际表格与校历输出格式：
   - 纵表管道行（`A | B | C | 值`）；
   - 项目实际 PDF 解析出的横向键值表格行（`列1: 事项 | 项目A: 日期1 (Year 3) 日期2 (Year 4) | 项目B: 日期3 (Year 3, 4 & 5)`）；
   - 同节合并分隔符（` … `）与多行换行拼接；
   - 项目符号键值校历及无冒号短日期校历行。
4. 通用准确性保障：
   - 多实体/多学院归属：剥离 citation 与前缀中的多列并列路径，按记录自身条件计算区分度，防止共享表头污染单条记录；
   - 模糊日期（月初/月中/月底及英法对应表达）：核对月份、时段与年份，不因仅年份一致而误判支持；
   - 区分四类状态：supported（全部核实）、partial（部分核实，保留未核实明细）、mismatch（明确冲突）、indeterminate（无法判断）；
   - 冲突建议保护：仅当存在同时满足全部已激活条件的可靠适用记录时才给建议值，否则只报冲突不给猜测日期。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.ingest.chunker import detect_lang
from app.retrieval.versioning import target_year
from app.verify import (
    Issue,
    Sentence,
    _ABSENT,
    _MARK,
    _MONTHS,
    _MON,
    _clean,
    _source_text,
    extract,
    split_sentences,
)

# ---------- 1. 增强精确日期与模糊日期抽取 ----------

_L_BOUND = r"(?<![A-Za-zÀ-ÿ])"
_R_BOUND = r"(?![A-Za-zÀ-ÿ])"

_FULL_DATE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\d)((?:19|20)\d{2})-(\d{2})-(\d{2})(?!\d)"), "iso"),
    (re.compile(r"(?<!\d)((?:19|20)\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]"), "zh_y"),
    (re.compile(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]"), "zh"),
    (
        re.compile(
            rf"(?<!\d)(\d{{1,2}})(?:er|st|nd|rd|th)?\s+(?:of\s+)?({_MON})\.?"
            rf"(?:{_R_BOUND})(?:[\s,]+((?:19|20)\d{{2}})(?!\d))?",
            re.I,
        ),
        "dm",
    ),
    (
        re.compile(
            rf"{_L_BOUND}({_MON})\.?\s+(\d{{1,2}})(?:er|st|nd|rd|th)?(?!\d)"
            rf"(?:[\s,]+((?:19|20)\d{{2}})(?!\d))?",
            re.I,
        ),
        "md",
    ),
    (re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/((?:19|20)?\d{2})(?![\d/])"), "dmy"),
    (re.compile(r"(?<![\d/])(\d{2})/(\d{2})(?![\d/])"), "dm_num"),
]

_COMPACT_DAYS_NUM = re.compile(
    r"(?<![\d/])(\d{1,2})\s*(?:&|et|and|,|-|–|au|to)\s*(\d{1,2})/(\d{1,2})/((?:19|20)?\d{2})(?![\d/])",
    re.I,
)
_COMPACT_DAYS_MON = re.compile(
    rf"(?<!\d)(\d{{1,2}})\s*(?:&|et|and|,|-|–|au|to)\s*(\d{{1,2}})(?:er|st|nd|rd|th)?\s+({_MON})\.?"
    rf"(?:{_R_BOUND})(?:[\s,]+((?:19|20)\d{{2}})(?!\d))?",
    re.I,
)
_AY_RE = re.compile(r"(?<!\d)(20\d{2})\s*[-/–]\s*((?:20)?\d{2})(?!\d)")

# 模糊日期（月初/月中/月底及英法对应表达，或仅含月份+年份）
_FUZZY_EN_FR_RE = re.compile(
    rf"(?:(?P<p_early>{_L_BOUND}(?:early|beginning\s+of|start\s+of|d[ée]but(?:\s+(?:de|d'))?){_R_BOUND})|"
    rf"(?P<p_mid>{_L_BOUND}(?:mid(?:-|\s+)|middle\s+of|mi-|milieu(?:\s+(?:de|d'))?){_R_BOUND})|"
    rf"(?P<p_late>{_L_BOUND}(?:end\s+of|late|fin(?:\s+(?:de|d'))?){_R_BOUND}))"
    rf"\s*(?P<mon>{_MON})\.?(?:{_R_BOUND})(?:[\s,]+(?P<yr>(?:19|20)\d{{2}})(?!\d))?",
    re.I,
)
_FUZZY_MONTH_YEAR_EN_FR_RE = re.compile(
    rf"{_L_BOUND}(?P<mon>{_MON})\.?(?:{_R_BOUND})[\s,]+(?P<yr>(?:19|20)\d{{2}})(?!\d)",
    re.I,
)
_FUZZY_ZH_RE = re.compile(
    r"(?:(?<!\d)(?P<yr>(?:19|20)\d{2})\s*年\s*)?(?P<mon>1[0-2]|0?[1-9])\s*月\s*"
    r"(?:(?P<p_early>初|上旬)|(?P<p_mid>中|中旬)|(?P<p_late>底|末|下旬))",
)
_FUZZY_ZH_MY_RE = re.compile(
    r"(?<!\d)(?P<yr>(?:19|20)\d{2})\s*年\s*(?P<mon>1[0-2]|0?[1-9])\s*月(?!\s*\d)",
)


@dataclass(frozen=True)
class DateVal:
    day: int
    month: int
    year: int | None = None

    def matches(self, other: "DateVal") -> bool:
        if self.day != other.day or self.month != other.month:
            return False
        if self.year is not None and other.year is not None:
            return self.year == other.year
        return True


@dataclass(frozen=True)
class FuzzyDateVal:
    month: int
    period: str | None = None   # "early" / "mid" / "late" / None
    year: int | None = None

    def matches(self, other: "FuzzyDateVal") -> bool:
        if self.month != other.month:
            return False
        if self.year is not None and other.year is not None and self.year != other.year:
            return False
        # 双方都有时段时必须一致；一方有时段另一方无时段时，不能确认支持
        if self.period != other.period:
            return False
        return True

    def conflicts_with(self, other: "FuzzyDateVal") -> bool:
        if self.month != other.month:
            return True
        if self.year is not None and other.year is not None and self.year != other.year:
            return True
        if self.period is not None and other.period is not None and self.period != other.period:
            return True
        return False


def _norm_year(y: str | None) -> int | None:
    if not y:
        return None
    yi = int(y)
    return 2000 + yi if yi < 100 else yi


def extract_dates(text: str) -> list[tuple[str, DateVal, int, int]]:
    """抽取文本中所有精确到日的日期（保留可选年份），返回 [(raw, DateVal, start, end)]。"""
    cleaned = _clean(text)
    out: list[tuple[str, DateVal, int, int]] = []
    occupied: list[tuple[int, int]] = []

    def overlaps(a: int, b: int) -> bool:
        return any(not (b <= oa or a >= ob) for oa, ob in occupied)

    for pat, kind in _FULL_DATE_PATTERNS:
        for m in pat.finditer(cleaned):
            a, b = m.span()
            if overlaps(a, b):
                continue
            y: int | None = None
            if kind in ("iso", "zh_y"):
                y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            elif kind == "zh":
                mo, d = int(m.group(1)), int(m.group(2))
            elif kind == "dm":
                d, mo, y = int(m.group(1)), _MONTHS[m.group(2).lower().rstrip(".")], _norm_year(m.group(3))
            elif kind == "md":
                mo, d, y = _MONTHS[m.group(1).lower().rstrip(".")], int(m.group(2)), _norm_year(m.group(3))
            elif kind == "dmy":
                d, mo, y = int(m.group(1)), int(m.group(2)), _norm_year(m.group(3))
            else:
                d, mo = int(m.group(1)), int(m.group(2))
            if 1 <= d <= 31 and 1 <= mo <= 12:
                occupied.append((a, b))
                out.append((m.group(0).strip(), DateVal(d, mo, y), a, b))

    for m in _COMPACT_DAYS_NUM.finditer(cleaned):
        d1, mo, y = int(m.group(1)), int(m.group(3)), _norm_year(m.group(4))
        if 1 <= d1 <= 31 and 1 <= mo <= 12:
            dv = DateVal(d1, mo, y)
            if not any(x[1] == dv for x in out):
                out.append((m.group(1), dv, m.start(1), m.end(1)))
    for m in _COMPACT_DAYS_MON.finditer(cleaned):
        d1, mo, y = int(m.group(1)), _MONTHS[m.group(3).lower().rstrip(".")], _norm_year(m.group(4))
        if 1 <= d1 <= 31 and 1 <= mo <= 12:
            dv = DateVal(d1, mo, y)
            if not any(x[1] == dv for x in out):
                out.append((m.group(1), dv, m.start(1), m.end(1)))

    out.sort(key=lambda x: x[2])
    return out


def extract_fuzzy_dates(
    text: str,
    exclude_spans: list[tuple[int, int]] | None = None,
) -> list[tuple[str, FuzzyDateVal, int, int]]:
    """抽取中/英/法模糊日期（月初/月中/月底或仅含月+年），自动避开精确日期区间。"""
    cleaned = _clean(text)
    occupied: list[tuple[int, int]] = list(exclude_spans or [])
    if exclude_spans is None:
        occupied.extend((a, b) for _, _, a, b in extract_dates(cleaned))
    out: list[tuple[str, FuzzyDateVal, int, int]] = []

    def overlaps(a: int, b: int) -> bool:
        return any(not (b <= oa or a >= ob) for oa, ob in occupied)

    for m in _FUZZY_EN_FR_RE.finditer(cleaned):
        a, b = m.span()
        if overlaps(a, b):
            continue
        period = "early" if m.group("p_early") else ("mid" if m.group("p_mid") else "late")
        mo = _MONTHS[m.group("mon").lower().rstrip(".")]
        yr = _norm_year(m.group("yr"))
        occupied.append((a, b))
        out.append((m.group(0).strip(), FuzzyDateVal(mo, period, yr), a, b))

    for m in _FUZZY_ZH_RE.finditer(cleaned):
        a, b = m.span()
        if overlaps(a, b):
            continue
        period = "early" if m.group("p_early") else ("mid" if m.group("p_mid") else "late")
        mo = int(m.group("mon"))
        yr = _norm_year(m.group("yr"))
        occupied.append((a, b))
        out.append((m.group(0).strip(), FuzzyDateVal(mo, period, yr), a, b))

    for m in _FUZZY_MONTH_YEAR_EN_FR_RE.finditer(cleaned):
        a, b = m.span()
        if overlaps(a, b):
            continue
        mo = _MONTHS[m.group("mon").lower().rstrip(".")]
        yr = _norm_year(m.group("yr"))
        occupied.append((a, b))
        out.append((m.group(0).strip(), FuzzyDateVal(mo, None, yr), a, b))

    for m in _FUZZY_ZH_MY_RE.finditer(cleaned):
        a, b = m.span()
        if overlaps(a, b):
            continue
        mo = int(m.group("mon"))
        yr = _norm_year(m.group("yr"))
        occupied.append((a, b))
        out.append((m.group(0).strip(), FuzzyDateVal(mo, None, yr), a, b))

    out.sort(key=lambda x: x[2])
    return out


def _academic_years_in(text: str) -> list[str]:
    out: list[str] = []
    for m in _AY_RE.finditer(text or ""):
        y1 = int(m.group(1))
        y2_raw = m.group(2)
        y2 = int(y2_raw) if len(y2_raw) == 4 else (y1 // 100) * 100 + int(y2_raw)
        if y2 == y1 + 1:
            ay = f"{y1}-{y2 % 100:02d}"
            if ay not in out:
                out.append(ay)
    return out


def _extract_answer_claims(sent_raw: str) -> list[tuple[str, str, Any, int]]:
    """抽取回答单句中需要核验的结论值：(kind, raw, val, pos)。"""
    masked = _MARK.sub(lambda m: " " * len(m.group(0)), sent_raw)
    cleaned = _clean(masked)
    claims: list[tuple[str, str, Any, int]] = []
    date_spans: list[tuple[int, int]] = []

    for raw, dv, a, b in extract_dates(cleaned):
        claims.append(("dates", raw, dv, a))
        date_spans.append((a, b))

    fuzzy_spans: list[tuple[int, int]] = []
    for raw, fdv, a, b in extract_fuzzy_dates(cleaned, exclude_spans=date_spans):
        claims.append(("fuzzy_dates", raw, fdv, a))
        fuzzy_spans.append((a, b))

    ay_spans = [m.span() for m in _AY_RE.finditer(cleaned)]
    grade_spans = [
        m.span()
        for m in re.finditer(
            r"(?:[1-5]\s*年级|(?<![A-Za-z0-9])Year\s*[1-5](?![A-Za-z0-9])|(?<![A-Za-z0-9])[1-5]A(?![A-Za-z0-9]))",
            cleaned,
            re.I,
        )
    ]
    blocked = date_spans + fuzzy_spans + ay_spans + grade_spans

    def in_blocked(pos: int) -> bool:
        return any(a <= pos < b for a, b in blocked)

    base = extract(masked, strict=True)
    for kind, raw, val, pos in base.checked:
        if kind == "dates" or in_blocked(pos):
            continue
        claims.append((kind, raw, val, pos))

    claims.sort(key=lambda x: x[3])
    return claims


# ---------- 2. 通用语义条件维度（跨院校通用，不硬编码学院/校区/文档编号） ----------

_SEMESTER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("autumn", re.compile(rf"(?:秋季学期|秋学期|秋季|秋天|{_L_BOUND}(?:autumn|fall|automne){_R_BOUND})", re.I)),
    ("spring", re.compile(rf"(?:春季学期|春学期|春季|春天|{_L_BOUND}(?:spring|printemps){_R_BOUND})", re.I)),
]

_GRADE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("1", re.compile(rf"(?:一年级|1\s*年级|大一|{_L_BOUND}(?:year\s*1|1st\s+year|1A|1(?:re|ère|e|ème)\s+ann[ée]e|G1|L1){_R_BOUND})", re.I)),
    ("2", re.compile(rf"(?:二年级|2\s*年级|大二|{_L_BOUND}(?:year\s*2|2nd\s+year|2A|2(?:e|ème)\s+ann[ée]e|G2|L2){_R_BOUND})", re.I)),
    ("3", re.compile(rf"(?:三年级|3\s*年级|大三|{_L_BOUND}(?:year\s*3|3rd\s+year|3A|3(?:e|ème)\s+ann[ée]e|G3|L3){_R_BOUND})", re.I)),
    ("4", re.compile(rf"(?:四年级|4\s*年级|大四|{_L_BOUND}(?:year\s*4|4th\s+year|4A|4(?:e|ème)\s+ann[ée]e){_R_BOUND})", re.I)),
    ("5", re.compile(rf"(?:五年级|5\s*年级|{_L_BOUND}(?:year\s*5|5th\s+year|5A|5(?:e|ème)\s+ann[ée]e){_R_BOUND})", re.I)),
]

_GRADE_LIST_EN_RE = re.compile(
    rf"{_L_BOUND}(?:years?|ann[ée]es?)\s*([1-5](?:\s*(?:,|&|and|et|/|-|–)\s*[1-5])+)(?!\d)",
    re.I,
)
_GRADE_LIST_ZH_RE = re.compile(r"([1-5](?:\s*[、,，&和及至\-–]\s*[1-5])+)\s*年级")

_SEMESTER_NUM_RE = re.compile(
    rf"(?:第\s*(10|[1-9])\s*学期|{_L_BOUND}(?:semesters?|semestres?)\s*(10|[1-9])(?!\d)|{_L_BOUND}S(10|[1-9])(?![A-Za-z0-9]))",
    re.I,
)

_EVENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("nomination", re.compile(rf"(?:提名|{_L_BOUND}nominat\w*{_R_BOUND})", re.I)),
    ("application", re.compile(rf"(?:申请|报名|{_L_BOUND}(?:application|apply|candidature|postul\w*){_R_BOUND})", re.I)),
    ("result", re.compile(rf"(?:公布结果|结果公布|录取结果|通知结果|结果通知|{_L_BOUND}(?:results?\s+(?:will\s+be\s+)?communicated|admission\s+results?|r[ée]sultats?|notification){_R_BOUND})", re.I)),
    ("start", re.compile(rf"(?:开学|开课|开始|{_L_BOUND}(?:start\w*|begin\w*|commenc\w*|d[ée]but\w*|rentr[ée]e){_R_BOUND})", re.I)),
    ("end", re.compile(rf"(?:结束|结课|{_L_BOUND}(?:end(?:s|ing)?|finish\w*|fin\b|termin\w*){_R_BOUND})", re.I)),
    ("exam", re.compile(rf"(?:考试|统考|期末考|补考|{_L_BOUND}(?:exam\w*|examen\w*|contr[ôo]les?\s+bloqu[ée]s?|rattrapage|partiels?){_R_BOUND})", re.I)),
    ("vacation", re.compile(rf"(?:假期|放假|休假|{_L_BOUND}(?:vacances?|holidays?|break){_R_BOUND})", re.I)),
    ("orientation", re.compile(rf"(?:迎新|报到|注册|{_L_BOUND}(?:orientation|welcome\s+week|int[ée]gration|accueil|registration|inscription){_R_BOUND})", re.I)),
    ("jury", re.compile(rf"(?:评审会|答辩|{_L_BOUND}(?:jury|soutenance|defense|defence){_R_BOUND})", re.I)),
]

_CONCEPT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("master", re.compile(rf"(?:硕士|研究生|{_L_BOUND}mast[èe]res?|{_L_BOUND}masters?{_R_BOUND})", re.I)),
    ("elective", re.compile(rf"(?:选修课|选修|{_L_BOUND}(?:electives?|[ée]lectifs?|optionnels?){_R_BOUND})", re.I)),
    ("french_lang", re.compile(rf"(?:法语课|法语|{_L_BOUND}(?:french(?:\s+language)?|fran[çc]ais|fle){_R_BOUND})", re.I)),
    ("research_project", re.compile(rf"(?:研究项目|科研项目|{_L_BOUND}(?:research\s+project|projet\s+de\s+recherche){_R_BOUND})", re.I)),
    ("common_core", re.compile(rf"(?:核心课|必修课|公共课|{_L_BOUND}(?:common\s+core|tronc\s+commun|compulsory|mandatory){_R_BOUND})", re.I)),
    ("internship", re.compile(rf"(?:实习|{_L_BOUND}(?:internship|stage){_R_BOUND})", re.I)),
    ("defibrillator", re.compile(rf"(?:除颤器|{_L_BOUND}(?:d[ée]fibrillateur|defibrillator){_R_BOUND})", re.I)),
    ("tuition", re.compile(rf"(?:学费|{_L_BOUND}(?:tuition|frais\s+de\s+scolarit[ée]){_R_BOUND})", re.I)),
    ("housing", re.compile(rf"(?:宿舍|住宿|{_L_BOUND}(?:housing|accommodation|logement|r[ée]sidence){_R_BOUND})", re.I)),
    ("toussaint", re.compile(rf"(?:万圣节|{_L_BOUND}(?:toussaint|all\s+saints){_R_BOUND})", re.I)),
    ("christmas", re.compile(rf"(?:圣诞|{_L_BOUND}(?:no[ëe]l|christmas){_R_BOUND})", re.I)),
    ("winter", re.compile(rf"(?:寒假|冬季|{_L_BOUND}(?:hiver|winter){_R_BOUND})", re.I)),
    ("easter_spring_break", re.compile(rf"(?:复活节|春假|{_L_BOUND}(?:p[âa]ques|easter|vacances\s+de\s+printemps|spring\s+break){_R_BOUND})", re.I)),
    ("retake_exam", re.compile(rf"(?:补考|重考|{_L_BOUND}(?:rattrapages?|resits?|retakes?|seconde\s+session){_R_BOUND})", re.I)),
]

_STOP_TOKENS = frozenset({
    "the", "and", "for", "from", "with", "that", "this", "are", "was", "will", "not", "all",
    "of", "in", "on", "at", "to", "by", "or", "be", "is", "as", "an", "it", "its",
    "de", "du", "la", "le", "les", "des", "et", "en", "au", "aux", "pour", "par", "sur",
    "dans", "avec", "sans", "est", "un", "une", "se", "ce", "cette", "ces", "son", "sa",
    "ses", "leur", "leurs", "qui", "que", "where", "when", "what", "which", "who", "how",
    "semester", "semestre", "autumn", "spring", "fall", "automne", "printemps",
    "start", "end", "begin", "beginning", "debut", "rentree", "fin", "deadline", "date", "dates",
    "nomination", "application", "candidature", "results", "result", "communicated", "applicants",
    "before", "after", "until", "between", "during", "year", "years", "annee", "annees",
    "academic", "universitaire", "calendar", "calendrier", "tableau", "table", "early", "late",
    "mid", "middle", "milieu", "notice", "registration",
    "ects", "credits", "credit", "hours", "hour", "heures", "heure", "weeks", "week", "semaines",
    "days", "day", "jours", "jour", "months", "month", "mois", "eur", "euro", "euros",
    "courses", "course", "cours", "programme", "programmes", "program", "programs", "language",
    "fact", "sheet", "guide", "page", "doc", "pdf", "eng", "fra", "fr", "en", "zh", "example",
    "presentation", "consignes", "generales", "securite", "security", "safety", "welcome",
    "international", "students", "student", "etudiants", "etudiant", "exchange", "echange",
    "sept", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "janvier", "fevrier", "mars", "avril", "mai", "juin",
    "juillet", "aout", "septembre", "octobre", "novembre", "decembre",
    "first", "second", "third", "fourth", "fifth", "one", "two", "three", "four", "five",
})

_ENTITY_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9]*(?:-[A-Za-zÀ-ÿ0-9]+)*(?![A-Za-z0-9])")


def _fold_ascii(s: str) -> str:
    table = str.maketrans("éèêëàâäîïôöùûüçÉÈÊËÀÂÄÎÏÔÖÙÛÜÇ", "eeeeaaaiioouuucEEEEAAAIIOOUUUC")
    return s.translate(table).lower()


def _extract_entity_tokens(text: str) -> set[str]:
    """从文本中动态抽取拉丁/字母数字实体词项（不硬编码学院/校区名）。"""
    tokens: set[str] = set()
    for m in _ENTITY_TOKEN_RE.finditer(text or ""):
        raw = m.group(0)
        low = _fold_ascii(raw)
        if len(low) < 2 or low in _STOP_TOKENS:
            continue
        if re.fullmatch(r"\d+(?:st|nd|rd|th|er|re|e|eme)", low):
            continue
        if re.fullmatch(r"p\d+", low):
            continue
        tokens.add(low)
        if "-" in low:
            compact = low.replace("-", "")
            if len(compact) >= 3 and compact not in _STOP_TOKENS:
                tokens.add(compact)
    return tokens


def _expand_grade_list(expr: str) -> set[str]:
    out: set[str] = set()
    for m in re.finditer(r"([1-5])\s*(?:-|–|至)\s*([1-5])", expr):
        a, b = int(m.group(1)), int(m.group(2))
        if a <= b:
            out.update(str(x) for x in range(a, b + 1))
    for d in re.findall(r"[1-5]", expr):
        out.add(d)
    return out


@dataclass
class Conditions:
    academic_years: set[str] = field(default_factory=set)
    semesters: set[str] = field(default_factory=set)
    semester_nums: set[str] = field(default_factory=set)
    grades: set[str] = field(default_factory=set)
    events: set[str] = field(default_factory=set)
    concepts: set[str] = field(default_factory=set)
    entities: set[str] = field(default_factory=set)

    def has_any(self) -> bool:
        return bool(
            self.academic_years
            or self.semesters
            or self.semester_nums
            or self.grades
            or self.events
            or self.concepts
            or self.entities
        )


def extract_conditions(text: str, extra: dict[str, Any] | None = None) -> Conditions:
    """从问题、句子或证据条目中抽取通用条件维度。

    学年仅抽取显式 YYYY-YY / YYYY/YYYY 表达（_academic_years_in），
    避免把 2026-27 学年延续至 2027 年 9 月的结课日期误推断为 2027-28 学年。
    """
    c = Conditions()
    s = text or ""
    c.academic_years.update(_academic_years_in(s))
    for val, pat in _SEMESTER_PATTERNS:
        if pat.search(s):
            c.semesters.add(val)
    for m in _SEMESTER_NUM_RE.finditer(s):
        num = m.group(1) or m.group(2) or m.group(3)
        if num:
            c.semester_nums.add(num)
    for val, pat in _GRADE_PATTERNS:
        if pat.search(s):
            c.grades.add(val)
    for m in _GRADE_LIST_EN_RE.finditer(s):
        c.grades.update(_expand_grade_list(m.group(1)))
    for m in _GRADE_LIST_ZH_RE.finditer(s):
        c.grades.update(_expand_grade_list(m.group(1)))
    for val, pat in _EVENT_PATTERNS:
        if pat.search(s):
            c.events.add(val)
    for val, pat in _CONCEPT_PATTERNS:
        if pat.search(s):
            c.concepts.add(val)
    c.entities.update(_extract_entity_tokens(s))

    if extra:
        if extra.get("academic_year"):
            c.academic_years.add(str(extra["academic_year"]))
        if extra.get("semester") in ("autumn", "spring"):
            c.semesters.add(str(extra["semester"]))
        if extra.get("year_of_study"):
            c.grades.add(str(extra["year_of_study"]))
        if extra.get("school"):
            c.entities.update(_extract_entity_tokens(str(extra["school"])))
            for val, pat in _CONCEPT_PATTERNS:
                if pat.search(str(extra["school"])):
                    c.concepts.add(val)
        if extra.get("campus"):
            c.entities.update(_extract_entity_tokens(str(extra["campus"])))
    return c


# ---------- 3. 证据结构化解析（纵表 / 横向键值表 / 同节合并 / 校历列表） ----------

_PREFIX_BRACKET_RE = re.compile(r"^\[([^\]]+)\]\s*")
_BULLET_SPLIT_RE = re.compile(r"\s*[•▪●◦]\s*")
_KV_LINE_RE = re.compile(r"^([^:：]{1,90})[:：]\s*(.+)$")
_KV_CELL_RE = re.compile(r"^([^:：]{1,60})[:：]\s*(.*)$")
_ROW_LABEL_KEY_RE = re.compile(r"^(?:列\s*\d+|col(?:umn)?\s*\d+|item|event|rubrique|ligne|row)$", re.I)
_PAREN_ITEM_RE = re.compile(r"([^()]+?)\(\s*([^()]+?)\s*\)")
_MERGE_SEP_RE = re.compile(r"\s+…\s+")
_TABLE_BANNER_SEGMENT_RE = re.compile(r"(?:^|[·›|])\s*(?:tableau|table)\s*[:：][^·›\]]*", re.I)


@dataclass
class EvidenceRecord:
    source_n: int
    raw_text: str
    context_header: str
    citation: str
    structured: bool
    label_text: str
    value_text: str
    dates: list[DateVal]
    fuzzy_dates: list[FuzzyDateVal]
    values: Any
    cond: Conditions
    own_entities: set[str] = field(default_factory=set)   # 仅来自记录自身 label/context_header，避免共享 citation 污染


def _is_header_like_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90:
        return False
    if extract_dates(s) or extract_fuzzy_dates(s):
        return False
    v = extract(s, strict=True)
    if v.times or v.phones or v.emails or v.urls:
        return False
    if any(k == "numbers" and len(raw) >= 3 for k, raw, _, _ in v.checked):
        return False
    if re.search(r"[A-Za-zÀ-ÿ\u4e00-\u9fff]{2,}", s):
        return True
    if _SEMESTER_NUM_RE.search(s):
        return True
    return any(pat.search(s) for _, pat in _GRADE_PATTERNS)


def _is_table_header_row(cells: list[str]) -> bool:
    joined = " ".join(cells)
    return not extract_dates(joined) and not extract_fuzzy_dates(joined) and not re.search(r"\d", joined)


def _is_table_banner_prefix(prefix: str) -> bool:
    """识别形如 `CREDIT SYSTEM › Tableau : 列1 / ColA / ColB / ColC` 的整表列名路径前缀。"""
    if not prefix:
        return False
    low = prefix.lower()
    if ("tableau" in low or "table :" in low or "table:" in low) and prefix.count("/") >= 1:
        return True
    # 通用兜底：若路径段中用 "/" 并列了 >=3 个独立短列名（多学院/多列标题），不作为单行上下文
    if prefix.count("/") >= 2:
        slash_parts = [p.strip() for p in prefix.split("/") if p.strip()]
        if len(slash_parts) >= 3 and all(len(p) <= 40 for p in slash_parts):
            return True
    return False


def _sanitize_citation_for_cond(citation: str) -> str:
    """剥离 citation 中包含多列/多学院并列清单的 `Tableau : A / B / C` 片段，保留文档名与学年。"""
    if not citation:
        return ""
    cleaned = _TABLE_BANNER_SEGMENT_RE.sub("", citation)
    parts = [p.strip() for p in re.split(r"[·›]", cleaned) if p.strip()]
    kept = [p for p in parts if not _is_table_banner_prefix(p)]
    return " · ".join(kept)


class _HeaderTracker:
    """按语义维度维护当前分组上下文，避免后续新学期/新年级标题与旧标题混在一起。"""

    def __init__(self) -> None:
        self.slots: dict[str, str] = {}

    def push(self, header: str) -> None:
        h = header.strip()
        if not h or _is_table_banner_prefix(h):
            return
        hc = extract_conditions(h)
        placed = False
        if hc.semesters:
            self.slots["semester"] = h
            placed = True
        if hc.semester_nums:
            self.slots["semester_num"] = h
            placed = True
        if hc.grades:
            self.slots["grade"] = h
            placed = True
        if hc.academic_years:
            self.slots["academic_year"] = h
            placed = True
        if hc.entities and not placed:
            self.slots["entity"] = h
            placed = True
        if not placed:
            self.slots["other"] = h

    def text(self) -> str:
        return " | ".join(dict.fromkeys(self.slots.values()))


def _build_record(
    source_n: int,
    raw_text: str,
    context_header: str,
    citation: str,
    *,
    structured: bool,
    label_text: str,
    value_text: str,
) -> EvidenceRecord:
    safe_cit = _sanitize_citation_for_cond(citation)
    own_text = f"{context_header}\n{label_text}"
    full_for_cond = f"{safe_cit}\n{own_text}"
    cond = extract_conditions(full_for_cond)
    own_entities = _extract_entity_tokens(own_text)
    if structured:
        cond.events = extract_conditions(label_text).events
    val_scope = f"{label_text} {value_text}" if not structured else value_text
    exact_matches = extract_dates(val_scope)
    dates = [dv for _, dv, _, _ in exact_matches]
    exact_spans = [(a, b) for _, _, a, b in exact_matches]
    fuzzy_dates = [fdv for _, fdv, _, _ in extract_fuzzy_dates(val_scope, exclude_spans=exact_spans)]
    if not dates and not fuzzy_dates and structured:
        raw_exact = extract_dates(raw_text)
        dates = [dv for _, dv, _, _ in raw_exact]
        fuzzy_dates = [fdv for _, fdv, _, _ in extract_fuzzy_dates(raw_text, exclude_spans=[(a, b) for _, _, a, b in raw_exact])]
    vals = extract(value_text if structured else raw_text, strict=False)
    return EvidenceRecord(
        source_n=source_n,
        raw_text=raw_text,
        context_header=context_header,
        citation=citation,
        structured=structured,
        label_text=label_text,
        value_text=value_text,
        dates=dates,
        fuzzy_dates=fuzzy_dates,
        values=vals,
        cond=cond,
        own_entities=own_entities,
    )


def _expand_wide_kv_row(
    n: int,
    cells: list[str],
    ctx_hdr: str,
    citation: str,
) -> list[EvidenceRecord]:
    """展开横向键值表格行，完全数据驱动，不写死任何学院/项目列名。"""
    kv_pairs: list[tuple[str, str]] = []
    for cell in cells:
        m = _KV_CELL_RE.match(cell.strip())
        if not m:
            return []
        kv_pairs.append((m.group(1).strip(), m.group(2).strip()))

    row_labels: list[str] = []
    data_cols: list[tuple[str, str]] = []
    for idx, (k, v) in enumerate(kv_pairs):
        if _ROW_LABEL_KEY_RE.match(k):
            if v:
                row_labels.append(v)
        elif (
            idx == 0
            and not extract_dates(v)
            and not extract_fuzzy_dates(v)
            and any(extract_dates(ov) or extract_fuzzy_dates(ov) or re.search(r"\d", ov) for _, ov in kv_pairs[1:])
        ):
            if v:
                row_labels.append(v)
        else:
            data_cols.append((k, v))

    if not data_cols:
        return []

    row_label_str = " | ".join(row_labels)
    records: list[EvidenceRecord] = []

    for col_name, col_val in data_cols:
        if not col_val:
            continue
        paren_matches = list(_PAREN_ITEM_RE.finditer(col_val))
        expanded_sub = False
        if paren_matches:
            sub_records: list[EvidenceRecord] = []
            for pm in paren_matches:
                item_val = pm.group(1).strip(" ;,•-")
                paren_cond = pm.group(2).strip()
                if not item_val:
                    continue
                pc = extract_conditions(paren_cond)
                if pc.grades or pc.semesters or pc.semester_nums or pc.academic_years or pc.events:
                    label_parts = [p for p in (row_label_str, col_name, paren_cond) if p]
                    sub_records.append(
                        _build_record(
                            n,
                            f"{col_name}: {pm.group(0).strip()}",
                            ctx_hdr,
                            citation,
                            structured=True,
                            label_text=" | ".join(label_parts),
                            value_text=item_val,
                        )
                    )
            if sub_records:
                records.extend(sub_records)
                expanded_sub = True

        if not expanded_sub:
            label_parts = [p for p in (row_label_str, col_name) if p]
            records.append(
                _build_record(
                    n,
                    f"{col_name}: {col_val}",
                    ctx_hdr,
                    citation,
                    structured=True,
                    label_text=" | ".join(label_parts),
                    value_text=col_val,
                )
            )

    return records


def _split_inline_date_record(body: str) -> tuple[str, str] | None:
    if len(body) > 140:
        return None
    dates = extract_dates(body)
    if not dates:
        return None
    first_start = dates[0][2]
    if first_start < 3:
        return None
    label = body[:first_start].rstrip(" -–—:：\t").strip()
    val = body[first_start:].strip()
    if len(label) < 2 or len(label) > 90 or not re.search(r"[A-Za-zÀ-ÿ\u4e00-\u9fff]{2,}", label):
        return None
    return label, val


def parse_source_records(source: dict) -> list[EvidenceRecord]:
    """将单条 source 通用解析为结构化记录列表。"""
    n = int(source["n"])
    citation = str(source.get("citation") or "")
    text = str(source.get("text") or "").strip()
    if not text:
        return []

    raw_lines: list[str] = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if " … " in ln:
            raw_lines.extend(p.strip() for p in _MERGE_SEP_RE.split(ln) if p.strip())
        else:
            raw_lines.append(ln)

    pipe_lines = [ln for ln in raw_lines if "|" in ln]

    # 模式 1：管道分隔表格（兼容纵表与项目实际横向键值表格）
    if pipe_lines:
        records: list[EvidenceRecord] = []
        tracker = _HeaderTracker()
        col_names: list[str] = []
        for idx, ln in enumerate(raw_lines):
            prefix = ""
            m_pre = _PREFIX_BRACKET_RE.match(ln)
            body = ln
            if m_pre:
                cand_prefix = m_pre.group(1).strip()
                body = ln[m_pre.end():].strip()
                if not _is_table_banner_prefix(cand_prefix):
                    prefix = cand_prefix
            if "|" not in body:
                m_hdr_kv = _KV_CELL_RE.match(body)
                hdr_cand = m_hdr_kv.group(2).strip() if (m_hdr_kv and _ROW_LABEL_KEY_RE.match(m_hdr_kv.group(1).strip())) else body
                if _is_header_like_line(hdr_cand):
                    tracker.push(hdr_cand)
                elif prefix:
                    tracker.push(prefix)
                continue

            cells = [c.strip() for c in body.split("|") if c.strip()]
            if len(cells) < 2:
                continue

            ctx_hdr = " | ".join(p for p in (prefix, tracker.text()) if p)

            kv_count = sum(1 for c in cells if _KV_CELL_RE.match(c))
            if kv_count >= 2 and kv_count == len(cells):
                wide_recs = _expand_wide_kv_row(n, cells, ctx_hdr, citation)
                if wide_recs:
                    records.extend(wide_recs)
                    continue

            if idx == 0 and len(pipe_lines) >= 2 and _is_table_header_row(cells):
                col_names = cells
                continue

            val_idx = len(cells) - 1
            date_cols = [ci for ci in range(len(cells)) if extract_dates(cells[ci]) or extract_fuzzy_dates(cells[ci])]
            if date_cols:
                val_idx = date_cols[-1]
            else:
                for ci in range(len(cells) - 1, -1, -1):
                    c_txt = cells[ci]
                    is_grade_only = any(pat.fullmatch(c_txt.strip()) for _, pat in _GRADE_PATTERNS)
                    is_sem_only = bool(_SEMESTER_NUM_RE.fullmatch(c_txt.strip()))
                    if not is_grade_only and not is_sem_only and re.search(r"\d", c_txt):
                        val_idx = ci
                        break
            value_text = cells[val_idx]
            label_parts = [cells[ci] for ci in range(len(cells)) if ci != val_idx]
            if col_names and len(col_names) == len(cells):
                label_parts = [f"{col_names[ci]} {cells[ci]}" for ci in range(len(cells)) if ci != val_idx]
            records.append(
                _build_record(
                    n,
                    body,
                    ctx_hdr,
                    citation,
                    structured=True,
                    label_text=" | ".join(label_parts),
                    value_text=value_text,
                )
            )
        if records:
            return records

    # 模式 2：项目符号或换行键值列表
    expanded_lines: list[str] = []
    for ln in raw_lines:
        if re.search(r"[•▪●◦]", ln):
            parts = [p.strip() for p in _BULLET_SPLIT_RE.split(ln) if p.strip()]
            expanded_lines.extend(parts)
        else:
            expanded_lines.append(ln)

    kv_records: list[EvidenceRecord] = []
    tracker = _HeaderTracker()
    for ln in expanded_lines:
        body = ln
        m_pre = _PREFIX_BRACKET_RE.match(body)
        if m_pre:
            cand_pre = m_pre.group(1).strip()
            if not _is_table_banner_prefix(cand_pre):
                tracker.push(cand_pre)
            body = body[m_pre.end():].strip()
        if not body:
            continue
        m_kv = _KV_LINE_RE.match(body)
        if m_kv and len(m_kv.group(2).strip()) <= 160 and (
            extract_dates(m_kv.group(2)) or extract_fuzzy_dates(m_kv.group(2)) or re.search(r"\d", m_kv.group(2))
        ):
            label, val = m_kv.group(1).strip(), m_kv.group(2).strip()
            kv_records.append(
                _build_record(
                    n,
                    body,
                    tracker.text(),
                    citation,
                    structured=True,
                    label_text=label,
                    value_text=val,
                )
            )
        elif _is_header_like_line(body):
            tracker.push(body)
        else:
            inline = _split_inline_date_record(body)
            if inline is not None:
                label, val = inline
                kv_records.append(
                    _build_record(
                        n,
                        body,
                        tracker.text(),
                        citation,
                        structured=True,
                        label_text=label,
                        value_text=val,
                    )
                )

    if len(kv_records) >= 2:
        return kv_records

    # 模式 3：普通非结构化段落
    return [
        _build_record(
            n,
            text,
            "",
            citation,
            structured=False,
            label_text=text,
            value_text=text,
        )
    ]


# ---------- 4. 值匹配、记录评分与分句窗口 ----------

def _date_in_record(dv: DateVal, rec: EvidenceRecord) -> bool:
    return any(dv.matches(rd) for rd in rec.dates)


def _fuzzy_date_in_record(fdv: FuzzyDateVal, rec: EvidenceRecord) -> bool:
    return any(fdv.matches(rf) for rf in rec.fuzzy_dates)


def _claim_in_record(kind: str, val: Any, rec: EvidenceRecord) -> bool:
    if kind == "dates":
        return _date_in_record(val, rec)
    if kind == "fuzzy_dates":
        return _fuzzy_date_in_record(val, rec)
    if kind == "times":
        return val in rec.values.times or (val[1] == 0 and str(val[0]) in rec.values.numbers)
    if kind == "phones":
        return val in rec.values.phones
    if kind == "emails":
        return val in rec.values.emails
    if kind == "urls":
        return any(val in u or u in val for u in rec.values.urls)
    return val in rec.values.numbers or val in {f"{h}" for h, _ in rec.values.times}


def _date_in_source(dv: DateVal, src_dates: list[DateVal], src_nums: set[str]) -> bool:
    if any(dv.matches(sd) for sd in src_dates):
        return True
    if str(dv.day) in src_nums and any(
        sd.month == dv.month and (dv.year is None or sd.year is None or dv.year == sd.year)
        for sd in src_dates
    ):
        return True
    return False


def _record_entities_for_align(rec: EvidenceRecord, use_own_only: bool) -> set[str]:
    return rec.own_entities if use_own_only else rec.cond.entities


def _score_record(
    rec: EvidenceRecord,
    target: Conditions,
    active_entities: set[str],
    active_concepts: set[str],
    *,
    use_own_entities: bool = False,
) -> tuple[int, list[str]]:
    score = 0
    conflicts: list[str] = []

    if target.academic_years and rec.cond.academic_years:
        if target.academic_years & rec.cond.academic_years:
            score += 2
        else:
            conflicts.append(f"学年({','.join(sorted(target.academic_years))}≠{','.join(sorted(rec.cond.academic_years))})")

    if target.semesters and rec.cond.semesters:
        if target.semesters & rec.cond.semesters:
            score += 2
        else:
            conflicts.append(f"学期({','.join(sorted(target.semesters))}≠{','.join(sorted(rec.cond.semesters))})")

    if target.semester_nums and rec.cond.semester_nums:
        if target.semester_nums & rec.cond.semester_nums:
            score += 2
        else:
            conflicts.append(f"学期编号(S{','.join(sorted(target.semester_nums))}≠S{','.join(sorted(rec.cond.semester_nums))})")

    if target.grades and rec.cond.grades:
        if target.grades & rec.cond.grades:
            score += 2
        else:
            conflicts.append(f"年级({','.join(sorted(target.grades))}≠{','.join(sorted(rec.cond.grades))})")

    if target.events and rec.cond.events:
        if target.events & rec.cond.events:
            score += 2
        else:
            conflicts.append(f"事项({','.join(sorted(target.events))}≠{','.join(sorted(rec.cond.events))})")

    rec_ents = _record_entities_for_align(rec, use_own_entities)
    if active_entities:
        hit_e = active_entities & rec_ents
        if hit_e:
            score += 2 * len(hit_e)
        elif rec_ents or rec.cond.concepts:
            conflicts.append(f"对象({','.join(sorted(active_entities))})")

    if active_concepts:
        hit_c = active_concepts & rec.cond.concepts
        if hit_c:
            score += 2 * len(hit_c)
        elif rec.cond.concepts or rec_ents:
            conflicts.append(f"对象({','.join(sorted(active_concepts))})")

    return score, conflicts


def _active_discriminators(
    target: Conditions,
    records: list[EvidenceRecord],
) -> tuple[set[str], set[str], bool]:
    """动态发现具有区分度的实体词项与概念。
    优先基于记录自身 own_entities 发现区分项，避免共享 citation 中出现的多学院标题抹平区分度。
    返回 (active_entities, active_concepts, use_own_entities)。
    """
    if len(records) < 2:
        return set(), set(), False
    own_active_e: set[str] = set()
    for tok in target.entities:
        cnt = sum(1 for r in records if tok in r.own_entities)
        if 0 < cnt < len(records):
            own_active_e.add(tok)

    use_own = bool(own_active_e)
    active_e = own_active_e
    if not active_e:
        for tok in target.entities:
            cnt = sum(1 for r in records if tok in r.cond.entities)
            if 0 < cnt < len(records):
                active_e.add(tok)

    active_c: set[str] = set()
    for con in target.concepts:
        cnt = sum(1 for r in records if con in r.cond.concepts)
        if 0 < cnt < len(records):
            active_c.add(con)
    return active_e, active_c, use_own


_SENT_START_RE = re.compile(r"(?:^|[.!?。！？:：\n]\s*)$")
_IDENTITY_HINT_BEFORE_RE = re.compile(
    r"(?:school\s+of|programme|program|department\s+of|faculty\s+of|campus\s+de|[ée]cole|fili[èe]re)\s+$",
    re.I,
)
_IDENTITY_HINT_AFTER_RE = re.compile(
    r"^\s*(?:学院|项目|专业|校区|系|school|programme|program|department|faculty|campus)",
    re.I,
)
_DAY_WORDS = frozenset({
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche",
})


def _extract_question_identity_tokens(question: str, extra: dict[str, Any] | None = None) -> set[str]:
    """仅从问题（及显式会话条件）中提取具备可靠专有身份特征的词项，避免把普通英法文词汇当成学院名。

    可靠特征（不依赖扩充停用词表，不硬编码学院名）：
    1. 显式会话条件中的 school / campus；
    2. 全大写或含 ≥2 个大写字母的缩写/驼峰标识（如 GAMMA、EC-Lille、AlphaDept）；
    3. 含字母与数字混合的专有代码（排除已被年级/学期维度识别的短代码）；
    4. 非句首的首字母大写专名词（排除月份、星期及基础功能词）；
    5. 紧邻通用身份指示词（学院/项目/校区/school/campus/école 等）的词项。
    """
    ids: set[str] = set()
    if extra:
        for k in ("school", "campus"):
            if extra.get(k):
                ids.update(_extract_entity_tokens(str(extra[k])))

    s = question or ""
    for m in _ENTITY_TOKEN_RE.finditer(s):
        raw = m.group(0)
        low = _fold_ascii(raw)
        if len(low) < 2 or low in _STOP_TOKENS or low in _DAY_WORDS or low in _MONTHS:
            continue
        if re.fullmatch(r"\d+(?:st|nd|rd|th|er|re|e|eme)", low) or re.fullmatch(r"p\d+", low):
            continue
        # 排除年级/学期代码（如 Year1/1A/G1/L1/S1-S10）
        if _SEMESTER_NUM_RE.fullmatch(raw) or any(pat.fullmatch(raw) for _, pat in _GRADE_PATTERNS):
            continue

        upper_cnt = sum(1 for ch in raw if ch.isupper())
        has_digit = any(ch.isdigit() for ch in raw)
        prefix = s[:m.start()]
        suffix = s[m.end():]
        at_sent_start = bool(_SENT_START_RE.search(prefix))
        near_hint = bool(_IDENTITY_HINT_BEFORE_RE.search(prefix) or _IDENTITY_HINT_AFTER_RE.search(suffix))

        is_acronym_or_camel = upper_cnt >= 2
        is_alnum_code = has_digit and any(ch.isalpha() for ch in raw)
        is_mid_proper = (upper_cnt == 1 and raw[0].isupper() and not at_sent_start)

        if is_acronym_or_camel or is_alnum_code or is_mid_proper or near_hint:
            ids.add(low)
            if "-" in low:
                compact = low.replace("-", "")
                if len(compact) >= 3 and compact not in _STOP_TOKENS:
                    ids.add(compact)
    return ids


def _table_discriminating_entities(records: list[EvidenceRecord]) -> set[str]:
    """收集在结构化多记录表中具有行间区分度的记录自身实体（出现在部分而非全部记录中）。"""
    if len(records) < 2:
        return set()
    all_own = set().union(*(r.own_entities for r in records))
    return {
        tok for tok in all_own
        if 0 < sum(1 for r in records if tok in r.own_entities) < len(records)
    }


def _missing_target_entity_in_multi_entity_table(
    question_identities: set[str],
    records: list[EvidenceRecord],
) -> set[str]:
    """当证据是按多个实体分列的结构化表（存在 >=2 个行间区分实体），
    且问题中具备可靠专有身份特征的词项未命中任何表格区分实体及出处时，返回缺失的目标身份集合。
    """
    if not question_identities or len(records) < 2:
        return set()
    table_ents = _table_discriminating_entities(records)
    if len(table_ents) < 2:
        return set()
    if question_identities & table_ents:
        return set()
    doc_union = set().union(*(r.cond.entities for r in records))
    return {t for t in question_identities if t not in doc_union}


def _safe_suggestion_value(
    matched: list[EvidenceRecord],
    target: Conditions,
    active_entities: set[str],
    active_concepts: set[str],
    all_records: list[EvidenceRecord],
    *,
    use_own_entities: bool,
) -> str | None:
    """仅当存在唯一且正向确认全部必要条件的适用记录时，才返回具体建议值；否则返回 None。

    防止以下两类误建议：
    1. 问题指定了年级/学院/学期/事项，但候选记录缺少该条件信息（未知不等于匹配）；
    2. 问题未指定年级，目标学院下多条不同年级记录对应多个不同日期（存在歧义）。
    """
    if not matched:
        return None
    any_has_sem = any(r.cond.semesters for r in all_records)
    any_has_ev = any(r.cond.events for r in all_records)
    confirmed: list[EvidenceRecord] = []
    for r in matched:
        if target.grades and not (r.cond.grades & target.grades):
            continue
        if target.academic_years and not (r.cond.academic_years & target.academic_years):
            continue
        if target.semesters and any_has_sem and not (r.cond.semesters & target.semesters):
            continue
        if target.semester_nums and not (r.cond.semester_nums & target.semester_nums):
            continue
        if target.events and any_has_ev and not (r.cond.events & target.events):
            continue
        if active_entities and not (_record_entities_for_align(r, use_own_entities) & active_entities):
            continue
        if active_concepts and not (r.cond.concepts & active_concepts):
            continue
        confirmed.append(r)

    if not confirmed:
        return None
    distinct_vals = list(dict.fromkeys(r.value_text.strip() for r in confirmed if r.value_text.strip()))
    if len(distinct_vals) != 1:
        return None
    return distinct_vals[0]


def _has_unverified_target_entity(
    target: Conditions,
    question_identities: set[str],
    matched: list[EvidenceRecord],
    all_records: list[EvidenceRecord],
) -> bool:
    """多记录证据包含多个不同实体，但问题指定的可靠目标身份未在任何匹配记录中得到正向确认时返回 True。"""
    if len(all_records) < 2:
        return False
    if _missing_target_entity_in_multi_entity_table(question_identities, all_records):
        return True
    if not target.entities:
        return False
    all_own_union = set().union(*(r.own_entities for r in all_records))
    if len(all_own_union) < 2:
        return False
    present_in_some = {t for t in target.entities if t in all_own_union}
    if not present_in_some:
        return False
    return not any(present_in_some & r.own_entities for r in matched)


_CLAUSE_SEP_RE = re.compile(r"(?:[，,;；]|(?:\s+(?:and|et|while|whereas)\s+)|(?:以及|同时|而|并))", re.I)


def _clause_at(text: str, pos: int) -> str:
    if not text:
        return ""
    start = 0
    end = len(text)
    for m in _CLAUSE_SEP_RE.finditer(text):
        if m.end() <= pos:
            start = m.end()
        elif m.start() >= pos:
            end = m.start()
            break
    return text[start:end].strip()


def _effective_conditions(q_cond: Conditions, sent_text: str, clause_text: str = "") -> Conditions:
    s_cond = extract_conditions(sent_text)
    c_cond = extract_conditions(clause_text) if clause_text else Conditions()

    events = c_cond.events or s_cond.events or set(q_cond.events)
    semesters = c_cond.semesters or s_cond.semesters or set(q_cond.semesters)
    semester_nums = c_cond.semester_nums or s_cond.semester_nums or set(q_cond.semester_nums)
    grades = c_cond.grades or s_cond.grades or set(q_cond.grades)
    academic_years = c_cond.academic_years or s_cond.academic_years or set(q_cond.academic_years)

    is_other_event_clause = bool(c_cond.events and q_cond.events and not (c_cond.events & q_cond.events))
    if is_other_event_clause:
        concepts = set(c_cond.concepts)
    else:
        concepts = c_cond.concepts or (s_cond.concepts | q_cond.concepts)

    entities = c_cond.entities | s_cond.entities | q_cond.entities
    return Conditions(
        academic_years=academic_years,
        semesters=semesters,
        semester_nums=semester_nums,
        grades=grades,
        events=events,
        concepts=concepts,
        entities=entities,
    )


# ---------- 5. 非数值键值记录核验（严格防跨语言误报） ----------

_FR_SIGNAL_RE = re.compile(
    r"(?:[éèêëàâäîïôöùûüç]|(?<![A-Za-z])(?:au|aux|du|de|des|la|le|les|l'|d'|près|pres|bât|bat|rez|étage|etage|salle|rue|avenue|résidence|residence|cafétéria|cafeteria|étudiants|etudiants)(?![A-Za-z]))",
    re.I,
)
_EN_SIGNAL_RE = re.compile(
    r"(?<![A-Za-z])(?:the|is|are|on|in|at|of|to|from|near|next|ground|floor|building|room|hall|street|office|first|second|third)(?![A-Za-z])",
    re.I,
)
_LATIN_SPAN_RE = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'’.\-\s]{3,}")


def _latin_lang(text: str) -> str | None:
    s = (text or "").strip()
    if not s:
        return None
    fr_hits = len(_FR_SIGNAL_RE.findall(s))
    en_hits = len(_EN_SIGNAL_RE.findall(s))
    has_accent = bool(re.search(r"[éèêëàâäîïôöùûüç]", s, re.I))
    if has_accent and fr_hits > en_hits:
        return "fr"
    if fr_hits >= 2 and en_hits == 0:
        return "fr"
    if en_hits >= 2 and fr_hits == 0 and not has_accent:
        return "en"
    if len(re.findall(r"[A-Za-zÀ-ÿ]+", s)) >= 4:
        return detect_lang(s, "fr+en")
    return None


def _tokens_overlap(a: set[str], b: set[str]) -> bool:
    for st in a:
        for vt in b:
            if st == vt or (len(st) >= 4 and len(vt) >= 4 and (st in vt or vt in st)):
                return True
    return False


def _check_non_numeric_kv(
    sent: Sentence,
    matched_records: list[EvidenceRecord],
    conflicting_records: list[EvidenceRecord],
    question: str,
) -> tuple[Issue | None, str]:
    if not matched_records or not all(r.structured for r in matched_records):
        return None, "indeterminate"
    if any(r.dates or r.fuzzy_dates or r.values.numbers for r in matched_records):
        return None, "indeterminate"

    q_tokens = _extract_entity_tokens(question)
    s_tokens = _extract_entity_tokens(sent.text) - q_tokens
    val_tokens: set[str] = set()
    for r in matched_records:
        val_tokens.update(_extract_entity_tokens(r.value_text))

    if not s_tokens or not val_tokens:
        return None, "indeterminate"

    if _tokens_overlap(s_tokens, val_tokens):
        return None, "supported"

    for cr in conflicting_records:
        cr_tokens = _extract_entity_tokens(cr.value_text)
        if cr_tokens and _tokens_overlap(s_tokens, cr_tokens):
            expected = " / ".join(dict.fromkeys(r.value_text for r in matched_records[:2]))
            return (
                Issue(
                    "condition_mismatch",
                    sent.text,
                    " ".join(sorted(s_tokens)[:4]),
                    f"所引记录的对应内容为「{expected}」，回答内容出自其他条件行",
                ),
                "mismatch",
            )

    if len(s_tokens) < 2:
        return None, "indeterminate"

    latin_spans = [m.group(0).strip() for m in _LATIN_SPAN_RE.finditer(sent.text)]
    novel_spans = [sp for sp in latin_spans if _extract_entity_tokens(sp) - q_tokens]
    if not novel_spans:
        return None, "indeterminate"
    ans_span = max(novel_spans, key=len)
    ans_lang = _latin_lang(ans_span)
    val_lang = _latin_lang(" ".join(r.value_text for r in matched_records))

    if ans_lang is None or val_lang is None or ans_lang != val_lang:
        return None, "indeterminate"

    expected = " / ".join(dict.fromkeys(r.value_text for r in matched_records[:2]))
    return (
        Issue(
            "condition_mismatch",
            sent.text,
            " ".join(sorted(s_tokens)[:4]),
            f"所引记录的对应内容为「{expected}」，回答中的同语言具体表述不在适用记录中",
        ),
        "mismatch",
    )


# ---------- 6. 主入口 ----------

@dataclass
class AlignResult:
    issues: list[Issue] = field(default_factory=list)
    status: str = "indeterminate"   # supported / partial / mismatch / indeterminate
    checked_claims: int = 0
    verified_claims: int = 0        # 实际完成了条件/版本核验并确认为支持的断言数
    unverified_claims: list[dict[str, str]] = field(default_factory=list)  # 未能完成核验的具体事实项
    indeterminate_reasons: list[str] = field(default_factory=list)


def check_conditions(
    answer: str,
    sources: list[dict],
    *,
    question: str = "",
    conditions: dict[str, Any] | None = None,
) -> AlignResult:
    """对回答执行通用的条件与版本对齐检查（零模型调用）。"""
    result = AlignResult()
    if not answer or not sources:
        result.status = "indeterminate"
        result.indeterminate_reasons.append("empty_input")
        return result

    by_n = {int(s["n"]): s for s in sources}
    src_records: dict[int, list[EvidenceRecord]] = {n: parse_source_records(s) for n, s in by_n.items()}
    src_ays: dict[int, set[str]] = {
        n: set(_academic_years_in(f"{s.get('citation', '')} {s.get('version_note', '')}"))
        for n, s in by_n.items()
    }
    src_dates: dict[int, list[DateVal]] = {
        n: [dv for _, dv, _, _ in extract_dates(_source_text(s))]
        for n, s in by_n.items()
    }
    src_fuzzy_dates: dict[int, list[FuzzyDateVal]] = {
        n: [fdv for _, fdv, _, _ in extract_fuzzy_dates(_source_text(s))]
        for n, s in by_n.items()
    }
    src_nums: dict[int, set[str]] = {
        n: extract(_source_text(s), strict=False).numbers
        for n, s in by_n.items()
    }

    q_cond = extract_conditions(question, extra=conditions)
    q_identities = _extract_question_identity_tokens(question, extra=conditions)
    sents = split_sentences(answer)
    seen_issue_keys: set[tuple[str, str, str]] = set()

    def add_issue(issue: Issue) -> None:
        key = (issue.kind, issue.sentence, issue.value)
        if key not in seen_issue_keys:
            seen_issue_keys.add(key)
            result.issues.append(issue)

    def mark_unverified(value: str, sentence: str, reason: str) -> None:
        result.indeterminate_reasons.append(reason)
        result.unverified_claims.append({"value": value, "sentence": sentence, "reason": reason})

    for i, sent in enumerate(sents):
        if _ABSENT.search(sent.text):
            continue
        if sent.text.rstrip().endswith((":", "：")) and not sent.cites:
            sent = Sentence(sent.raw, [n for t in sents[i + 1:i + 6] for n in t.cites])
        cited_valid = [n for n in sent.cites if n in by_n]
        if not cited_valid:
            continue

        claims = _extract_answer_claims(sent.raw)
        eff_cond_sent = _effective_conditions(q_cond, sent.text)

        # ---- 情况 1：无精确/模糊数值，检查结构化键值记录的非数值结论 ----
        if not claims:
            struct_recs = [r for n in cited_valid for r in src_records[n] if r.structured]
            if not struct_recs:
                result.indeterminate_reasons.append("unstructured_no_claims")
                continue
            conflicting_recs: list[EvidenceRecord] = []
            if len(struct_recs) == 1:
                matched_recs = struct_recs
            else:
                ae, ac, use_own = _active_discriminators(eff_cond_sent, struct_recs)
                scored = [(r, *_score_record(r, eff_cond_sent, ae, ac, use_own_entities=use_own)) for r in struct_recs]
                no_conf = [(r, sc) for r, sc, conf in scored if not conf and sc > 0]
                conflicting_recs = [r for r, _, conf in scored if conf]
                if no_conf:
                    best_sc = max(sc for _, sc in no_conf)
                    matched_recs = [r for r, sc in no_conf if sc == best_sc]
                else:
                    matched_recs = []
            if not matched_recs:
                result.indeterminate_reasons.append("no_matching_record")
                continue
            iss, outcome = _check_non_numeric_kv(sent, matched_recs, conflicting_recs, question)
            if iss is not None:
                add_issue(iss)
            elif outcome == "supported":
                result.verified_claims += 1
            else:
                result.indeterminate_reasons.append("non_numeric_indeterminate")
            continue

        # ---- 情况 2：有精确值或模糊日期 ----
        masked_for_clause = _MARK.sub(lambda m: " " * len(m.group(0)), sent.raw)
        for kind, raw, val, pos in claims:
            result.checked_claims += 1
            cited = [n for n in sent.cites_at(pos) if n in by_n] or cited_valid
            clause = _clause_at(masked_for_clause, pos)
            eff_cond = _effective_conditions(q_cond, sent.text, clause)

            # 2a. 精确日期 / 模糊日期存在性检查
            if kind == "dates":
                if not any(_date_in_source(val, src_dates[n], src_nums[n]) for n in cited):
                    if not any(_date_in_source(val, src_dates[n], src_nums[n]) for n in cited_valid):
                        add_issue(
                            Issue(
                                "not_in_cited",
                                sent.text,
                                raw,
                                f"所引 [{']['.join(map(str, cited))}] 里没有该日期或年份不符",
                            )
                        )
                        continue
            elif kind == "fuzzy_dates":
                # 仅当所引证据中全部模糊日期都与回答明确冲突（无同月兼容项）时，在来源级直接报冲突；
                # 否则交给后续 2c 行级条件对齐精确判定（避免因其他行月份不同而误伤同月缺时段的保守情况）
                all_cited_fuzzy = [fd for n in cited_valid for fd in src_fuzzy_dates[n]]
                if all_cited_fuzzy and not any(val.matches(fd) for fd in all_cited_fuzzy):
                    if all(val.conflicts_with(fd) for fd in all_cited_fuzzy):
                        add_issue(
                            Issue(
                                "condition_mismatch",
                                sent.text,
                                raw,
                                f"所引 [{']['.join(map(str, cited))}] 中的月份或时段与「{raw}」不一致",
                            )
                        )
                        continue

            # 2b. 版本/学年适用性检查
            applicable_ns = list(cited)
            other_ay_ns: list[int] = []
            version_checked_ok = False
            if eff_cond.academic_years:
                match_ay = [n for n in cited if src_ays[n] and (src_ays[n] & eff_cond.academic_years)]
                diff_ay = [n for n in cited if src_ays[n] and not (src_ays[n] & eff_cond.academic_years)]
                if match_ay and diff_ay:
                    applicable_ns = match_ay
                    other_ay_ns = diff_ay
                    in_app = any(
                        _date_in_source(val, src_dates[n], src_nums[n])
                        if kind == "dates"
                        else any(_claim_in_record(kind, val, r) for r in src_records[n])
                        for n in applicable_ns
                    )
                    in_other = any(
                        _date_in_source(val, src_dates[n], src_nums[n])
                        if kind == "dates"
                        else any(_claim_in_record(kind, val, r) for r in src_records[n])
                        for n in other_ay_ns
                    )
                    if not in_app and in_other:
                        sent_ays = set(_academic_years_in(sent.text))
                        if len(sent_ays) <= 1:
                            add_issue(
                                Issue(
                                    "version_mismatch",
                                    sent.text,
                                    raw,
                                    f"问题要求学年 {'/'.join(sorted(eff_cond.academic_years))}，"
                                    f"但「{raw}」仅出自非适用学年的引用 [{']['.join(map(str, other_ay_ns))}]",
                                )
                            )
                            continue
                    elif in_app:
                        version_checked_ok = True

            # 2c. 结构化记录的条件对齐检查
            app_records = [r for n in applicable_ns for r in src_records[n] if r.structured]
            if len(app_records) < 2:
                if version_checked_ok:
                    result.verified_claims += 1
                else:
                    mark_unverified(raw, sent.text, "unstructured_or_single_record")
                continue

            if not eff_cond.has_any():
                mark_unverified(raw, sent.text, "no_conditions")
                continue

            active_e, active_c, use_own = _active_discriminators(eff_cond, app_records)
            missing_ents = _missing_target_entity_in_multi_entity_table(q_identities, app_records)
            if missing_ents:
                # 问题中明确提出的专有目标身份在多实体表中完全缺席：保守记为无法判断，绝不退化为错误支持，
                # 也不因为未收录词项臆断回答使用了其他学院的日期
                mark_unverified(raw, sent.text, "missing_target_entity")
                continue

            scored = [(r, *_score_record(r, eff_cond, active_e, active_c, use_own_entities=use_own)) for r in app_records]

            no_conflict = [(r, sc) for r, sc, conf in scored if not conf and sc > 0]
            matched: list[EvidenceRecord] = []
            if no_conflict:
                best_score = max(sc for _, sc in no_conflict)
                matched = [r for r, sc in no_conflict if sc == best_score]

            # 保护 1：多实体证据中若无法确认目标记录的实体归属，绝不标为支持
            if matched and _has_unverified_target_entity(eff_cond, q_identities, matched, app_records):
                mark_unverified(raw, sent.text, "unverified_entity_attribution")
                continue

            # 情况 A：存在可靠的零冲突匹配记录，且回答值在其中 -> 核实支持
            if matched and any(_claim_in_record(kind, val, r) for r in matched):
                result.verified_claims += 1
                continue

            # 计算可安全给出的唯一建议值（必须正向确认全部必要条件且无多日期歧义）
            suggestion = _safe_suggestion_value(
                matched,
                eff_cond,
                active_e,
                active_c,
                app_records,
                use_own_entities=use_own,
            )

            # 情况 B：回答值明确出现在冲突记录中（无论是否存在可靠的适用记录）
            val_in_conflicting = [
                (r, conf) for r, _, conf in scored if conf and _claim_in_record(kind, val, r)
            ]
            if val_in_conflicting:
                dims = list(dict.fromkeys(d for _, conf in val_in_conflicting for d in conf))
                if suggestion is not None:
                    detail = f"条件错配（{'、'.join(dims[:3])}）：「{raw}」属于其他条件行，适用记录应为「{suggestion}」"
                else:
                    detail = f"条件错配（{'、'.join(dims[:3])}）：「{raw}」属于其他条件行，且所引资料中未能唯一确认同时满足全部条件的适用记录"
                add_issue(Issue("condition_mismatch", sent.text, raw, detail))
                continue

            # 情况 C：存在可靠适用记录，但回答给出精确/模糊日期与之冲突
            if matched and kind == "dates" and any(r.dates for r in matched):
                detail = (
                    f"日期与适用记录不符：适用记录为「{suggestion}」"
                    if suggestion is not None
                    else f"日期「{raw}」与适用记录不符，且未能唯一确认满足全部条件的替代日期"
                )
                add_issue(Issue("condition_mismatch", sent.text, raw, detail))
                continue

            if matched and kind == "fuzzy_dates" and any(r.fuzzy_dates for r in matched):
                if any(val.conflicts_with(rf) for r in matched for rf in r.fuzzy_dates):
                    detail = (
                        f"月份或时段与适用记录不符：适用记录为「{suggestion}」"
                        if suggestion is not None
                        else f"月份或时段「{raw}」与适用记录不符，且未能唯一确认满足全部条件的替代日期"
                    )
                    add_issue(Issue("condition_mismatch", sent.text, raw, detail))
                    continue
                mark_unverified(raw, sent.text, "fuzzy_date_indeterminate")
                continue

            mark_unverified(raw, sent.text, "no_matching_record" if not matched else "claim_not_aligned")

    # 严格四态判定：mismatch > supported（全部核实） > partial（部分核实） > indeterminate（无事实完成核实）
    if result.issues:
        result.status = "mismatch"
    elif result.verified_claims > 0 and not result.unverified_claims:
        result.status = "supported"
    elif result.verified_claims > 0 and result.unverified_claims:
        result.status = "partial"
    else:
        result.status = "indeterminate"
        if not result.indeterminate_reasons:
            result.indeterminate_reasons.append("no_verifiable_claims")
    return result
