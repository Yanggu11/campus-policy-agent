"""T12 通用条件与版本对齐核验（纯代码，零模型调用）。

设计原则：
1. 仅使用正常线上流程可获取的信息：用户问题、可选会话条件、回答正文、所引证据正文与出处/版本元数据。
2. 不硬编码文档编号、具体学院名、具体日期或样本答案；组织/学院/校区/栏目等区分项全部从证据结构与问题中动态发现。
3. 兼容项目实际表格与校历输出格式：
   - 纵表管道行（`A | B | C | 值`）；
   - 项目实际 PDF 解析出的横向键值表格行（`列1: 事项 | 项目A: 日期1 (Year 3) 日期2 (Year 4) | 项目B: 日期3 (Year 3, 4 & 5)`）；
   - 同节合并分隔符（` … `）与多行换行拼接；
   - 项目符号键值校历及无冒号短日期校历行。
4. 严格区分「明确矛盾（mismatch）」「正常支持（supported）」「无法判断（indeterminate）」：
   - 仅当实际完成条件/版本对齐核验且确认支持时才记为 supported；
   - 跨语言非数值意译（如法语原文 vs 英语/中文回答）词面不重合不得判为冲突，记为 indeterminate；
   - 证据非结构化、缺少匹配行或条件不足时保持静默并记为 indeterminate。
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

# ---------- 1. 增强精确值与带年份日期抽取（修复中英文紧邻边界 & 保留年份） ----------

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


def _norm_year(y: str | None) -> int | None:
    if not y:
        return None
    yi = int(y)
    return 2000 + yi if yi < 100 else yi


def extract_dates(text: str) -> list[tuple[str, DateVal, int, int]]:
    """抽取文本中所有日期（保留可选年份），返回 [(raw, DateVal, start, end)]。"""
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

    ay_spans = [m.span() for m in _AY_RE.finditer(cleaned)]
    grade_spans = [
        m.span()
        for m in re.finditer(
            r"(?:[1-5]\s*年级|(?<![A-Za-z0-9])Year\s*[1-5](?![A-Za-z0-9])|(?<![A-Za-z0-9])[1-5]A(?![A-Za-z0-9]))",
            cleaned,
            re.I,
        )
    ]
    blocked = date_spans + ay_spans + grade_spans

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

# 多年级列表表达，例如 "Year 3, 4 & 5" / "Year 1 & 2" / "Years 1-3" / "3、4、5年级"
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
    "start", "end", "begin", "debut", "rentree", "fin", "deadline", "date", "dates",
    "nomination", "application", "candidature", "results", "result", "communicated", "applicants",
    "before", "after", "until", "between", "during", "year", "years", "annee", "annees",
    "academic", "universitaire", "calendar", "calendrier", "tableau", "table", "early", "late",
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
    # 先处理区间如 3-5 / 3至5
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
    """从问题、句子或证据条目中抽取通用条件维度。"""
    c = Conditions()
    s = text or ""
    c.academic_years.update(_academic_years_in(s))
    ay = target_year(s)
    if ay:
        c.academic_years.add(ay)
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
    values: Any
    cond: Conditions


def _is_header_like_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90:
        return False
    if extract_dates(s):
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
    return not extract_dates(joined) and not re.search(r"\d", joined)


def _is_table_banner_prefix(prefix: str) -> bool:
    """识别形如 `CREDIT SYSTEM › Tableau : 列1 / ColA / ColB / ColC` 的整表列名路径前缀。
    此类前缀列举了整张表的所有列名，不能作为上下文塞进每条数据记录，否则会污染所有行的实体集合。
    """
    if not prefix:
        return False
    return ("tableau" in prefix.lower() or "table :" in prefix.lower()) and prefix.count("/") >= 2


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
    full_for_cond = f"{citation}\n{context_header}\n{label_text}"
    cond = extract_conditions(full_for_cond)
    if structured:
        # 事项类别只从条目自身的 label_text 抽取，避免文档标题（如 "Apply to..."）污染其他事项行
        cond.events = extract_conditions(label_text).events
    val_scope = f"{label_text} {value_text}" if not structured else value_text
    dates = [dv for _, dv, _, _ in extract_dates(val_scope)]
    if not dates and structured:
        dates = [dv for _, dv, _, _ in extract_dates(raw_text)]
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
        values=vals,
        cond=cond,
    )


def _expand_wide_kv_row(
    n: int,
    cells: list[str],
    ctx_hdr: str,
    citation: str,
) -> list[EvidenceRecord]:
    """展开横向键值表格行：
    例：`列1: Start of the semester | ColA: Feb 15, 2027 (Year 1 & 2) Mar 30, 2027 (Year 3) | ColB: Feb 1, 2027 (Year 3, 4 & 5)`
    将每个列单元格按列名（以及单元格内部的括号条件子项）展开为独立 EvidenceRecord。
    完全数据驱动，不写死任何学院/项目列名。
    """
    kv_pairs: list[tuple[str, str]] = []
    for cell in cells:
        m = _KV_CELL_RE.match(cell.strip())
        if not m:
            return []
        kv_pairs.append((m.group(1).strip(), m.group(2).strip()))

    # 识别行标签列：显式行标签列名（列1/Col1/Event 等），或首列无日期且后列有日期/值
    row_labels: list[str] = []
    data_cols: list[tuple[str, str]] = []
    for idx, (k, v) in enumerate(kv_pairs):
        if _ROW_LABEL_KEY_RE.match(k):
            if v:
                row_labels.append(v)
        elif idx == 0 and not extract_dates(v) and any(extract_dates(ov) or re.search(r"\d", ov) for _, ov in kv_pairs[1:]):
            # 兼容首列是行标签但列名非 "列1" 的横向表（例如 "Event: Start of the semester | ..."）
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
        # 检查单元格内部是否包含多个带括号条件子项，如 "January 25, 2027 (Year 3) February 3, 2027 (Year 4)"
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

    # 先按换行拆分，再按同节合并分隔符 " … " 拆分为逻辑行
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
                # 兼容形如 "列1: SPRING SEMESTER" 的分组小标题行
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

            # 1a. 检测横向键值表格行（至少 2 个单元格是 `key: val` 形式，且满足展开条件）
            kv_count = sum(1 for c in cells if _KV_CELL_RE.match(c))
            if kv_count >= 2 and kv_count == len(cells):
                wide_recs = _expand_wide_kv_row(n, cells, ctx_hdr, citation)
                if wide_recs:
                    records.extend(wide_recs)
                    continue

            # 1b. 纵表：若第一条管道行是纯表头且后面还有更多管道行，记为列名
            if idx == 0 and len(pipe_lines) >= 2 and _is_table_header_row(cells):
                col_names = cells
                continue

            # 纵表值列选择：优先最后一个含日期的列；其次最后一个含非年级/非学期编号数字的列；否则最后一列
            val_idx = len(cells) - 1
            date_cols = [ci for ci in range(len(cells)) if extract_dates(cells[ci])]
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

    # 模式 2：项目符号或换行键值列表（常见于校历、要点表）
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
            tracker.push(m_pre.group(1).strip())
            body = body[m_pre.end():].strip()
        if not body:
            continue
        m_kv = _KV_LINE_RE.match(body)
        if m_kv and len(m_kv.group(2).strip()) <= 160 and (extract_dates(m_kv.group(2)) or re.search(r"\d", m_kv.group(2))):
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


def _claim_in_record(kind: str, val: Any, rec: EvidenceRecord) -> bool:
    if kind == "dates":
        return _date_in_record(val, rec)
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


def _score_record(
    rec: EvidenceRecord,
    target: Conditions,
    active_entities: set[str],
    active_concepts: set[str],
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

    if active_entities:
        hit_e = active_entities & rec.cond.entities
        if hit_e:
            score += 2 * len(hit_e)
        elif rec.cond.entities or rec.cond.concepts:
            conflicts.append(f"对象({','.join(sorted(active_entities))})")

    if active_concepts:
        hit_c = active_concepts & rec.cond.concepts
        if hit_c:
            score += 2 * len(hit_c)
        elif rec.cond.concepts or rec.cond.entities:
            conflicts.append(f"对象({','.join(sorted(active_concepts))})")

    return score, conflicts


def _active_discriminators(
    target: Conditions,
    records: list[EvidenceRecord],
) -> tuple[set[str], set[str]]:
    if len(records) < 2:
        return set(), set()
    active_e: set[str] = set()
    for tok in target.entities:
        cnt = sum(1 for r in records if tok in r.cond.entities)
        if 0 < cnt < len(records):
            active_e.add(tok)
    active_c: set[str] = set()
    for con in target.concepts:
        cnt = sum(1 for r in records if con in r.cond.concepts)
        if 0 < cnt < len(records):
            active_c.add(con)
    return active_e, active_c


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
    """对短拉丁语片段做保守语言判定（fr / en / None）。无法确认时返回 None。"""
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
    # 回退到项目自带 detect_lang（仅当输入足够长时）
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
    """核验不含精确数值的结构化键值记录，返回 (Issue | None, outcome)。
    outcome 取值：'supported' / 'mismatch' / 'indeterminate'。

    跨语言保护原则：
    - 若回答中的实词与目标行 value_text 重合 -> 'supported'；
    - 若为多行表格且回答实词明确命中冲突行的 value_text -> 'mismatch'；
    - 若为单行键值且无重合，仅当「回答外文结论段」与「证据值」可明确判定为**同一种语言**
      （如两者均为法语或均为英语）时才判 'mismatch'；
      跨语言（如法语证据 vs 英语/中文回答）或无法判定语言时一律返回 (None, 'indeterminate')，绝不误报！
    """
    if not matched_records or not all(r.structured for r in matched_records):
        return None, "indeterminate"
    if any(r.dates or r.values.numbers for r in matched_records):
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

    # 多行场景：若明确命中了冲突行的文本值，直接判矛盾（语言无关）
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

    # 单行或未命中其他行：仅当回答外文结论段与证据值可明确确认为**同一种语言**时，词面零重合才判矛盾
    if len(s_tokens) < 2:
        return None, "indeterminate"

    # 提取回答中不在问题里的最长拉丁语结论片段，避免受问题语言干扰
    latin_spans = [m.group(0).strip() for m in _LATIN_SPAN_RE.finditer(sent.text)]
    novel_spans = [sp for sp in latin_spans if _extract_entity_tokens(sp) - q_tokens]
    if not novel_spans:
        return None, "indeterminate"
    ans_span = max(novel_spans, key=len)
    ans_lang = _latin_lang(ans_span)
    val_lang = _latin_lang(" ".join(r.value_text for r in matched_records))

    if ans_lang is None or val_lang is None or ans_lang != val_lang:
        # 跨语言意译（如法语 rez-de-chaussée -> 英语 ground floor）或语言不确定：保守记为无法判断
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
    status: str = "indeterminate"   # supported / mismatch / indeterminate
    checked_claims: int = 0
    verified_claims: int = 0        # 实际完成了条件/版本核验并确认为支持的断言数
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
    src_nums: dict[int, set[str]] = {
        n: extract(_source_text(s), strict=False).numbers
        for n, s in by_n.items()
    }

    q_cond = extract_conditions(question, extra=conditions)
    sents = split_sentences(answer)
    seen_issue_keys: set[tuple[str, str, str]] = set()

    def add_issue(issue: Issue) -> None:
        key = (issue.kind, issue.sentence, issue.value)
        if key not in seen_issue_keys:
            seen_issue_keys.add(key)
            result.issues.append(issue)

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

        # ---- 情况 1：无精确数值，检查结构化键值记录的非数值结论 ----
        if not claims:
            struct_recs = [r for n in cited_valid for r in src_records[n] if r.structured]
            if not struct_recs:
                result.indeterminate_reasons.append("unstructured_no_claims")
                continue
            conflicting_recs: list[EvidenceRecord] = []
            if len(struct_recs) == 1:
                matched_recs = struct_recs
            else:
                ae, ac = _active_discriminators(eff_cond_sent, struct_recs)
                scored = [(r, *_score_record(r, eff_cond_sent, ae, ac)) for r in struct_recs]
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

        # ---- 情况 2：有精确值（日期/数字/时间等） ----
        masked_for_clause = _MARK.sub(lambda m: " " * len(m.group(0)), sent.raw)
        for kind, raw, val, pos in claims:
            result.checked_claims += 1
            cited = [n for n in sent.cites_at(pos) if n in by_n] or cited_valid
            clause = _clause_at(masked_for_clause, pos)
            eff_cond = _effective_conditions(q_cond, sent.text, clause)

            # 2a. 增强日期存在性检查（中英文边界 + 年份）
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
                    result.indeterminate_reasons.append("unstructured_or_single_record")
                continue

            if not eff_cond.has_any():
                result.indeterminate_reasons.append("no_conditions")
                continue

            active_e, active_c = _active_discriminators(eff_cond, app_records)
            scored = [(r, *_score_record(r, eff_cond, active_e, active_c)) for r in app_records]

            no_conflict = [(r, sc) for r, sc, conf in scored if not conf and sc > 0]
            if not no_conflict:
                result.indeterminate_reasons.append("no_matching_record")
                continue
            best_score = max(sc for _, sc in no_conflict)
            matched = [r for r, sc in no_conflict if sc == best_score]

            if any(_claim_in_record(kind, val, r) for r in matched):
                result.verified_claims += 1
                continue

            val_in_conflicting = [
                (r, conf) for r, _, conf in scored if conf and _claim_in_record(kind, val, r)
            ]
            if val_in_conflicting:
                dims = list(dict.fromkeys(d for _, conf in val_in_conflicting for d in conf))
                matched_vals = " / ".join(dict.fromkeys(r.value_text for r in matched[:2]))
                add_issue(
                    Issue(
                        "condition_mismatch",
                        sent.text,
                        raw,
                        f"条件错配（{'、'.join(dims[:3])}）：「{raw}」属于其他条件行，适用记录应为「{matched_vals}」",
                    )
                )
                continue

            if kind == "dates" and any(r.dates for r in matched):
                matched_vals = " / ".join(dict.fromkeys(r.value_text for r in matched[:2]))
                add_issue(
                    Issue(
                        "condition_mismatch",
                        sent.text,
                        raw,
                        f"日期与适用记录不符：适用记录为「{matched_vals}」",
                    )
                )
                continue

            result.indeterminate_reasons.append("claim_not_aligned")

    # 严格状态判定：只有实际完成了至少 1 次条件/版本核验且无冲突时，才标记为 supported
    if result.issues:
        result.status = "mismatch"
    elif result.verified_claims > 0:
        result.status = "supported"
    else:
        result.status = "indeterminate"
        if not result.indeterminate_reasons:
            result.indeterminate_reasons.append("no_verifiable_claims")
    return result
