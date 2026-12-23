"""T08-M3 主动追问规则（gate：V / T / C）、分组行回查、学年版本补充与中英法模板。

严格遵守 docs/multiturn-design.md 第 3 版第 5 节与 Codex 附录 A.5 决定：
- 0 次模型调用：全部判断由确定性规则完成。
- 优先级：先按用户明确给出的学年调 versions_for 补齐对应学年段落（不依赖 VERSION_RULES），
  再检查 V（并行批次优先）→ T（先按学年与学期分组行定位，再比较跨项目多值）→ C（双校区文档）。
- 已知学期时，无法确认分组行（未知）的表格行不参与取值统计。
- 跨项目多值按 ≥3 种不同答案暂停追问；已知学院仅剩 ≤3 个年级时直接分别列出（边界单独记录）。
- Fact Sheet 旧错位行首列 École Centrale de Lille 实为行名（兼容旧库，不产生 EC-Lille 值、选项不放 EC-Lille）；
  新入库格式按修正后的五项目列解析，EC-Lille 作为独立列参与取值和追问选项。
- 第一版不新增国籍槽位；每个问题最多追问一次。
- 等待追问期间的打字回复：仅当非问句、简短且可完整解析为单个合法选项时才恢复，否则取消旧追问。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import psycopg

from app.agent.slots import _AY_SPAN_RE, _QUESTION_WORD_RE, _SLOT_PATTERNS, extract_slots
from app.campuses import CAMPUSES, single_campus_in_text
from app.agent.tools import ToolCtx, versions_for
from app.retrieval.hits import Hit
from app.retrieval.versioning import academic_year_of, lookup_versions, target_year


# 表格列头识别（兼容旧错位行的 "Master’s programmes:" / "ETNI Master’s programmes:"，
# 以及修正列序后的五个项目列：École Centrale de Lille / ENSCL / ITEEM / IG2I / Master）
_SCHOOL_COL_RE = re.compile(
    r"^\s*(ENSCL|ITEEM|IG2I|(?:ETNI\s+)?Master[’']?s\s+programmes?|[ÉéEe]cole\s+Centrale\s+de\s+Lille)\s*:\s*(.+)$",
    re.I,
)
_EC_ROW_LABEL_RE = re.compile(r"^\s*[ÉéEe]cole\s+Centrale\s+de\s+Lille\s*:\s*(.*)$", re.I)
_YEAR_SPLIT_RE = re.compile(
    r"([^()]+?\(\s*Year\s*[1-5](?:\s*(?:&|and|,)\s*[1-5])?\s*\))",
    re.I,
)
_HEADER_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")
_GROUP_AUTUMN_RE = re.compile(r"(?:\b(?:AUTUMN|FALL)\s+SEMESTER\b|SEMESTRE\s+D['’]AUTOMNE)", re.I)
_GROUP_SPRING_RE = re.compile(r"(?:\bSPRING\s+SEMESTER\b|SEMESTRE\s+DE\s+PRINTEMPS)", re.I)
_CHUNK_SEQ_RE = re.compile(r":(\d+)$")
_INAPPLICABLE_VERSION_STATUSES = frozenset({
    "other_year",
    "superseded",
    "older_edition",
    "expired",
    "stale",
    "archived",
    "unpublished",
    "not_effective",
    "upcoming",
})

_TYPED_ALL_RE = re.compile(
    r"^(?:请)?(?:全部列出|全部|都列出|都要|全都要|全列出来|"
    r"list\s+all|show\s+all|all|"
    r"tout\s+afficher|tous|tout|toutes)(?:吧|啊|的|please|merci)?[\s!！.。]*$",
    re.I,
)
_TYPED_REPLY_FILLER_RE = re.compile(
    r"(?:我是|我选|我属于|选|在|的|学院|项目|校区|学年|学期|年级|啊|吧|呢|"
    r"\b(?:i'?m|i\s+am|for|in|at|the|school|campus|year|semester|academic\s+year|"
    r"je\s+suis|pour|en|au|du|de|la|le|l'|[ée]cole|ann[ée]e)\b|"
    r"[\s!！,，.。:：()（）\-/]+)",
    re.I,
)
_NEW_QUESTION_TOPIC_RE = re.compile(
    r"(?:地址|电话|联系方式|截止|提名|申请|报名|开学|开课|结课|结束|考试|学分|学费|奖学金|宿舍|住宿|医保|签证|实验室|图书馆|换个|重新|取消|"
    r"\b(?:address|phone|contact|deadline|nomination|application|start|begin|end|exam|credit|tuition|scholarship|housing|insurance|visa|lab|library|cancel)\b|"
    r"\b(?:adresse|t[ée]l[ée]phone|date\s+limite|candidature|d[ée]but|rentr[ée]e|fin|examen|cr[ée]dit|frais|bourse|logement|assurance|visa|annuler)\b)",
    re.I,
)

# 表格行事项分类（用于 T 规则在学年/学期过滤后再按用户实际询问事项过滤，避免无关行误触发追问）
_TABLE_ITEM_ROW_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("nomination", re.compile(r"(?:nomination|提名)", re.I)),
    ("application", re.compile(r"(?:application|candidature|申请|报名)", re.I)),
    ("confirmation", re.compile(r"(?:confirmation|确认|录取通知)", re.I)),
    ("start", re.compile(r"(?:\bstart\b|\bbegin\w*|\bd[ée]but\b|\brentr[ée]e\b|开学|开课|开始)", re.I)),
    ("end", re.compile(r"(?:\bend\b|\bfin\b|结束|结课)", re.I)),
    ("exam", re.compile(r"(?:\bexam\w*|\bexamen\w*|考试)", re.I)),
]
_TABLE_ITEM_QUERY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("nomination", re.compile(r"(?:nomination|nominat\w*|提名)", re.I)),
    ("application", re.compile(r"(?:application|apply|candidature|postul\w*|申请|报名)", re.I)),
    ("confirmation", re.compile(r"(?:confirmation|confirm\w*|录取确认|确认通知)", re.I)),
    ("start", re.compile(r"(?:\bstart\w*|\bbegin\w*|\bcommenc\w*|\bd[ée]but\w*|\brentr[ée]e\b|开学|开课|开始)", re.I)),
    ("end", re.compile(r"(?:\bend(?:s|ing)?\b|\bfinish\w*|\bfin\b|\bfini(?:t|r|ssent)\b|\btermin\w*|结束|结课)", re.I)),
    ("exam", re.compile(r"(?:\bexam\w*|\bexamen\w*|考试|期末考)", re.I)),
]
_GENERIC_DEADLINE_RE = re.compile(r"(?:截止|deadline|date\s+limite)", re.I)


@dataclass
class GateDecision:
    """M3 追问门控输出（纯确定性，0 次模型调用）。"""
    clarify_payload: dict[str, Any] | None = None
    added_hits: list[Hit] = field(default_factory=list)
    extra_notes: list[str] = field(default_factory=list)
    triggered_rule: Literal["V", "T", "C"] | None = None
    boundary_note: str | None = None
    unresolved_columns: tuple[str, ...] = ()
    row_semesters: dict[str, str | None] = field(default_factory=dict)
    row_hints: dict[str, str] = field(default_factory=dict)


# ---------- 1. 中英法追问模板（0 次模型调用） ----------

_OPTION_LABELS: dict[str, dict[str, dict[str, str]]] = {
    "school": {
        "Master": {"zh": "硕士项目", "en": "Master's programmes", "fr": "Programmes Master"},
    },
    "all": {
        "all": {"zh": "全部列出", "en": "List all", "fr": "Tout afficher"},
    },
}

_CLARIFY_QUESTIONS: dict[str, dict[str, str]] = {
    "academic_year": {
        "zh": "该规定当前存在多个并行适用学年/批次，请问您属于哪一学年？",
        "en": "Multiple academic years/cohorts apply in parallel. Which academic year applies to you?",
        "fr": "Plusieurs années universitaires ou promotions s'appliquent en parallèle. Quelle année vous concerne ?",
    },
    "school": {
        "zh": "不同学院或项目的规定存在差异，请问您属于哪个学院/项目？",
        "en": "The rules differ by school or programme. Which school or programme are you in?",
        "fr": "Les règles varient selon l'école ou le programme. Dans quelle école ou quel programme êtes-vous ?",
    },
    "campus": {
        "zh": "不同校区的规定不同，请问您在哪个校区？",
        "en": "The rules differ by campus. Which campus are you on?",
        "fr": "Les règles diffèrent selon le campus. Sur quel campus êtes-vous ?",
    },
    "year_of_study": {
        "zh": "不同年级的安排不同，请问您是几年级？",
        "en": "The schedule varies by year of study. Which year are you in?",
        "fr": "Le calendrier varie selon l'année d'études. En quelle année êtes-vous ?",
    },
}


def build_clarify_payload(slot: str, values: list[str], lang: str, *, rule: str | None = None) -> dict[str, Any]:
    """按提问语言（zh/en/fr）生成确定性追问载荷，末尾始终附带"全部列出"选项。"""
    l = lang if lang in ("zh", "en", "fr") else "zh"
    options: list[dict[str, str]] = []
    seen: set[str] = set()
    for val in values:
        if not val or val in seen or val == "all":
            continue
        seen.add(val)
        label = _OPTION_LABELS.get(slot, {}).get(val, {}).get(l, val)
        options.append({"value": val, "label": label})
    options.append({"value": "all", "label": _OPTION_LABELS["all"]["all"][l]})
    q_text = _CLARIFY_QUESTIONS.get(slot, _CLARIFY_QUESTIONS["school"])[l]
    out: dict[str, Any] = {"slot": slot, "question": q_text, "options": options}
    if rule:
        out["rule"] = rule
    return out


# ---------- 2. 等待追问期间的严格打字解析（Codex A.5 第 1 条） ----------

def is_full_new_question(message: str) -> bool:
    """判断用户输入是否为完整的新问题/换题请求（而非等待追问时的简短选项回复）。"""
    text = message.strip()
    if not text:
        return False
    if text.endswith(("?", "？")) or _QUESTION_WORD_RE.search(text):
        return True
    words = [w for w in re.split(r"\s+", re.sub(r"[!！,，.。]", " ", text)) if w]
    compact = re.sub(r"[\s!！,，.。]+", "", text)
    if len(compact) > 12 and len(words) > 4:
        return True
    if _NEW_QUESTION_TOPIC_RE.search(text):
        return True
    return False


def detect_row_table_item(row_label: str) -> str | None:
    """识别表格行标签对应的规范事项类别（nomination/application/confirmation/start/end/exam）。"""
    label = (row_label or "").strip()
    if not label:
        return None
    for item, pat in _TABLE_ITEM_ROW_PATTERNS:
        if pat.search(label):
            return item
    return None


def detect_asked_table_items(standalone: str) -> set[str]:
    """识别用户当前问题实际询问的表格事项集合；无法可靠判断时返回空集。"""
    text = (standalone or "").strip()
    if not text:
        return set()
    found: set[str] = set()
    for item, pat in _TABLE_ITEM_QUERY_PATTERNS:
        if pat.search(text):
            found.add(item)
    if not found and _GENERIC_DEADLINE_RE.search(text):
        found.update(("nomination", "application"))
    return found


def parse_typed_clarify_reply(message: str, slot: str, allowed_values: set[str]) -> str | None:
    """只有非问句、简短且可完整解析为单个合法选项的回复才返回该选项值，否则返回 None（取消旧追问）。"""
    text = message.strip()
    if not text or not allowed_values:
        return None
    # 1) 问句一律视为新问题（mt-13："IG2I 在 Lens 的地址是什么？"）
    if text.endswith(("?", "？")) or _QUESTION_WORD_RE.search(text):
        return None
    # 2) 长度限制：紧凑字符数 ≤ 12 或词数 ≤ 4
    words = [w for w in re.split(r"\s+", re.sub(r"[!！,，.。]", " ", text)) if w]
    compact = re.sub(r"[\s!！,，.。]+", "", text)
    if not (len(compact) <= 12 or len(words) <= 4):
        return None

    # 3) 明确匹配 "all"（全部列出）
    if "all" in allowed_values and _TYPED_ALL_RE.match(text):
        return "all"

    # 4) 仅针对 pending.slot 匹配，要求恰好命中 1 个合法值且剥离后无任何实质新内容
    if slot == "academic_year":
        matches = list(_AY_SPAN_RE.finditer(text))
        if len(matches) != 1:
            return None
        ay = target_year(matches[0].group(0))
        if not ay or ay not in allowed_values:
            return None
        rem = _TYPED_REPLY_FILLER_RE.sub("", _AY_SPAN_RE.sub("", text)).strip()
        return ay if rem == "" else None

    pats = _SLOT_PATTERNS.get(slot)
    if pats:
        matched_vals: list[str] = []
        stripped = text
        for canon, pat in pats:
            if pat.search(text):
                matched_vals.append(canon)
                stripped = pat.sub("", stripped)
        if len(matched_vals) != 1:
            return None
        chosen = matched_vals[0]
        if chosen not in allowed_values:
            return None
        # 如果同时提到了其他槽位或新词（如 "IG2I Lens" / "IG2I 地址"），stripped 不会为空
        rem = _TYPED_REPLY_FILLER_RE.sub("", stripped).strip()
        return chosen if rem == "" else None

    # 兜底：与允许选项字面完全匹配（忽略大小写）
    low = text.lower()
    for val in allowed_values:
        if low == val.lower():
            return val
    return None


# ---------- 3. 分组行回查与表格解析（Codex A.5 第 2、3、5 条） ----------

def _body_without_header(text: str) -> str:
    return _HEADER_PREFIX_RE.sub("", text.strip())


def detect_grouping_semester(text: str) -> Literal["autumn", "spring"] | None:
    """判断单个 chunk 是否为明确的学期分组行（正文不含 '|'，且标题明确写出秋季/春季学期）。"""
    body = _body_without_header(text)
    if "|" in body:
        return None
    if _GROUP_AUTUMN_RE.search(body):
        return "autumn"
    if _GROUP_SPRING_RE.search(body):
        return "spring"
    return None


def _seq_from_chunk_id(chunk_id: str, fallback: int) -> int:
    m = _CHUNK_SEQ_RE.search(chunk_id or "")
    return int(m.group(1)) if m else fallback


def lookup_chunk_semester(
    conn: psycopg.Connection | None,
    doc_id: str,
    section_id: str,
    seq: int,
) -> Literal["autumn", "spring"] | None:
    """在同一文档、同一表格（同 section_id）内按 seq 向前查找最近的明确学期分组行；找不到返回 None。"""
    if conn is None or not doc_id or not section_id or seq <= 0:
        return None
    try:
        rows = conn.execute(
            """
            SELECT c.seq, c.text
            FROM chunk c
            JOIN section s ON s.section_id = c.section_id
            WHERE s.doc_id = %s AND c.section_id = %s AND c.seq < %s
            ORDER BY c.seq DESC
            """,
            (doc_id, section_id, seq),
        ).fetchall()
    except Exception:  # noqa: BLE001  兼容模拟连接无 SQL 能力时保守返回未知
        return None
    for _, txt in rows:
        sem = detect_grouping_semester(str(txt or ""))
        if sem is not None:
            return sem
    return None


def _canon_school_col(raw_label: str) -> str | None:
    low = raw_label.strip().lower()
    if low == "enscl":
        return "ENSCL"
    if low == "iteem":
        return "ITEEM"
    if low == "ig2i":
        return "IG2I"
    if "master" in low:
        return "Master"
    if low in ("ec-lille", "ec lille", "école centrale de lille", "ecole centrale de lille"):
        return "EC-Lille"
    return None


def _norm_val(s: str) -> str:
    return re.sub(r"[\s,;:.]+", " ", s.strip().lower()).strip()


def _split_year_values(cell_text: str) -> list[str]:
    """将单元格内按年级分段的取值（如 'Feb 8, 2027 (Year 1) Jan 13, 2027 (Year 2)'）拆分为规范化条目。"""
    parts = _YEAR_SPLIT_RE.findall(cell_text)
    if parts:
        out: list[str] = []
        seen: set[str] = set()
        for p in parts:
            n = _norm_val(p)
            if n and n not in seen:
                seen.add(n)
                out.append(n)
        return out
    n = _norm_val(cell_text)
    return [n] if n else []


@dataclass
class ParsedTableRow:
    doc_id: str
    section_id: str
    chunk_id: str
    seq: int
    row_label: str
    cells: dict[str, str]             # 已知学院用标准名，未知列沿用原名
    has_ec_lille_label_col: bool
    semester: Literal["autumn", "spring"] | None = None
    academic_year: str | None = None
    unmapped: tuple[str, ...] = ()


def parse_table_row(text: str, *, doc_id: str, section_id: str, chunk_id: str, seq: int,
                    academic_year: str | None = None) -> ParsedTableRow | None:
    """解析表格行文本。

    支持两种格式：
    - 修正后的新格式（首列为行名或占位列名，五个项目列按位置配对）：
      `列1: Start of the semester | École Centrale de Lille: ... | ENSCL: ... | ITEEM: ... | IG2I: ... | Master’s programmes: ...`
    - 旧错位格式（全库尚未重新入库时保留兼容）：
      `École Centrale de Lille: Start of the semester | ENSCL: ... | ITEEM: ... | IG2I: ... | Master’s programmes: ...`
      此时首段 École Centrale de Lille 实为行名，标记 has_ec_lille_label_col=True、不产生 EC-Lille 取值。
    """
    body = _body_without_header(text)
    if "|" not in body:
        return None
    parts = [p.strip() for p in body.split("|") if p.strip()]
    if len(parts) < 2:
        return None

    row_label = ""
    has_ec_label = False
    cells: dict[str, str] = {}
    start = 0
    first = parts[0]
    m_ec = _EC_ROW_LABEL_RE.match(first)
    if m_ec:
        # 旧错位格式：首段列头误落到行名位置
        has_ec_label = True
        row_label = m_ec.group(1).strip()
        start = 1
    elif ":" in first and not _SCHOOL_COL_RE.match(first):
        # 新格式：首列为占位行名（如 列1/项目），或普通表头首列
        row_label = first.split(":", 1)[1].strip()
        start = 1
    elif ":" not in first:
        row_label = first.strip()
        start = 1
    unmapped: list[str] = []
    for part in parts[start:]:
        label, sep, value = part.partition(":")
        label, value = label.strip(), value.strip()
        if not sep or not label or not value:
            continue
        match = _SCHOOL_COL_RE.fullmatch(part)
        school = _canon_school_col(label) if match else None
        if school is None:
            unmapped.append(label)
        cells[school or label] = value
    # 有学院列或明确的校历事项才按学院表处理，避免误收普通键值表。
    has_school = bool(cells.keys() - set(unmapped))
    if len(cells) < 2 or not (has_school or detect_row_table_item(row_label)):
        return None
    return ParsedTableRow(
        doc_id=doc_id,
        section_id=section_id,
        chunk_id=chunk_id,
        seq=seq,
        row_label=row_label,
        cells=cells,
        unmapped=tuple(unmapped),
        has_ec_lille_label_col=has_ec_label,
        academic_year=academic_year,
    )


def _hit_academic_year(h: Hit) -> str | None:
    if h.version:
        ay = target_year(h.version)
        if ay:
            return ay
    if h.version_note:
        ay = target_year(h.version_note)
        if ay:
            return ay
    return target_year(h.title)


def _row_hint(r: ParsedTableRow) -> str:
    """生成表格行的简短定位说明（行标签 + 首列取值片段），用于将学期精确对应到具体行。"""
    parts: list[str] = []
    if r.row_label:
        parts.append(r.row_label)
    if r.cells:
        first_sc, first_val = next(iter(r.cells.items()))
        val_short = first_val if len(first_val) <= 48 else first_val[:45] + "..."
        parts.append(f"{first_sc}: {val_short}")
    return "｜".join(parts)


def _extract_rows_from_hits(
    conn: psycopg.Connection | None,
    hits: list[Hit],
    doc_years: dict[str, str | None],
    *,
    max_hits: int | None = 6,
) -> list[ParsedTableRow]:
    """从命中的表格行中提取结构化行；对合并多块命中的每一行单独解析并做分组行回查。"""
    rows: list[ParsedTableRow] = []
    seen_cids: set[str] = set()
    target_hits = hits if max_hits is None else hits[:max_hits]
    for h in target_hits:
        doc_ay = doc_years.get(h.doc_id) or _hit_academic_year(h)
        cids = list(h.chunk_ids) if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])
        # 若合并块且有数据库连接，按实际 chunk_id 分别读取行正文与 seq，确保每个行精确回查自己的分组行
        if len(cids) > 1 and conn is not None:
            try:
                db_rows = conn.execute(
                    "SELECT chunk_id, seq, text FROM chunk WHERE chunk_id = ANY(%s) ORDER BY seq",
                    (cids,),
                ).fetchall()
            except Exception:  # noqa: BLE001
                db_rows = []
            if db_rows:
                for cid, seq, txt in db_rows:
                    if cid in seen_cids:
                        continue
                    seen_cids.add(cid)
                    pr = parse_table_row(
                        str(txt or ""), doc_id=h.doc_id, section_id=h.section_id,
                        chunk_id=cid, seq=int(seq), academic_year=doc_ay,
                    )
                    if pr is not None:
                        pr.semester = lookup_chunk_semester(conn, h.doc_id, h.section_id, pr.seq)
                        rows.append(pr)
                continue

        # 单块或无数据库连接：按行拆分解析
        cid = cids[0] if cids else h.chunk_id
        if cid in seen_cids:
            continue
        seen_cids.add(cid)
        seq = _seq_from_chunk_id(cid, h.seq)
        # 兼容块内可能自带前置分组行文本的情况（用于纯单元测试不连库时）
        inline_sem: Literal["autumn", "spring"] | None = None
        for line in (h.text or "").splitlines():
            gsem = detect_grouping_semester(line)
            if gsem is not None:
                inline_sem = gsem
                continue
            pr = parse_table_row(
                line, doc_id=h.doc_id, section_id=h.section_id,
                chunk_id=cid, seq=seq, academic_year=doc_ay,
            )
            if pr is not None:
                db_sem = lookup_chunk_semester(conn, h.doc_id, h.section_id, pr.seq)
                pr.semester = db_sem if db_sem is not None else inline_sem
                rows.append(pr)
    return rows


_SEMESTER_ZH: dict[str, str] = {
    "autumn": "AUTUMN SEMESTER（秋季学期）",
    "spring": "SPRING SEMESTER（春季学期）",
}


def collect_row_semesters(
    conn: psycopg.Connection | None,
    hits: list[Hit],
) -> tuple[dict[str, Literal["autumn", "spring"] | None], dict[str, str]]:
    """对最终传给生成环节的全部命中块回查表格行学期（未确认保持 None，绝不推断）。"""
    rows = _extract_rows_from_hits(conn, hits, {}, max_hits=None)
    sem_map: dict[str, Literal["autumn", "spring"] | None] = {}
    hint_map: dict[str, str] = {}
    for r in rows:
        sem_map[r.chunk_id] = r.semester
        hint = _row_hint(r)
        if hint:
            hint_map[r.chunk_id] = hint
    return sem_map, hint_map


def format_row_semester_note(
    hits: list[Hit],
    row_semesters: dict[str, str | None],
    *,
    row_hints: dict[str, str] | None = None,
) -> str:
    """按生成上下文的实际编号 [1]..[N] 生成每条表格资料行对应的学期说明；未确认行保持未知。"""
    if not hits or not row_semesters:
        return ""
    lines: list[str] = []
    hints = row_hints or {}
    for idx, h in enumerate(hits, 1):
        cids = list(h.chunk_ids) if h.chunk_ids else ([h.chunk_id] if h.chunk_id else [])
        matched = [cid for cid in cids if cid in row_semesters]
        if not matched:
            continue
        for cid in matched:
            sem = row_semesters[cid]
            sem_label = _SEMESTER_ZH[sem] if sem in _SEMESTER_ZH else "学期未确认（未知）"
            hint = hints.get(cid, "")
            if not hint and len(matched) == 1:
                pr = parse_table_row(h.text or "", doc_id=h.doc_id, section_id=h.section_id, chunk_id=cid, seq=h.seq)
                if pr is not None:
                    hint = _row_hint(pr)
            desc = f"{cid}，{hint}" if hint else cid
            if len(matched) == 1:
                lines.append(f"- 资料 [{idx}]（{desc}）：{sem_label}")
            else:
                lines.append(f"- 资料 [{idx}] 内行（{desc}）：{sem_label}")
    if not lines:
        return ""
    return (
        "表格分组行与资料对应关系（按当前资料编号 [i] 逐行核对；未确认学期的资料行保持未知，不要自行推断）：\n"
        + "\n".join(lines)
    )


# ---------- 4. 主入口：evaluate_gate（V → T → C，0 次模型调用） ----------

def evaluate_gate(
    conn: psycopg.Connection | None,
    hits: list[Hit],
    *,
    standalone: str,
    lang: str,
    slots_used: dict[str, dict[str, Any]],
    as_of: date,
    include_private: bool,
    already_clarified: bool = False,
    tool_ctx: ToolCtx | None = None,
) -> GateDecision:
    """检索之后、生成之前执行的确定性追问门控（0 次模型调用）。"""
    dec = GateDecision()
    if not hits:
        return dec

    known_ay = (slots_used.get("academic_year") or {}).get("value")
    known_school = (slots_used.get("school") or {}).get("value")
    known_year = (slots_used.get("year_of_study") or {}).get("value")
    known_sem = (slots_used.get("semester") or {}).get("value")
    known_campus = (slots_used.get("campus") or {}).get("value")

    working_hits = list(hits)
    doc_years: dict[str, str | None] = {}
    doc_statuses: dict[str, str] = {}

    def _record_lv(lv: dict[str, Any]) -> None:
        if not lv.get("found"):
            return
        for v in lv.get("versions") or []:
            did = v.get("doc_id")
            if not did:
                continue
            if v.get("academic_year"):
                doc_years[did] = v["academic_year"]
            if v.get("status"):
                doc_statuses[did] = str(v["status"])

    # 1) 用户明确给出了学年槽位 → 调用 versions_for 补入对应学年段落（不依赖 VERSION_RULES，设计稿 5.4）
    missing_requested_year = False
    if known_ay and tool_ctx is not None and conn is not None:
        v_res = versions_for(tool_ctx, working_hits[0], str(known_ay))
        if v_res.note:
            dec.extra_notes.append(v_res.note)
        if v_res.hits:
            dec.added_hits.extend(v_res.hits)
            existing_ids = {h.chunk_id for h in v_res.hits}
            working_hits = list(v_res.hits) + [h for h in working_hits if h.chunk_id not in existing_ids]
            for vh in v_res.hits:
                doc_years[vh.doc_id] = str(known_ay)
        # 检查该族是否存在该学年的适用版本（如 mt-16 的 2027-28 不存在）
        try:
            lv = lookup_versions(conn, doc_id=working_hits[0].doc_id, as_of=as_of,
                                 academic_year=str(known_ay), include_private=include_private)
            _record_lv(lv)
            if lv.get("found") and not lv.get("applicable"):
                missing_requested_year = True
                dec.extra_notes.append(
                    f"版本核查：资料库中尚未收录 {known_ay} 学年的适用版本，请明确说明资料不足，不要将其他学年的日期当作 {known_ay} 学年的答案。"
                )
        except Exception:  # noqa: BLE001
            pass

    # 2) V 规则（并行批次优先追问）：仅当未给学年且尚未追问过
    if not already_clarified and not known_ay and conn is not None:
        seen_docs: set[str] = set()
        for h in working_hits[:3]:
            if not h.doc_id or h.doc_id in seen_docs:
                continue
            seen_docs.add(h.doc_id)
            try:
                lv = lookup_versions(conn, doc_id=h.doc_id, as_of=as_of,
                                     academic_year=None, include_private=include_private)
            except Exception:  # noqa: BLE001
                continue
            _record_lv(lv)
            if lv.get("found") and lv.get("needs_clarification"):
                parallel_years = sorted({
                    str(v["academic_year"])
                    for v in (lv.get("versions") or [])
                    if v.get("status") == "parallel" and v.get("academic_year")
                })
                if len(parallel_years) >= 2:
                    dec.clarify_payload = build_clarify_payload("academic_year", parallel_years, lang, rule="V")
                    dec.triggered_rule = "V"
                    return dec

    # 为 T 规则补全前 6 条文档的学年与版本适用状态（若数据库有版本表）
    if conn is not None:
        req_ay = str(known_ay) if known_ay else None
        for h in working_hits[:6]:
            if h.doc_id and h.doc_id not in doc_statuses:
                try:
                    lv = lookup_versions(conn, doc_id=h.doc_id, as_of=as_of,
                                         academic_year=req_ay, include_private=include_private)
                    _record_lv(lv)
                except Exception:  # noqa: BLE001
                    pass

    # 3) T 规则：先按学年和学期定位表格行，再比较取值（Codex A.5 第 2、3、5 条）
    all_rows = _extract_rows_from_hits(conn, working_hits, doc_years)
    if all_rows and not missing_requested_year:
        # 3a) 先按适用学年与适用版本定位（设计稿 5.1 / 5.4）：
        #     学年由用户明确指定的学年槽位或 as_of 决定；绝不因当前学年无表格而回退到旧学年/非适用版本表格
        target_ay = str(known_ay) if known_ay else academic_year_of(as_of)
        hit_validity = {h.doc_id: h.validity for h in working_hits[:6] if h.doc_id}

        def _is_applicable_row(r: ParsedTableRow) -> bool:
            if doc_statuses.get(r.doc_id) in _INAPPLICABLE_VERSION_STATUSES:
                return False
            if r.academic_year is not None:
                return r.academic_year == target_ay
            if known_ay:
                return False
            return hit_validity.get(r.doc_id) != "archived"

        applicable_rows = [r for r in all_rows if _is_applicable_row(r)]
        ay_matched = [r for r in applicable_rows if r.academic_year == target_ay]
        year_rows = ay_matched if ay_matched else applicable_rows

        for r in all_rows:
            dec.row_semesters[r.chunk_id] = r.semester
            hint = _row_hint(r)
            if hint:
                dec.row_hints[r.chunk_id] = hint

        # 3b) 再按学期过滤：已知学期时，只统计分组行回查结果与 known_sem 一致的行；未知分组行不参与计数
        if known_sem in ("autumn", "spring"):
            sem_rows = [r for r in year_rows if r.semester == known_sem]
        else:
            sem_rows = year_rows

        # 3c) 再按用户实际询问事项过滤（nomination / application / confirmation / start / end / exam）
        #     只比较当前用户询问事项的取值；无法可靠判断询问事项时，不凭其他无关行强行追问
        asked_items = detect_asked_table_items(standalone)
        if asked_items:
            eligible_rows = [r for r in sem_rows if detect_row_table_item(r.row_label) in asked_items]
        else:
            eligible_rows = []

        note_rows = eligible_rows if eligible_rows else sem_rows

        # 未登记的标签不能作为可恢复的会话槽位。不得只列出部分学院供选择。
        unresolved = []
        for row in eligible_rows:
            if known_school in row.cells and known_school not in row.unmapped:
                continue
            unresolved.extend(row.unmapped)
        if unresolved:
            dec.triggered_rule = "T"
            dec.boundary_note = "unmapped_school_columns"
            dec.unresolved_columns = tuple(dict.fromkeys(unresolved))
            return dec

        # 3d) 旧错位格式 EC-Lille 缺值保护（Codex A.5 第 5 条）：仅对未重新入库的旧行生效；
        #     新格式已有真实 EC-Lille 列，不触发此保护。
        if known_school == "EC-Lille" and note_rows and any(r.has_ec_lille_label_col for r in note_rows):
            dec.extra_notes.append(
                "资料说明：当前 Fact Sheet 表格仅列出 ENSCL、ITEEM、IG2I 与 Master 项目的日期，"
                "未收录 École Centrale de Lille（EC-Lille）的对应日期；请明确说明资料不足，不要套用其他学院或项目的日期。"
            )
            return dec

        # 3e) 比较取值决定是否暂停
        if eligible_rows:
            if not known_school:
                # 查找按学院存在真正分歧的行
                best_row: ParsedTableRow | None = None
                best_distinct_count = 0
                for r in eligible_rows:
                    school_norm_cells = {_norm_val(v) for v in r.cells.values() if v}
                    # 所有学院取值完全相同（如提名截止全为 April 15 或秋季开学全为 Beginning of September）：不按学院追问
                    if len(school_norm_cells) <= 1:
                        continue
                    all_vals: set[str] = set()
                    for v in r.cells.values():
                        all_vals.update(_split_year_values(v))
                    if len(all_vals) > best_distinct_count:
                        best_distinct_count = len(all_vals)
                        best_row = r

                if best_row is not None:
                    if best_distinct_count >= 3 and not already_clarified:
                        # 选项仅取表格里实际有值的项目（修正列序后 EC-Lille 也有独立取值）
                        ordered_schools = [s for s in ("EC-Lille", "ENSCL", "ITEEM", "IG2I", "Master") if s in best_row.cells]
                        dec.clarify_payload = build_clarify_payload("school", ordered_schools, lang, rule="T")
                        dec.triggered_rule = "T"
                        return dec
                    if best_distinct_count == 2:
                        dec.extra_notes.append(
                            "该问题存在 2 种不同学院/项目取值，请两种都清楚列出，并在末尾提示用户可告知所属学院以便只看对应项。"
                        )
                        dec.triggered_rule = "T"
            else:
                # 已知学院：按 Codex A.5 第 3 条，若仅剩 ≤3 个年级直接分别列出（不暂停），并单独记录 3 年级边界
                school_rows = [r for r in eligible_rows if known_school in r.cells]
                if school_rows:
                    if known_year:
                        dec.extra_notes.append(
                            f"按用户已确认条件回答：学院={known_school}，年级=Year {known_year}。"
                        )
                    else:
                        yr_vals: set[str] = set()
                        for r in school_rows:
                            yr_vals.update(_split_year_values(r.cells[known_school]))
                        if len(yr_vals) == 3:
                            dec.boundary_note = "known_school_3_years_listed"
                            dec.extra_notes.append(
                                f"按用户已确认学院 {known_school} 回答：该学院仅剩 3 个年级取值，请直接按年级分别列出，无需再追问。"
                            )
                        else:
                            dec.extra_notes.append(
                                f"按用户已确认学院 {known_school} 回答；如分年级请分别说明。"
                            )

    if known_campus:
        dec.extra_notes.append(
            f"用户已明确校区：{known_campus}。只依据适用于该校区的资料回答；"
            "其他校区的专属流程或联系方式不要套用，两校区共用的条款可保留。"
        )

    # 4) C 规则：前 6 条资料涉及两个不同校区的适用范围且用户未指定校区 → 两种答案都列出
    if not known_campus:
        hit_campuses = {c for h in working_hits[:6] if (c := _hit_campus(h))}
        if len(hit_campuses) >= 2:
            names = "、".join(c for c in CAMPUSES if c in hit_campuses)
            dec.triggered_rule = "C"
            dec.extra_notes.append(
                f"资料按校区（{names}）分别规定，共 {len(hit_campuses)} 种情况；"
                "请分别清楚列出，并在末尾提示用户可告知所在校区。"
            )

    return dec


def _hit_campus(h: Hit) -> str | None:
    """从入库适用范围（scope）读取校区；旧库无 scope 时按标题/路径/正文的校区标识兜底。"""
    sc = h.scope if isinstance(h.scope, dict) else {}
    camp = sc.get("campus")
    if isinstance(camp, str) and camp in CAMPUSES:
        return camp
    if isinstance(camp, (list, tuple)):
        return camp[0] if len(camp) == 1 and camp[0] in CAMPUSES else None
    return single_campus_in_text(" ".join([h.title or "", *(h.path or []), h.text or ""]))
