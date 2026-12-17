"""T08-M2 槽位提取、用户纠正、确定性规则追问替换与学院查询相关性判断。

严格遵守 docs/multiturn-design.md 第 4 节约束：
- 只设 5 个有实际资料对应的槽位：school / year_of_study / semester / academic_year / campus。
- 槽位只从用户原话、用户纠正（"不是 X，是 Y"）和 M3 点选选项提取，绝不从模型改写或模型回答提取。
- 简单追问走确定性规则替换（0 次额外模型调用）；复杂追问交由带历史的改写调用处理。
- 学院仅在当前问题明确相关时才写入检索查询（不做硬过滤），换话题时不带入无关旧槽位。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.answer import question_lang
from app.retrieval.rewrite import Rewrite
from app.retrieval.versioning import target_year

SLOT_NAMES = ("school", "year_of_study", "semester", "academic_year", "campus")

# 每个槽位的规范取值及匹配正则（按从长到短排列，避免短词抢占）。
# 英文/法文名称使用 ASCII 字母数字边界，支持中文与英文名称直接相连（如"换成Lens校区""IG2I学院"），
# 同时仍拒绝把更长英文单词内部误判为槽位值（如 Lenses、springtime）。
_SLOT_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "school": [
        ("EC-Lille", re.compile(r"(?:(?<![A-Za-z0-9])EC[-\s]?Lille(?![A-Za-z0-9])|[ÉéEe]cole\s+Centrale\s+de\s+Lille|ing[ée]nieur\s+g[ée]n[ée]raliste)", re.I)),
        ("ENSCL", re.compile(r"(?:(?<![A-Za-z0-9])ENSCL(?![A-Za-z0-9])|Chimie\s+Lille|化学学院)", re.I)),
        ("ITEEM", re.compile(r"(?<![A-Za-z0-9])ITEEM(?![A-Za-z0-9])", re.I)),
        ("IG2I", re.compile(r"(?<![A-Za-z0-9])IG\s*2\s*I(?![A-Za-z0-9])", re.I)),
        ("Master", re.compile(r"(?:(?<![A-Za-z0-9])Masters?(?![A-Za-z0-9])|硕士|研究生)", re.I)),
    ],
    "campus": [
        ("Villeneuve d'Ascq", re.compile(r"(?:Villeneuve[-\s]+d['’]Ascq|(?<![A-Za-z0-9])Villeneuve(?![A-Za-z0-9])|Cit[ée]\s+Scientifique|主校区)", re.I)),
        ("Lens", re.compile(r"(?:(?<![A-Za-z0-9])Lens(?![A-Za-z0-9])|朗斯)", re.I)),
    ],
    "semester": [
        ("autumn", re.compile(r"(?:秋季学期|秋学期|秋季|秋天|(?<![A-Za-z0-9])(?:autumn|fall|automne)(?![A-Za-z0-9]))", re.I)),
        ("spring", re.compile(r"(?:春季学期|春学期|春季|春天|(?<![A-Za-z0-9])(?:spring|printemps)(?![A-Za-z0-9]))", re.I)),
    ],
    "year_of_study": [
        ("1", re.compile(r"(?:一年级|1年级|大一|(?<![A-Za-z0-9])Year\s*1(?![A-Za-z0-9])|(?<![A-Za-z0-9])1st\s+year(?![A-Za-z0-9])|(?<![A-Za-z0-9])1A(?![A-Za-z0-9])|(?<![A-Za-z0-9])1(?:re|ère|e|ème)\s+ann[ée]e(?![A-Za-z0-9]))", re.I)),
        ("2", re.compile(r"(?:二年级|2年级|大二|(?<![A-Za-z0-9])Year\s*2(?![A-Za-z0-9])|(?<![A-Za-z0-9])2nd\s+year(?![A-Za-z0-9])|(?<![A-Za-z0-9])2A(?![A-Za-z0-9])|(?<![A-Za-z0-9])2(?:e|ème)\s+ann[ée]e(?![A-Za-z0-9]))", re.I)),
        ("3", re.compile(r"(?:三年级|3年级|大三|(?<![A-Za-z0-9])Year\s*3(?![A-Za-z0-9])|(?<![A-Za-z0-9])3rd\s+year(?![A-Za-z0-9])|(?<![A-Za-z0-9])3A(?![A-Za-z0-9])|(?<![A-Za-z0-9])3(?:e|ème)\s+ann[ée]e(?![A-Za-z0-9]))", re.I)),
        ("4", re.compile(r"(?:四年级|4年级|大四|(?<![A-Za-z0-9])Year\s*4(?![A-Za-z0-9])|(?<![A-Za-z0-9])4th\s+year(?![A-Za-z0-9])|(?<![A-Za-z0-9])4A(?![A-Za-z0-9])|(?<![A-Za-z0-9])4(?:e|ème)\s+ann[ée]e(?![A-Za-z0-9]))", re.I)),
        ("5", re.compile(r"(?:五年级|5年级|(?<![A-Za-z0-9])Year\s*5(?![A-Za-z0-9])|(?<![A-Za-z0-9])5th\s+year(?![A-Za-z0-9])|(?<![A-Za-z0-9])5A(?![A-Za-z0-9])|(?<![A-Za-z0-9])5(?:e|ème)\s+ann[ée]e(?![A-Za-z0-9]))", re.I)),
    ],
}

_AY_SPAN_RE = re.compile(r"(?<!\d)(?:20\d{2}\s*[-/]\s*(?:20)?\d{2})(?!\d)(?:\s*(?:学年|academic\s+year|ann[ée]e\s+universitaire))?", re.I)

# 明确指示代词回指：只保留含义明确的"校区"回指（不含泛指的 site/那里/那边/学院/项目），
# 且仅在用户此前已确认过校区、当前句未给新校区值、模型又漏掉该条件时用于确定性修复。
_SLOT_ANAPHORA_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "campus": [
        re.compile(r"(?:那个|这个|该|同一(?:个)?|此)\s*(?:校区|校园|校址)", re.I),
        re.compile(r"(?<![A-Za-z0-9])(?:that|this|the\s+same)\s+campus(?![A-Za-z0-9])", re.I),
        re.compile(r"(?<![A-Za-z0-9])(?:ce|cet|cette|ledit|ladite)\s+campus(?![A-Za-z0-9])", re.I),
    ],
}

# 用户纠正语句：将"否定旧值"片段剥离，只从肯定新值部分提取槽位并标记 source="correction"
_CORRECTION_SPLIT_RES = (
    re.compile(r"不是[^，,。;；!?！？]*(?:[，,、]\s*(?:而是|我是|是|改成|换成|改为)?|而是|我是|改成|换成)(.+)$", re.I),
    re.compile(r"^(?:其实|抱歉|不好意思|说错了|搞错了|打错了|不对)?[，,\s]*(?:我是|我说的是|改成|换成|改为)\s*(.+)$", re.I),
    re.compile(r"不对[^，,。;；!?！？]*(?:[，,、]\s*(?:换成|改成|改为|是)|换成|改成|改为|而是)(.+)$", re.I),
    re.compile(r"\bnot\s+[^,.;!?]+(?:,\s*(?:but|actually|it'?s|i'?m|i\s+am|for)?|\s+but)\s*(.+)$", re.I),
    re.compile(r"^(?:actually|sorry|no|nope)[,\s]+(?:i'?m|i\s+am|it'?s|for)\s+(.+)$", re.I),
    re.compile(r"\bchange\s+to\s+(.+)$", re.I),
    re.compile(r"\bpas\s+[^,.;!?]+(?:,\s*(?:mais|en\s+fait|c'est|je\s+suis)?|\s+mais)\s*(.+)$", re.I),
    re.compile(r"^(?:en\s+fait|pardon|non)[,\s]+(?:je\s+suis|c'est|pour)\s+(.+)$", re.I),
)

_QUESTION_WORD_RE = re.compile(
    r"(?:什么|怎么|哪里|哪儿|多久|多少|几|是否|能不能|可以吗|吗\b|"
    r"\b(?:what|when|where|how|why|which|can|is|are|do|does)\b|"
    r"\b(?:quel|quelle|quand|où|comment|combien|est-ce)\b)",
    re.I,
)

_FOLLOWUP_MARKER_RE = re.compile(
    r"(?:^那|呢[？?]?$|换成|改成|改查|如果换成|那如果|"
    r"\b(?:what\s+about|how\s+about|and\s+for|and\s+in|and\s+at|and\s+on)\b|"
    r"\b(?:et\s+pour|et\s+[àa]|et\s+en|et\s+le|et\s+la|et\s+l')\b|"
    r"^(?:and|et)\s+)",
    re.I,
)

_SLOT_FILLER_RE = re.compile(
    r"(?:如果换成|那如果|那么|换成|改成|改查|改问|改为|如果是|"
    r"不是|不对|而是|其实是|其实|我说的是|说错了|搞错了|打错了|不好意思|抱歉|我是|我选|就是|是|"
    r"的话|怎么样|怎么算|那|呢|啊|吧|呀|吗|的|在|"
    r"学年|校区|学院|学期|年级|"
    r"\b(?:what\s+about|how\s+about|and\s+for|and\s+in|and\s+at|and\s+on|change\s+to|switch\s+to|"
    r"academic\s+year|year|campus|school|semester|"
    r"actually|sorry|nope|no|not|but|it'?s|i'?m|i\s+am|and|for|in|at|on|of|the|"
    r"et\s+pour|et\s+[àa]|et\s+en|et\s+le|et\s+la|et\s+l'|en\s+fait|pardon|non|"
    r"ann[ée]e\s+universitaire|ann[ée]e|[ée]cole|semestre|"
    r"pas|mais|c'est|je\s+suis|et|pour|[àa]|en|au|aux|de|du|la|le|l')\b|"
    r"[\s?？!！,，.。:：;；、()（）\-/]+)",
    re.I,
)

_ZH_YEAR_LABEL = {"1": "一年级", "2": "二年级", "3": "三年级", "4": "四年级", "5": "五年级"}
_FR_YEAR_LABEL = {"1": "1re année", "2": "2e année", "3": "3e année", "4": "4e année", "5": "5e année"}


@dataclass
class SlotExtraction:
    values: dict[str, str] = field(default_factory=dict)
    sources: dict[str, Literal["question", "correction"]] = field(default_factory=dict)
    is_correction_only: bool = False


def _extract_from_text(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for slot, pats in _SLOT_PATTERNS.items():
        for canon, pat in pats:
            if pat.search(text):
                found[slot] = canon
                break
    ay = target_year(text)
    if ay:
        found["academic_year"] = ay
    return found


def extract_slots(message: str) -> SlotExtraction:
    """仅从用户原话提取槽位与显式纠正；忽略"不是 X / not X / pas X"中的旧值。"""
    text = message.strip()
    if not text:
        return SlotExtraction()

    for pat in _CORRECTION_SPLIT_RES:
        m = pat.search(text)
        if m:
            pos_part = m.group(1).strip()
            corr_vals = _extract_from_text(pos_part)
            if corr_vals:
                has_qword = bool(_QUESTION_WORD_RE.search(text))
                rem = _strip_all_slot_mentions(text)
                # 整句没有新疑问词，且去掉槽位/纠正框架词后无实质新内容，才视为纯纠正句
                is_pure_corr = (not has_qword) and (rem == "") and len(text) <= 40
                return SlotExtraction(
                    values=corr_vals,
                    sources={k: "correction" for k in corr_vals},
                    is_correction_only=is_pure_corr,
                )

    vals = _extract_from_text(text)
    return SlotExtraction(
        values=vals,
        sources={k: "question" for k in vals},
        is_correction_only=False,
    )


def merge_user_slots(
    existing: dict[str, dict[str, Any]],
    extraction: SlotExtraction,
    turn: int,
) -> dict[str, dict[str, Any]]:
    """把本轮从用户原话提取的槽位合并进会话槽位表；同槽位新值覆盖旧值并记录来源与轮次。"""
    merged = {k: dict(v) for k, v in existing.items()}
    for slot, val in extraction.values.items():
        merged[slot] = {
            "value": val,
            "source": extraction.sources.get(slot, "question"),
            "turn": turn,
        }
    return merged


def resolve_slot_anaphora(
    message: str,
    active_slots: dict[str, dict[str, Any]],
    *,
    explicit_values: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """确定性解析明确指示代词回指（如"那个校区""that campus""ce campus"），0 次模型调用。

    仅当同时满足以下条件才解析：
    1. 当前问句出现明确指向某槽位的指示代词；
    2. 会话里已有该槽位此前由用户确认的值（来自原话、点选或纠正）；
    3. 当前问句没有为同一槽位给出新值/纠正（本句显式新值优先，避免用旧值覆盖纠正）。
    返回 slot -> 沿用条目（含原值、来源、轮次）；不写会话新槽位，也不从模型输出里取槽位。
    """
    explicit = explicit_values or {}
    resolved: dict[str, dict[str, Any]] = {}
    for slot, patterns in _SLOT_ANAPHORA_PATTERNS.items():
        if slot in explicit:
            continue
        entry = active_slots.get(slot)
        if not isinstance(entry, dict) or not entry.get("value"):
            continue
        if any(p.search(message) for p in patterns):
            resolved[slot] = dict(entry)
    return resolved


def _anaphora_replacement(slot: str, value: str, matched: str) -> str:
    m = matched.strip()
    low = m.lower()
    if re.search(r"[\u4e00-\u9fff]", m):
        for zh, suffix in (("校区", "校区"), ("校园", "校园"), ("校址", "校址")):
            if zh in m:
                return f"{value} {suffix}"
        return value
    if "campus" in low:
        if re.match(r"(?:ce|cet|cette|ledit|ladite)\b", low):
            return f"le campus de {value}"
        return f"{value} campus"
    return value


def slot_value_in_text(text: str, value: str | None) -> bool:
    """槽位规范值是否出现在文本里（忽略大小写和弯引号，用于判断模型补全是否已保留该条件）。"""
    if not value:
        return False

    def _norm(s: str) -> str:
        return s.lower().replace("’", "'")

    return _norm(value) in _norm(text)


def resolve_anaphora_in_message(message: str, resolved: dict[str, dict[str, Any]]) -> str:
    """把用户原话里的明确指代直接替换为会话已确认值（保留原句其余部分，不依赖模型输出）。"""
    out = message.strip()
    for slot, entry in resolved.items():
        value = str(entry.get("value") or "").strip()
        if not value:
            continue
        for pat in _SLOT_ANAPHORA_PATTERNS.get(slot, ()):
            out = pat.sub(lambda m, _s=slot, _v=value: _anaphora_replacement(_s, _v, m.group(0)), out)
    return out


def _school_values_in(text: str) -> set[str]:
    return {canon for canon, pat in _SLOT_PATTERNS["school"] if pat.search(text)}


def drop_irrelevant_school_variants(rw: Rewrite, school_value: str | None) -> Rewrite:
    """当前问题明确只回指其他槽位（如"那个校区"）时，丢弃改写模型顺手带入的无关学院查询变体。

    只影响检索查询变体，不改原句；学院在其余检索路径仍可正常出现，不做硬过滤。
    """
    if not school_value:
        return rw
    kept = [v for v in rw.variants if school_value not in _school_values_in(v)]
    if len(kept) == len(rw.variants):
        return rw
    return Rewrite(rw.original, kept, rw.source)


def ensure_slot_in_rewrite(rw: Rewrite, slot: str, value: str) -> Rewrite:
    """明确指代解析出的必要条件应出现在每条检索查询里；缺则追加到该查询末尾（不做硬过滤）。"""
    if not value:
        return rw

    def _has(q: str) -> bool:
        return slot_value_in_text(q, value)

    original = rw.original if _has(rw.original) else f"{rw.original.rstrip()} {value}"
    variants = [v if _has(v) else f"{v.rstrip()} {value}" for v in rw.variants]
    return Rewrite(original, variants, rw.source)


def drop_mismatched_slot_variants(rw: Rewrite, slot: str, value: str) -> Rewrite:
    """丢弃明确写成了同一槽位其他取值的查询变体（如已纠正为 Villeneuve 后仍残留的旧 Lens 变体）。"""
    if not value:
        return rw
    kept = []
    for v in rw.variants:
        other = _extract_from_text(v).get(slot)
        if other is not None and other != value:
            continue
        kept.append(v)
    if len(kept) == len(rw.variants):
        return rw
    return Rewrite(rw.original, kept, rw.source)


def _strip_all_slot_mentions(text: str) -> str:
    s = _AY_SPAN_RE.sub("", text)
    for pats in _SLOT_PATTERNS.values():
        for _, pat in pats:
            s = pat.sub("", s)
    s = _SLOT_FILLER_RE.sub("", s)
    return s.strip()


def _is_short_followup(message: str) -> bool:
    """判断是否为纯条件替换型短追问（无新提问事项）：
    1. 长度简短（≤22 字或 ≤6 词）；
    2. 不含实质性疑问词（如"什么时候""地址""多少"等新意图）；
    3. 去掉槽位值、追问标记和语气/虚词后，不再剩余任何实质内容。
    只要用户同时提出了新事项（如"那春季的提名截止日期呢？""那 IG2I 在 Lens 的地址呢？"），
    一律返回 False，交由带历史改写处理。
    """
    text = message.strip()
    if not text:
        return False
    words = [w for w in re.split(r"\s+", re.sub(r"[?？!！,，.。]", " ", text)) if w]
    compact = re.sub(r"[\s?？!！,，.。]+", "", text)
    if not (len(compact) <= 22 or len(words) <= 6):
        return False
    # 先剥离固定英文/法文追问前缀（what about / how about），再检查是否含其他实质疑问词
    no_prefix = re.sub(r"^(?:what\s+about|how\s+about)\b", "", text, flags=re.I).strip()
    if _QUESTION_WORD_RE.search(no_prefix):
        return False
    # 剥离所有槽位与追问/语气词后必须完全为空，确认没有任何新事项
    return _strip_all_slot_mentions(text) == ""


def _display_slot_value(slot: str, value: str, lang: str, matched_span: str = "") -> str:
    if slot == "campus":
        for suffix in ("校区", "校园", "校址"):
            if suffix in matched_span:
                return f"{value} {suffix}"
        return value
    if slot == "school":
        return value
    if slot == "academic_year":
        if matched_span:
            if "学年" in matched_span:
                return f"{value} 学年"
            if "academic year" in matched_span.lower():
                return f"{value} academic year"
            if "année" in matched_span.lower() or "annee" in matched_span.lower():
                return f"{value} année universitaire"
            return value
        return f"{value} 学年" if lang == "zh" else value
    if slot == "semester":
        if lang == "zh":
            base = "春季" if value == "spring" else "秋季"
            return f"{base}学期" if ("学期" in matched_span or not matched_span) else base
        if lang == "fr":
            return "printemps" if value == "spring" else "automne"
        return value
    if slot == "year_of_study":
        if lang == "zh":
            return _ZH_YEAR_LABEL.get(value, f"{value}年级")
        if lang == "fr":
            return _FR_YEAR_LABEL.get(value, f"{value}e année")
        return f"Year {value}"
    return value


def _replace_or_attach_slot(prev_q: str, slot: str, value: str, lang: str) -> str:
    if slot == "academic_year":
        m = _AY_SPAN_RE.search(prev_q)
        if m:
            rep = _display_slot_value(slot, value, lang, m.group(0))
            return prev_q[:m.start()] + rep + prev_q[m.end():]
    else:
        for _, pat in _SLOT_PATTERNS.get(slot, ()):
            m = pat.search(prev_q)
            if m:
                rep = _display_slot_value(slot, value, lang, m.group(0))
                return prev_q[:m.start()] + rep + prev_q[m.end():]

    label = _display_slot_value(slot, value, lang)
    if lang == "zh":
        # 避免破坏末尾问号
        if prev_q.endswith(("？", "?")):
            return f"{prev_q[:-1]}（{label}）{prev_q[-1]}"
        return f"{prev_q}（{label}）"
    if prev_q.endswith("?"):
        return f"{prev_q[:-1].rstrip()} ({label})?"
    return f"{prev_q} ({label})"


def try_rule_followup(
    message: str,
    prev_standalone: str | None,
    extraction: SlotExtraction,
) -> str | None:
    """确定性规则替换（0 次模型调用）：
    - 纯用户纠正（如"不是 ITEEM，我是 IG2I"）→ 替换上一轮完整问句中的对应槽位；
    - 短追问（如"那 Lens 呢？""那 2025-26 学年呢？"）→ 替换或附加上一轮完整问句中的槽位；
    - 其余复杂追问或换话题 → 返回 None，交由带历史的改写调用处理。
    """
    if not prev_standalone or not extraction.values:
        return None
    if not extraction.is_correction_only and not _is_short_followup(message):
        return None
    lang = question_lang(prev_standalone)
    out = prev_standalone.strip()
    for slot, val in extraction.values.items():
        out = _replace_or_attach_slot(out, slot, val, lang)
    return out


def relevant_school_for_query(
    extracted: SlotExtraction,
    *,
    uses_history: bool,
    prev_slots_used: dict[str, dict[str, Any]] | None,
    active_slots: dict[str, dict[str, Any]],
    anaphora_slots: dict[str, dict[str, Any]] | None = None,
) -> str | None:
    """判断学院槽位是否与当前问题明确相关（设计稿 4.3）：
    仅在以下情况把学院名加入检索查询（不做硬过滤）：
    1. 用户本句明确提到学院；
    2. 本句没有明确回指校区，且被认定为追问（规则替换或 uses_history=True）、上一轮用到了学院槽位。
    当本句用"那个校区"等明确回指校区时，上一轮的学院只是旧问题背景，不自动注入本轮查询。
    """
    if "school" in extracted.values:
        return extracted.values["school"]
    if anaphora_slots:
        return None
    if uses_history and prev_slots_used and "school" in prev_slots_used:
        entry = active_slots.get("school") or prev_slots_used.get("school")
        if isinstance(entry, dict) and entry.get("value"):
            return str(entry["value"])
    return None


def add_school_to_rewrite(rw: Rewrite, school: str | None) -> Rewrite:
    """将确认相关的学院名补充进检索查询变体（不做硬过滤）；已有变体包含时不重复追加。"""
    if not school:
        return rw
    s_low = school.lower()
    target_pool = rw.variants if rw.variants else [rw.original]
    if any(s_low in q.lower() for q in target_pool):
        return rw
    extra = f"{rw.variants[0]} {school}" if rw.variants else f"{rw.original} {school}"
    return Rewrite(rw.original, list(rw.variants) + [extra], rw.source)


def format_slots_for_prompt(slots: dict[str, dict[str, Any]]) -> str:
    """将槽位格式化为紧凑一行文本（不含任何回答正文），供历史改写提示使用。"""
    if not slots:
        return "无"
    parts = [f"{k}={v['value']}" for k, v in slots.items() if isinstance(v, dict) and v.get("value")]
    return "，".join(parts) if parts else "无"
