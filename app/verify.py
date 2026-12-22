"""Verifier 的规则检查（V2，见 docs/verifier-design.md 第 4 节）：纯代码，不调大模型。

1. 精确值有出处：回答里的数字、日期、时间、电话、邮箱、网址，要出现在这句话所引的原文里。
2. 旧版要提醒：引用了 archived 资料，正文要有时效说明。

v0.5 先在存盘的开发集回答上离线跑（evals/verify_offline.py），量出误报率再接进回答链路。
"""
import re
from dataclasses import dataclass

from app.version_status import needs_notice

# ---------- 切句和引用 ----------

_MARK = re.compile(r"\[(\d+)\]")
_SPLIT = re.compile(r"(?<=[。！？!?])|(?<=[.])(?=\s)|\n+")


@dataclass
class Sentence:
    raw: str            # 带引用编号的原句
    cites: list[int]    # 这句引用的全部编号（renumber 之后的，从 1 起）

    @property
    def text(self) -> str:
        return _MARK.sub("", self.raw).strip()

    def cites_at(self, pos: int) -> list[int]:
        """raw 里第 pos 个字符处的值归哪组引用：取它后面最近的一组编号；后面没有就取前面最近的一组。

        模型常写"A [1]，B [2]。"，按整句算引用太粗（一句里分段引用不同资料）。
        """
        groups = [(m.start(), [int(n) for n in _MARK.findall(m.group(0))])
                  for m in re.finditer(r"(?:\[\d+\]\s*)+", self.raw)]
        after = [g for p, g in groups if p >= pos]
        if after:
            return after[0]
        return groups[-1][1] if groups else []


_ABBR = re.compile(r"\b(?:[ap]\.\s?m|i\.e|e\.g|etc|cf|vs|env|p|pp|n°|no|ex|art|min|approx)\.(?=\s)", re.I)
_DOT = "\u2024"        # 缩写里的句点先换成一点前导符，切完句再换回来


def split_sentences(answer: str) -> list[Sentence]:
    """按句末标点和换行切句。句首的编号（"不能。[1]" 这类写在句号后面的）归给上一句。

    "9:00 a.m. to""i.e. …""p. 28" 里的句点不切（12-12 实跑：切开后后半句没有编号，被报成"没标引用"）。
    """
    answer = _ABBR.sub(lambda m: m.group(0).replace(".", _DOT), answer)
    out: list[Sentence] = []
    for part in (p.replace(_DOT, ".") if p else p for p in _SPLIT.split(answer)):
        if part is None or not part.strip():
            continue
        lead = re.match(r"\s*((?:\[\d+\]\s*)+)", part)
        if lead and out:
            # "不能。[1]"里的编号属于上一句；"[2][3] state that …"里的编号是本句的主语。
            # 分不清，两句都算（宽松一点，换来不误报）
            out[-1].raw = out[-1].raw.rstrip() + lead.group(1).strip()
            out[-1].cites += [int(n) for n in _MARK.findall(lead.group(1)) if int(n) not in out[-1].cites]
        if not _MARK.sub("", part).strip():
            continue
        out.append(Sentence(part.strip(), list(dict.fromkeys(int(n) for n in _MARK.findall(part)))))
    return out


# ---------- 精确值抽取和规范化 ----------

_MONTHS = {
    # 法语（含缩写）
    "janvier": 1, "janv": 1, "février": 2, "fevrier": 2, "févr": 2, "fevr": 2, "mars": 3, "avril": 4, "avr": 4,
    "mai": 5, "juin": 6, "juillet": 7, "juil": 7, "août": 8, "aout": 8, "septembre": 9, "sept": 9,
    "octobre": 10, "oct": 10, "novembre": 11, "nov": 11, "décembre": 12, "decembre": 12, "déc": 12, "dec": 12,
    # 英语
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5,
    "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9,
    "october": 10, "november": 11, "december": 12,
}
_MON = "|".join(sorted((re.escape(m) for m in _MONTHS), key=len, reverse=True))
_DATE_PATTERNS = [
    (re.compile(r"(?<!\d)(?:19|20)\d{2}-(\d{2})-(\d{2})(?!\d)"), "iso"),
    (re.compile(rf"\b(\d{{1,2}})(?:er|st|nd|rd|th)?\s+(?:of\s+)?({_MON})\.?(?![a-zé])", re.I), "dm"),
    (re.compile(rf"\b({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.I), "md"),
    (re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]"), "zh"),
    # 日/月：带年份（07/09/2026），或两边都是两位数（07/09）；"Semestre 6/7" 不算日期
    (re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/\d{2,4}(?![\d/])|(?<![\d/])(\d{2})/(\d{2})(?![\d/])"), "num"),
]
_URL = re.compile(r"(?:https?://|www\.)[^\s，。；、）)\]>\"']+", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?:\+33\s?\(?0?\)?\s?|(?<!\d)0)[1-9](?:[\s.\-]?\d{2}){4}(?!\d)")
_AMPM = re.compile(r"(?<![\d.,])(1[0-2]|0?[1-9])(?:[:.]([0-5]\d))?\s*([ap])\.?\s?m\b\.?", re.I)
# "点"也可能是"第 3 点""第 1、2 点""分 3 点说明"：前面是"第"或"、"、或后面跟说明类的词，不算时间
_TIME = re.compile(r"(?<!第)(?<!第 )(?<!、)(?<!、 )(?<![\d.,A-Za-z])([01]?\d|2[0-3])"
                   r"(?:\s*(?:h|H|点(?!说明|内容|要求|理由|原因|建议))\s*([0-5]\d)?|[:：]([0-5]\d))(?!\d)")
_WAN = re.compile(r"(\d+(?:[.,]\d+)?)\s*万")
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:[ .,]\d{3})+(?![\d])")
_NUM = re.compile(r"(?<![\dA-Za-z])\d+(?:[.,]\d+)?(?![\d])")
# 小整数（1–2 位）只有后面跟单位时才核对："两类""第 3 点"太常见
_UNIT = re.compile(
    r"\s*(?:€|欧元|欧|euros?|%|％|天|日|days?|jours?|小时|hours?|heures?|分钟|min(?:utes?)?|周|星期|weeks?|semaines?|"
    r"个月|months?|mois|年|years?|ans?\b|学分|ECTS|crédits?|credits?|条|次|人|名|个|所|家|门|项|位|places?|"
    r"students?|étudiants?)", re.I)
_UNITS_W = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9,
    "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14, "quinze": 15, "seize": 16,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_TENS_W = {"vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60,
           "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60}
_WORD_NUM = re.compile(
    rf"\b(?:({'|'.join(_TENS_W)})(?:[- ](?:et[- ])?({'|'.join(_UNITS_W)}))?|(dix)-({'|'.join(_UNITS_W)})|"
    rf"({'|'.join(_UNITS_W)}))\b", re.I)


def _word_numbers(text: str) -> set[str]:
    """原文里写成单词的数字（trois électifs、vingt-deux semaines、four weeks），只在原文这边用。"""
    out = set()
    for m in _WORD_NUM.finditer(text):
        tens, unit, dix, dix_unit, alone = (g.lower() if g else g for g in m.groups())
        if tens:
            out.add(str(_TENS_W[tens] + (_UNITS_W[unit] if unit else 0)))
        elif dix:
            out.add(str(10 + _UNITS_W[dix_unit]))
        else:
            out.add(str(_UNITS_W[alone]))
    return out


_SPOKEN = [(re.compile(r"半小时|半个小时"), "30"), (re.compile(r"一刻钟"), "15")]


def _norm_num(s: str) -> str:
    s = s.replace(",", ".")
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f == int(f) else str(f)


def _norm_url(u: str) -> str:
    u = re.sub(r"^(?:https?://)?(?:www\.)?", "", u.lower()).rstrip(".,;:!?/")
    return u


def _clean(text: str) -> str:
    return text.replace(" ", " ").replace(" ", " ").replace(" ", " ")


@dataclass
class Values:
    urls: set
    emails: set
    phones: set
    dates: set      # (日, 月)
    times: set      # (时, 分)
    numbers: set    # 规范化后的数字串
    checked: list   # 回答这边要核对的 (种类, 原文写法, 规范化值, 位置)；从原文抽时不用


def extract(text: str, strict: bool = True) -> Values:
    """抽出精确值。strict=True（回答这边）：小整数没单位就不核对；strict=False（原文这边）：全收。"""
    text = _clean(text)
    v = Values(set(), set(), set(), set(), set(), set(), [])
    if not strict:
        v.numbers.update(_norm_num(n) for n in re.findall(r"\d+(?:[.,]\d+)?", text))
        v.numbers |= _word_numbers(text)
    spans: list[tuple[int, int]] = []

    def take(m, kind, val):
        spans.append(m.span())
        getattr(v, kind).add(val)
        v.checked.append((kind, m.group(0).strip(), val, m.start()))

    for m in _URL.finditer(text):
        take(m, "urls", _norm_url(m.group(0)))
    for m in _EMAIL.finditer(text):
        if not any(a <= m.start() < b for a, b in spans):
            take(m, "emails", m.group(0).lower())
    for m in _PHONE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        digits = "0" + digits[2:].lstrip("0") if digits.startswith("33") else digits
        take(m, "phones", digits)

    masked = list(text)
    for a, b in spans:
        masked[a:b] = " " * (b - a)
    text = "".join(masked)

    def mask(m):
        return " " * (m.end() - m.start())

    for pat, order in _DATE_PATTERNS:
        for m in pat.finditer(text):
            a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            if order == "iso":
                d, mo = int(b), int(a)
            elif order == "dm":
                d, mo = int(a), _MONTHS[b.lower().rstrip(".")]
            elif order == "md":
                d, mo = int(b), _MONTHS[a.lower().rstrip(".")]
            elif order == "zh":                 # "9 月 7 日"：先月后日
                d, mo = int(b), int(a)
            else:                               # "07/09/2026"：法国写法，先日后月
                d, mo = int(a), int(b)
            if 1 <= d <= 31 and 1 <= mo <= 12:
                v.dates.add((d, mo))
                v.checked.append(("dates", m.group(0).strip(), (d, mo), m.start()))
        text = pat.sub(mask, text)
    for m in _AMPM.finditer(text):
        h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
        val = (h, int(m.group(2) or 0))
        v.times.add(val)
        v.checked.append(("times", m.group(0).strip(), val, m.start()))
    text = _AMPM.sub(mask, text)
    for m in _TIME.finditer(text):
        # "8h30""9:00""17 点"；单独的"24 h"这类时长也会被当成时间，两边一样处理，不影响比对
        # "S3: 16 semaines" 不算：冒号写法要紧挨着（9:00），12-12 实跑的误报
        val = (int(m.group(1)), int(m.group(2) or m.group(3) or 0))
        v.times.add(val)
        v.checked.append(("times", m.group(0).strip(), val, m.start()))
    text = _TIME.sub(mask, text)

    for pat, val in _SPOKEN:
        for m in pat.finditer(text):
            v.numbers.add(val)
            v.checked.append(("numbers", m.group(0), val, m.start()))
        text = pat.sub(mask, text)
    for m in _WAN.finditer(text):
        val = _norm_num(str(round(float(m.group(1).replace(",", ".")) * 10000)))
        v.numbers.add(val)
        v.checked.append(("numbers", m.group(0), val, m.start()))
    text = _WAN.sub(mask, text)
    for m in _THOUSANDS.finditer(text):
        val = re.sub(r"[ .,]", "", m.group(0))
        v.numbers.add(_norm_num(val))
        v.checked.append(("numbers", m.group(0), _norm_num(val), m.start()))
    text = _THOUSANDS.sub(mask, text)
    for m in _NUM.finditer(text):
        raw = m.group(0)
        val = _norm_num(raw)
        if not strict:
            v.numbers.add(val)
            continue
        digits = len(raw.split(".")[0].split(",")[0])
        if digits >= 3 or _UNIT.match(text, m.end()):
            v.numbers.add(val)
            v.checked.append(("numbers", raw, val, m.start()))
    if not strict:
        v.checked = []
    return v


def _present(kind: str, val, src: Values, src_text: str) -> bool:
    if kind == "urls":
        return any(val in u or u in val for u in src.urls) or val in _norm_url(src_text)
    if kind == "emails":
        return val in src.emails
    if kind == "phones":
        return val in src.phones
    if kind == "dates":
        # 原文"14 & 15/01/2027"只能认出 15 日：同月有日期、且日子作为数字出现，也算有
        return val in src.dates or (str(val[0]) in src.numbers and any(m == val[1] for _, m in src.dates))
    if kind == "times":
        # "9 点"在原文里可能写成"9h"（时间）或只是数字（"de 9 à 12"）
        return val in src.times or (val[1] == 0 and str(val[0]) in src.numbers)
    return val in src.numbers or val in {f"{h}" for h, _ in src.times}


# ---------- 检查 ----------

@dataclass
class Issue:
    kind: str       # not_in_cited / uncited_exact / archived_no_notice
    sentence: str
    value: str = ""
    detail: str = ""


_ABSENT = re.compile(r"没有|没写|未写|未提|未给|无法确认|找不到|not (?:stated|specified|mentioned|given)|"
                     r"no information|do(?:es)? not (?:state|say|mention|specify)|ne (?:précise|mentionne|indique) pas|"
                     r"aucune? ", re.I)

_TIMELY = re.compile(
    r"归档|旧版|旧的|过期|失效|早期|以前的|当时|最新通知|archived|outdated|out of date|older|old version|previous|"
    r"no longer|archivé|ancien|obsolète|périmé|plus à jour|n'est plus|"
    r"(?:20\d\d\s*[-/–]\s*\d{2,4}|上一|下一|这一|其他)\s*学年|学年(?:的)?(?:版本|规定|资料)|还没(?:发布|生效)|尚未(?:发布|生效)|"
    r"academic year|année universitaire|not yet|pas encore", re.I)


def _source_text(s: dict) -> str:
    # 出处（文档名、学年、日期）也算原文：评判和生成都看得到它，"2026-27 指南写……"不算编造
    return f"{s.get('citation', '')}\n{s.get('text', '')}"


def check_with_meta(
    answer: str,
    sources: list[dict],
    *,
    question: str = "",
    conditions: dict | None = None,
    condition_align: bool = False,
) -> tuple[list[Issue], dict | None]:
    """与 check() 相同，但在 condition_align=True 时一并返回最终对齐状态与未核实明细。

    默认 condition_align=False 时返回 (issues, None)，与既有行为完全一致。
    """
    issues = check(answer, sources, question=question, conditions=conditions, condition_align=False)
    if not condition_align:
        return issues, None
    from app.verify_conditions import check_conditions
    align = check_conditions(answer, sources, question=question, conditions=conditions)
    seen = {(i.kind, i.sentence, i.value) for i in issues}
    for i in align.issues:
        key = (i.kind, i.sentence, i.value)
        if key not in seen:
            seen.add(key)
            issues.append(i)
    meta = {
        "status": align.status,
        "checked_claims": align.checked_claims,
        "verified_claims": align.verified_claims,
        "unverified_claims": list(align.unverified_claims),
        "indeterminate_reasons": list(dict.fromkeys(align.indeterminate_reasons)),
    }
    return issues, meta


def check(
    answer: str,
    sources: list[dict],
    *,
    question: str = "",
    conditions: dict | None = None,
    condition_align: bool = False,
) -> list[Issue]:
    """sources：回答里引用到的资料，按 [1] [2] … 排好（Answer.sources 或存盘结果里的 sources）。

    condition_align=False（默认）时与旧版逐字节等价；
    condition_align=True 时在原有精确值与时效检查基础上，追加零模型调用的通用条件与版本对齐检查（T12）。
    """
    by_n = {int(s["n"]): s for s in sources}
    texts = {n: _source_text(s) for n, s in by_n.items()}
    src_vals = {n: extract(t, strict=False) for n, t in texts.items()}

    def present(kind, val, n):
        return _present(kind, val, src_vals[n], texts[n])

    issues: list[Issue] = []
    cited_all = {int(n) for n in _MARK.findall(answer)}
    sents = split_sentences(answer)
    for i, sent in enumerate(sents):
        if sent.text.rstrip().endswith((":", "：")) and not sent.cites:
            # 总起句（"两种说法都存在："）的依据在后面的列表里
            sent = Sentence(sent.raw, [n for t in sents[i + 1:i + 6] for n in t.cites])
        masked = _MARK.sub(lambda m: " " * len(m.group(0)), sent.raw)    # 遮掉编号，位置不变
        vals = extract(masked, strict=True)
        if not vals.checked:
            continue
        if not any(n in by_n for n in sent.cites):
            # 没标引用的句子多是复述前后句已引用过的数值（"费用为 10 欧元。""两种说法并存"），
            # 只有数值在回答引用过的资料里都找不到时才报（12-12 实跑：按句报时 11 条里多数是这种）
            if _ABSENT.search(sent.text):
                continue            # "资料中没有 2026-27 学年的规定"：在说资料缺什么，数值不是断言
            cited_any = [n for n in by_n if n in cited_all]
            absent = [c for c in vals.checked if not any(present(c[0], c[2], n) for n in cited_any)]
            if absent:
                issues.append(Issue("uncited_exact", sent.text, "、".join(c[1] for c in absent),
                                    "含精确值的句子没有标引用，所引资料里也找不到"))
            continue
        for kind, raw, val, pos in vals.checked:
            cited = [n for n in sent.cites_at(pos) if n in by_n]
            if any(present(kind, val, n) for n in cited):
                continue
            if any(present(kind, val, n) for n in sent.cites if n in by_n):
                continue                    # 同一句的其他引用里有：分段归属不准，不报
            elsewhere = [n for n in by_n if present(kind, val, n)]
            detail = (f"在 [{']['.join(map(str, elsewhere))}] 里有，引用标错了" if elsewhere
                      else f"所引 [{']['.join(map(str, cited))}] 里没有")
            issues.append(Issue("not_in_cited", sent.text, raw, detail))
    if any(needs_notice(s.get("validity", ""), s.get("version", "")) and int(s["n"]) in cited_all for s in sources) \
            and not _TIMELY.search(answer):
        issues.append(Issue("archived_no_notice", "", "", "引用了不是当前适用版本的资料（archived 或版本规则判为过时），正文没有时效说明"))
    if condition_align:
        from app.verify_conditions import check_conditions
        align = check_conditions(answer, sources, question=question, conditions=conditions)
        seen = {(i.kind, i.sentence, i.value) for i in issues}
        for i in align.issues:
            key = (i.kind, i.sentence, i.value)
            if key not in seen:
                seen.add(key)
                issues.append(i)
    return issues
