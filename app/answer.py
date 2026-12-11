"""回答生成：检索结果编号 → 大模型只引用编号作答 → 代码校验编号、换成完整出处。

为什么引用由代码生成（schema 第 5 节）：文枢踩过坑，生成和校验两边各自约定引用格式，对不上就反复重写。
这里模型只写 [1] [2] 这样的编号，编号对应哪条原文、出处长什么样，全部由代码决定。

v0.1 的校验只做格式层面：编号是否存在、有没有标出处、依据是否已过期。
"引用的条款里确实有这个结论"留到 v0.5 的校验步骤。
"""
import re
from dataclasses import dataclass, field

from app.config import settings
from app.ingest.chunker import detect_lang
from app.llm import LLMError, LLMFormatError, chat_json
from app.retrieval.diversify import MAX_SECTION_CHARS
from app.retrieval.hits import Hit

# 一条结果最长多少字：长度在检索去重时就控制好了（按得分挑块），这里只是保险，正常不会再截
MAX_SOURCE_CHARS = MAX_SECTION_CHARS

SYSTEM = """你是法国 Centrale Lille 的校园制度问答助手，帮国际学生查学校规章、流程和生活信息。
规则：
1. 只根据下面编号的【资料】回答，不要用你自己的知识补充。资料里没写的数字、日期、金额、电话、网址、部门，一律不要写。
2. 每一句事实后面标上依据的资料编号，如 [1] 或 [2][3]。编号只能用资料里出现的。开头的结论句（"可以。""不能。"）也要标依据的编号；说两份资料一致或不一致时，两份的编号都要标。
3. 用和问题相同的语言回答（中文问题用中文，英文问题用英文，法文问题用法文）。关键的法语术语可以在括号里保留原文。
4. 资料不足以回答时，found 设为 false，answer 里简短说明没有找到依据；如果资料里提到了负责这件事的部门或联系方式，告诉用户可以去问哪里（同样要标编号）。
5. 原文里的限定条件（适用于哪个项目、哪类学生、什么时间，如"非工作时间""交换生""2026-27 学年"）要照写，不要省掉，也不要换成意思不同的词；要提写给别的项目或别的学生的规定，必须点明它适用于谁。
6. 同一件事资料之间说法不一致时（比如同一个数字不同），每种说法都写出来，说明各自来自哪份资料、什么日期；只有一份资料说法不同也要写。只有标了 archived 的资料才提醒"可能已过期"。
7. 简洁：先给结论，再分点补充。中文不超过 250 字，英文、法文不超过 180 词。
只输出 JSON：{"found": true 或 false, "answer": "回答正文"}"""

NOT_FOUND = {
    "zh": "抱歉，在已收录的学校文档里没有找到能回答这个问题的依据。建议直接咨询学校相关部门。",
    "en": "Sorry, I could not find anything in the indexed school documents that answers this question. "
          "Please contact the relevant school office.",
    "fr": "Désolé, je n'ai trouvé aucun passage des documents de l'école qui réponde à cette question. "
          "Merci de contacter le service concerné.",
}


@dataclass
class Answer:
    text: str
    found: bool
    sources: list[dict] = field(default_factory=list)    # 只包含回答里真正引用到的，按 [1] [2] … 重新编号
    warnings: list[str] = field(default_factory=list)
    error: str | None = None                             # 大模型调用失败时的原因


def question_lang(q: str) -> str:
    if re.search(r"[一-鿿]", q):
        return "zh"
    return detect_lang(q, "fr+en")


# 生成和评判（evals/run_answer.py）用同一句标记：评判看不到它时，"该资料已归档"会被误判成不支持
ARCHIVED_NOTE = "｜状态：archived（旧版本，可能已过期）"


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        text = h.text if len(h.text) <= MAX_SOURCE_CHARS else h.text[:MAX_SOURCE_CHARS] + "……"
        # 只标 archived：标出 unknown 时，模型会把"状态未知"也说成"可能已过期"（实测"第二次考试"）
        status = ARCHIVED_NOTE if h.validity == "archived" else ""
        blocks.append(f"[{i}] 出处：{h.citation}{status}\n{text}")
    return "\n\n".join(blocks)


_GROUP = re.compile(r"[\[【]\s*(\d+(?:\s*[,，、]\s*\d+)*)\s*[\]】]")   # [1]、[1, 3]、【2】都认
_ONE = re.compile(r"\[(\d+)\]")


def normalize_markers(text: str) -> str:
    """把 [1, 3]、【2】这类写法统一成 [1][3]、[2]。"""
    return _GROUP.sub(lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))), text)


def renumber(text: str, n_sources: int) -> tuple[str, list[int], list[int]]:
    """按第一次出现的顺序把编号改成 1、2、3……；不存在的编号删掉。

    返回 (新文本, 用到的原编号列表（按新编号顺序）, 不存在的原编号)。
    """
    text = normalize_markers(text)
    order, invalid = [], []
    for m in _ONE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_sources:
            if n not in order:
                order.append(n)
        elif n not in invalid:
            invalid.append(n)
    new_id = {old: i for i, old in enumerate(order, 1)}

    def sub(m):
        n = int(m.group(1))
        return f"[{new_id[n]}]" if n in new_id else ""
    text = _ONE.sub(sub, text)
    text = re.sub(r"(\[\d+\])(?:\1)+", r"\1", text)        # [1][1] → [1]
    text = re.sub(r"[ \t]+([。，、；：.,;:!?！？])", r"\1", text)   # 删掉编号后留下的"C ." → "C."
    return text.strip(), order, invalid


def source_entry(n: int, h: Hit) -> dict:
    return {"n": n, "citation": h.citation, "doc_id": h.doc_id, "source_url": h.source_url,
            "validity": h.validity, "access": h.access, "also_in": h.also_in, "text": h.text}


RETRY_TEMPERATURE = 0.2       # 温度 0 时同样的提示很可能原样再坏一次


def call_with_format_retry(prompt: str) -> tuple[dict, str | None]:
    """V0：模型输出格式不对（坏 JSON、截断）时重试一次；超时、HTTP 错误不重试，直接抛出。

    重试温度放到 0.2；截断引起的，max_tokens 加大一半。第二次仍失败就抛出，由调用方走 error 分支。
    返回 (结果, 第一次的格式错误；没重试时是 None)。
    """
    max_tokens = settings.answer_max_tokens
    try:
        return chat_json(prompt, system=SYSTEM, max_tokens=max_tokens, timeout=settings.answer_timeout), None
    except LLMFormatError as e:
        first = str(e)
        if e.truncated:
            max_tokens = int(max_tokens * 1.5)
    data = chat_json(prompt, system=SYSTEM, max_tokens=max_tokens, timeout=settings.answer_timeout,
                     temperature=RETRY_TEMPERATURE)
    return data, first


def generate(q: str, hits: list[Hit]) -> Answer:
    lang = question_lang(q)
    if not hits:
        return Answer(NOT_FOUND[lang], False, warnings=["检索没有返回任何结果"])
    if not settings.deepseek_api_key:
        return Answer("", False, error="没有配置 DEEPSEEK_API_KEY，无法生成回答；下面是检索到的原文",
                      sources=[source_entry(i, h) for i, h in enumerate(hits, 1)])

    prompt = f"【资料】\n{build_context(hits)}\n\n【问题】\n{q}"
    try:
        data, retried = call_with_format_retry(prompt)
    except LLMError as e:
        return Answer("", False, error=f"大模型调用失败（{e}）；下面是检索到的原文",
                      sources=[source_entry(i, h) for i, h in enumerate(hits, 1)])

    raw = data.get("answer") if isinstance(data.get("answer"), str) else ""
    found = data.get("found") is not False and bool(raw.strip())
    text, order, invalid = renumber(raw, len(hits))
    sources = [source_entry(i, hits[old - 1]) for i, old in enumerate(order, 1)]

    warnings = []
    if retried:
        warnings.append(f"第一次输出格式有误，已重试一次（{retried}）")
    if invalid:
        warnings.append(f"去掉了不存在的引用编号：{invalid}")
    if found and not order:
        warnings.append("回答没有标出处，可能不可靠")
    if any(s["validity"] == "archived" for s in sources):
        warnings.append("部分依据来自已归档的旧版本文档，可能已过期")
    if not found and not text:
        text = NOT_FOUND[lang]
    return Answer(text, found, sources, warnings)
