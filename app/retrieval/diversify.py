"""检索结果去重：让前 k 条尽量是不同的信息。

搜 "visa" 时前 5 条里真正不同的只有 3 条，名额被三种重复占掉：
同一节被切成几块都命中、同一页的法语版和英语版都命中、一份不太相关的文件反复出现。
后面接大模型生成回答时，前 k 条就是它能看到的全部材料，所以要去重。

做法（按顺序）：
1. 同一节只留一条：取最高分，把这一节命中的几块按原文顺序拼起来。
   拼接后最长 MAX_SECTION_CHARS 字：按得分从高到低挑块，放不下的丢掉，再按原文顺序拼。
   原来是先按原文顺序拼完再在生成时截前 1500 字，得分高的块排在后面就被截掉了：
   dev-043 的"8 个实验室"在一条 10737 字的结果里，检索评测算命中，生成时模型根本没看到（2026-12-10）
2. 翻译合并：两份文档互为翻译、而且是同一位置的章节，合成一条，另一种语言记在 also_in 里
   限制：现在只知道"整份文档"互为翻译。网页的章节 id 按位置编号（h3、h4……），中英法页面结构相同，
   位置相同就是同一节；PDF 的章节 id 按标题生成，两种语言不同，所以 PDF 暂不合并（段落级对齐留到 v1.0）
3. 每份文档最多 per_doc 条，避免一份文件霸榜
"""
from app.retrieval.hits import Hit

MAX_SECTION_CHARS = 1700   # 一条结果最长多少字，生成时模型看到的就是这些；单个 chunk 最长约 1660 字，不会被截
SEP = " … "


def _position(section_id: str) -> str:
    return section_id.split("#", 1)[1] if "#" in section_id else section_id


def _strip_prefix(text: str) -> str:
    """去掉 chunk 开头的 [章节路径]，拼接同一节的后续几块时用。"""
    return text.split("] ", 1)[1] if text.startswith("[") and "] " in text else text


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
                     and h.source_url.startswith("http")), None)          # 只合并网页（见文件开头的限制）
        if twin:
            twin.also_in.append(h.citation)
        else:
            kept.append(h)
    return kept


def cap_per_doc(hits: list[Hit], per_doc: int) -> list[Hit]:
    count: dict[str, int] = {}
    out = []
    for h in hits:
        if count.get(h.doc_id, 0) < per_doc:
            out.append(h)
            count[h.doc_id] = count.get(h.doc_id, 0) + 1
    return out


def diversify(hits: list[Hit], k: int, per_doc: int = 2) -> list[Hit]:
    return cap_per_doc(merge_translations(merge_sections(hits)), per_doc)[:k]
