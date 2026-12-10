from app.retrieval.diversify import diversify, merge_sections
from app.retrieval.hits import Hit


def hit(cid: str, score: float, doc: str, section: str, seq: int = 0, url: str = "https://x",
        translation_of: str | None = None, text: str = "") -> Hit:
    return Hit(cid, score, text or f"[S] texte {cid}", "fr", doc, doc, [doc, section], None, None, None,
               "active", "public", url, section_id=f"{doc}#{section}", seq=seq,
               translation_of=translation_of, chunk_ids=[cid])


def test_same_section_merged_in_original_order():
    hits = [hit("a:1", 9, "d1", "h3", seq=1, text="[Visa] deuxième"),
            hit("a:0", 8, "d1", "h3", seq=0, text="[Visa] premier")]
    out = diversify(hits, k=5)
    assert len(out) == 1
    assert out[0].chunk_ids == ["a:1", "a:0"] and out[0].score == 9
    assert out[0].text == "[Visa] premier … deuxième"          # 按原文顺序拼，后面的块去掉路径前缀


def test_at_most_two_hits_per_document():
    hits = [hit(f"p:{i}", 10 - i, "policy", f"h{i}") for i in range(4)] + [hit("g:0", 5, "guide", "h1")]
    out = diversify(hits, k=5)
    assert [h.doc_id for h in out] == ["policy", "policy", "guide"]


def test_web_translations_of_same_section_merged():
    hits = [hit("fr:0", 9, "cl-070", "h6", translation_of="cl-071"),
            hit("en:0", 8, "cl-071", "h6", translation_of="cl-070")]
    out = diversify(hits, k=5)
    assert len(out) == 1 and out[0].doc_id == "cl-070"
    assert out[0].also_in and "cl-071" in out[0].also_in[0]


def test_translations_of_different_sections_not_merged():
    hits = [hit("fr:0", 9, "cl-070", "h6", translation_of="cl-071"),
            hit("en:0", 8, "cl-071", "h2", translation_of="cl-070")]
    assert len(diversify(hits, k=5)) == 2


def test_pdf_translations_not_merged():
    # PDF 的章节 id 按标题生成，两种语言不同，暂不合并（只知道整份文档互为翻译）
    hits = [hit("fr:0", 9, "cl-132", "x", url="ENT", translation_of="cl-123"),
            hit("en:0", 8, "cl-123", "x", url="ENT", translation_of="cl-132")]
    assert len(diversify(hits, k=5)) == 2


def test_long_section_keeps_best_chunks_within_limit():
    # 同一节命中很多块时，按得分挑块、总长不超过上限，再按原文顺序拼（dev-043：得分高的块排在后面被截掉）
    hits = [hit("a:5", 9, "d1", "h3", seq=5, text="[S] " + "x" * 600),
            hit("a:0", 8, "d1", "h3", seq=0, text="[S] " + "y" * 600),
            hit("a:2", 7, "d1", "h3", seq=2, text="[S] " + "z" * 600)]
    out = merge_sections(hits, max_chars=1300)
    assert out[0].chunk_ids == ["a:5", "a:0"]               # 第三块放不下，丢掉
    assert out[0].text == "[S] " + "y" * 600 + " … " + "x" * 600
    assert len(out[0].text) <= 1300
