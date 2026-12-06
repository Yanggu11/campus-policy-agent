from app.retrieval.tokenize import tokenize_doc, tokenize_query


def test_french_elision_and_stopwords():
    toks = tokenize_doc("L'absence de l'élève", "fr")
    assert "absenc" in toks and "elev" in toks
    assert not {"le", "la", "de", "l"} & set(toks)


def test_plural_and_singular_share_stem():
    assert tokenize_doc("rattrapages", "fr") == tokenize_doc("rattrapage", "fr")


def test_query_without_accents_matches_accented_doc():
    # 用户输入不带重音，文档带重音：词干化之后统一去重音，才能对上
    assert set(tokenize_query("evaluation")) & set(tokenize_doc("évaluation", "fr"))


def test_hyphenated_term_kept_whole_and_split():
    toks = tokenize_doc("Valider le VLS-TS", "fr")
    assert {"vls-ts", "vls", "ts"} <= set(toks)


def test_grade_with_plus_kept():
    assert "a+" in tokenize_query("note A+")


def test_chinese_segmented_and_latin_terms_kept():
    toks = tokenize_query("CVEC 要交多少钱")
    assert "cvec" in toks and "多少" in toks
    assert "要" not in toks or len(toks) > 2          # 中文按词切，不是按字切
