from app.retrieval.diversify import diversify, merge_sections, merge_translations
from app.retrieval.hits import Hit


def hit(cid: str, score: float, doc: str, section: str, seq: int = 0, url: str = "https://x",
        translation_of: str | None = None, text: str = "", path: list[str] | None = None,
        lang: str = "fr") -> Hit:
    return Hit(cid, score, text or f"[S] texte {cid}", lang, doc, doc, path or [doc, section], None, None, None,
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


def test_same_number_different_topic_not_merged_cl016_cl017_h12():
    # 真实回归（dev-047）：cl-016#h12 地理协调教师 vs cl-017#h12 FLE 与数学辅导，同编号异义必须都保留
    fr_math = hit(
        "cl-017#h12:0", 9.0, "cl-017", "h12", lang="fr", translation_of="cl-016",
        path=["Accueil et accompagnement", "Cours de Français Langue Étrangère et de mathématiques"],
        text="[Accueil et accompagnement › Cours de Français Langue Étrangère et de mathématiques] "
             "La semaine d'accueil et d'intégration inclut également des cours en Français Langue Étrangère (FLE). "
             "Les étudiants inscrits en double diplôme à l'École Centrale de Lille bénéficient de cours de soutien en mathématiques.",
    )
    en_coord = hit(
        "cl-016#h12:0", 8.0, "cl-016", "h12", lang="en", translation_of="cl-017",
        path=["Welcome and support", "Geographical coordinators"],
        text="[Welcome and support › Geographical coordinators] "
             "A team of 13 designated teachers, distributed by geographical area, is available to support you "
             "with the pedagogical aspects of your program at Centrale Lille.",
    )
    out = merge_translations([fr_math, en_coord])
    assert [h.section_id for h in out] == ["cl-017#h12", "cl-016#h12"]
    assert out[0].also_in == [] and out[1].also_in == []


def test_genuine_web_translations_merged_by_heading_anchors_or_cognates():
    # 1) 标题一致 + 锚点呼应（Le wifi / Wi-Fi）
    wifi_fr = hit(
        "cl-080#h3:0", 9.0, "cl-080", "h3", lang="fr", translation_of="cl-081",
        path=["Outils numériques", "Le wifi"],
        text="[Le wifi] Connectez-vous au réseau Eduroam sur le campus via https://ent.centralelille.fr.",
    )
    wifi_en = hit(
        "cl-081#h3:0", 8.0, "cl-081", "h3", lang="en", translation_of="cl-080",
        path=["Digital tools", "Wi-Fi"],
        text="[Wi-Fi] Connect to the Eduroam network on campus via https://ent.centralelille.fr.",
    )
    out_wifi = merge_translations([wifi_fr, wifi_en])
    assert len(out_wifi) == 1 and out_wifi[0].doc_id == "cl-080"
    assert len(out_wifi[0].also_in) == 1 and "cl-081" in out_wifi[0].also_in[0]

    # 2) 标题不同语种无同源词，但共享高比例精确锚点（金额/网址）+ 正文呼应（Coût de la vie / Cost of living）
    cost_fr = hit(
        "cl-021#h2:0", 9.0, "cl-021", "h2", lang="fr", translation_of="cl-020",
        path=["Financer sa mobilité", "Coût de la vie"],
        text="[Coût de la vie] Le budget mensuel varie entre 650 et 900 euros : logement CROUS 250 euros, "
             "transport 32 euros, alimentation 200 euros, assurance 170 euros.",
    )
    cost_en = hit(
        "cl-020#h2:0", 8.0, "cl-020", "h2", lang="en", translation_of="cl-021",
        path=["Financing your mobility", "Cost of living"],
        text="[Cost of living] The monthly budget ranges between 650 and 900 euros: CROUS housing 250 euros, "
             "transport 32 euros, food 200 euros, insurance 170 euros.",
    )
    out_cost = merge_translations([cost_fr, cost_en])
    assert len(out_cost) == 1 and out_cost[0].doc_id == "cl-021"
    assert len(out_cost[0].also_in) == 1 and "cl-020" in out_cost[0].also_in[0]


def test_reordered_or_shifted_sections_not_merged():
    # 章节顺序变化 / 板块重排（如 cl-082#h2 Relations entreprises vs cl-083#h2 Finding a Student Job）
    fr_rel = hit(
        "cl-082#h2:0", 9.0, "cl-082", "h2", lang="fr", translation_of="cl-083",
        path=["Entreprises et entrepreneuriat", "Le service des relations entreprises"],
        text="[Le service des relations entreprises] Séverine Lerouge, Responsable Relations Entreprises, "
             "Bureau A-017, severine.lerouge@centralelille.fr, contact pour les partenariats entreprises.",
    )
    en_job = hit(
        "cl-083#h2:0", 8.0, "cl-083", "h2", lang="en", translation_of="cl-082",
        path=["Business and entrepreneurship", "Finding a Student Job"],
        text="[Finding a Student Job] Several options exist to find a part-time student job in Lille: "
             "tutoring, retail stores, hospitality, and seasonal campus roles during the semester.",
    )
    out = merge_translations([fr_rel, en_job])
    assert [h.section_id for h in out] == ["cl-082#h2", "cl-083#h2"]
    assert out[0].also_in == []

    # 相邻委员会错位（cl-084#h11 Le conseil des études vs cl-085#h11 The Scientific Council）
    fr_etudes = hit(
        "cl-084#h11:0", 9.0, "cl-084", "h11", lang="fr", translation_of="cl-085",
        path=["S'investir", "Le conseil des études"],
        text="[Le conseil des études] Le conseil des études est composé de 20 membres et donne son avis "
             "sur les formations, les règlements des études et la vie pédagogique de l'établissement.",
    )
    en_sci = hit(
        "cl-085#h11:0", 8.0, "cl-085", "h11", lang="en", translation_of="cl-084",
        path=["Get involved", "The Scientific Council"],
        text="[The Scientific Council] The Scientific Council advises the board on research strategy, "
             "doctoral schools, laboratory partnerships, and scientific policy across the institute.",
    )
    out2 = merge_translations([fr_etudes, en_sci])
    assert [h.section_id for h in out2] == ["cl-084#h11", "cl-085#h11"]


def test_granularity_mismatch_length_ratio_keeps_both():
    # 粒度不等（如 cl-084#h5 仅 1 节 vs cl-085#h5 合并了两节正文）：不能吞掉包含额外内容的一侧
    fr_short = hit(
        "cl-084#h5:0", 9.0, "cl-084", "h5", lang="fr", translation_of="cl-085",
        path=["S'investir", "La vie associative"],
        text="[La vie associative] La vie associative est un élément central de l'expérience étudiante.",
    )
    en_combined = hit(
        "cl-085#h5:0", 8.0, "cl-085", "h5", lang="en", translation_of="cl-084",
        path=["Get involved", "Club life"],
        text="[Club life] Club life is a central part of the student experience. "
             "Centrale Lille Associations (CLA) is the coordinating body for more than 70 student associations "
             "across sports, culture, humanitarian work, entrepreneurship, and technical projects.",
    )
    out = merge_translations([fr_short, en_combined])
    assert [h.section_id for h in out] == ["cl-084#h5", "cl-085#h5"]


def test_unconfirmed_same_position_section_conservatively_kept():
    # 无同源词、无锚点、无法确认时保守保留两段
    a = hit("fr:0", 9.0, "cl-070", "h10", lang="fr", translation_of="cl-071",
            path=["Scolarité", "L'assiduité"], text="[L'assiduité] La présence aux cours est obligatoire.")
    b = hit("en:0", 8.0, "cl-071", "h10", lang="en", translation_of="cl-070",
            path=["Academic affairs", "Attendance"], text="[Attendance] Coming to every class is mandatory.")
    out = merge_translations([a, b])
    assert len(out) == 2


def test_amount_conflict_keeps_both_in_either_order():
    # P0 回归：cl-074#h6 法文写 200€，cl-075#h6 英文写 €55 to €200，无论谁排在前面都必须保留双方
    fr = hit(
        "cl-074#h6:0", 9.0, "cl-074", "h6", lang="fr", translation_of="cl-075",
        path=["Aides financières", "La carte Génération #HDF pour les apprentis"],
        text="[La carte Génération #HDF pour les apprentis] Pour les apprentis (IG2I), il est possible de "
             "bénéficier de la carte Génération d'une valeur de 200€ ! Je me renseigne ici. "
             "La validation de la carte se fera après l'inscription auprès de Coralie Toursel.",
    )
    en = hit(
        "cl-075#h6:0", 8.0, "cl-075", "h6", lang="en", translation_of="cl-074",
        path=["Financial aid", "The Génération #HDF card"],
        text="[The Génération #HDF card] For apprentices (IG2I) it is possible to receive financial assistance "
             "ranging from €55 to €200 with the Génération HDF card. Find out more here. "
             "The card will be validated after registration with Coralie Toursel.",
    )
    out_fr_first = merge_translations([fr, en])
    assert [h.section_id for h in out_fr_first] == ["cl-074#h6", "cl-075#h6"]
    assert out_fr_first[0].also_in == [] and out_fr_first[1].also_in == []

    # 反向顺序（英文得分更高排在前）同样保留双方
    en_high = hit(
        "cl-075#h6:0", 9.5, "cl-075", "h6", lang="en", translation_of="cl-074",
        path=en.path, text=en.text,
    )
    fr_low = hit(
        "cl-074#h6:0", 8.0, "cl-074", "h6", lang="fr", translation_of="cl-075",
        path=fr.path, text=fr.text,
    )
    out_en_first = merge_translations([en_high, fr_low])
    assert [h.section_id for h in out_en_first] == ["cl-075#h6", "cl-074#h6"]
    assert out_en_first[0].also_in == [] and out_en_first[1].also_in == []


def test_same_amount_different_formats_still_merged():
    # 同金额的不同表达方式（符号位置、小数点/逗号、千位空格/逗号、区间写法）应视为一致并正常合并
    cases = [
        # 1) 105,00 € vs €105.00
        (
            hit("fr:1", 9.0, "d1", "h6", lang="fr", translation_of="d2", path=["Scolarité", "La CVEC"],
                text="[La CVEC] Le montant de la contribution CVEC est de 105,00 € pour l'année universitaire."),
            hit("en:1", 8.0, "d2", "h6", lang="en", translation_of="d1", path=["Academic affairs", "CVEC"],
                text="[CVEC] The amount of the CVEC contribution is €105.00 for the academic year."),
        ),
        # 2) 30 000 € vs €30,000（千位空格 vs 英文千位逗号）
        (
            hit("fr:2", 9.0, "d1", "h3", lang="fr", translation_of="d2", path=["Mobilité", "Bourse Mermoz"],
                text="[Bourse Mermoz] La bourse Mermoz finance la mobilité internationale des étudiants. "
                     "Le plafond annuel de ressources fiscales est fixé à 30 000 € pour les candidats éligibles."),
            hit("en:2", 8.0, "d2", "h3", lang="en", translation_of="d1", path=["Mobility", "Mermoz grant"],
                text="[Mermoz grant] The Mermoz grant finances international mobility for eligible students. "
                     "The annual fiscal resource ceiling is set at €30,000 for eligible candidates."),
        ),
        # 3) de 55 à 200 € vs €55 to €200（区间写法一致，如 cl-070#h11 / cl-071#h11）
        (
            hit("fr:3", 9.0, "d1", "h11", lang="fr", translation_of="d2", path=["Scolarité", "Carte Génération #HDF"],
                text="[Carte Génération #HDF] La région propose une aide financière de 55 à 200 € pour les apprentis "
                     "inscrits dans un programme académique à Centrale Lille."),
            hit("en:3", 8.0, "d2", "h11", lang="en", translation_of="d1", path=["Academic affairs", "Génération #HDF Card"],
                text="[Génération #HDF Card] The region offers financial assistance ranging from €55 to €200 for apprentices "
                     "enrolled in an academic program at Centrale Lille."),
        ),
        # 4) 0,18 € vs €0.18（小数逗号 vs 小数点）
        (
            hit("fr:4", 9.0, "d1", "h9", lang="fr", translation_of="d2", path=["Santé", "Numéro médical"],
                text="[Numéro médical] Le service médical permanent répond par téléphone. "
                     "Le tarif de la communication est de 0,18 € par minute pour les consultations urgentes."),
            hit("en:4", 8.0, "d2", "h9", lang="en", translation_of="d1", path=["Health", "Medical number"],
                text="[Medical number] The permanent medical service responds by telephone. "
                     "The communication tariff is €0.18 per minute for urgent consultations."),
        ),
    ]
    for a, b in cases:
        out = merge_translations([a, b])
        assert len(out) == 1, f"Expected same-amount translation to merge: {a.section_id}"
        assert len(out[0].also_in) == 1


def test_one_sided_amount_not_merged():
    # 一侧写了具体金额、另一侧未写金额时，保留双方
    fr = hit("fr:5", 9.0, "d1", "h1", lang="fr", translation_of="d2", path=["Scolarité", "Carte CMS"],
             text="[Carte CMS] Le renouvellement de la carte CMS coûte 10 € auprès de la scolarité.")
    en = hit("en:5", 8.0, "d2", "h1", lang="en", translation_of="d1", path=["Academic affairs", "CMS Card"],
             text="[CMS Card] Renewal of the CMS card is processed at the academic affairs office.")
    out = merge_translations([fr, en])
    assert len(out) == 2
