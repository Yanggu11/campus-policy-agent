"""Verifier 规则检查（app/verify.py）。每条用例对应一次离线试跑里遇到的误报或要抓的错。"""
from app.verify import check, extract, split_sentences


def src(n, text, validity="unknown", citation=""):
    return {"n": str(n), "text": text, "validity": validity, "citation": citation or f"[cl-{n:03d} · Doc {n}]"}


def kinds(answer, sources):
    return [i.kind for i in check(answer, sources)]


def test_fabricated_amount_flagged():
    s = [src(1, "La CVEC coûte 105 € pour l'année 2025-2026.")]
    assert kinds("CVEC 是 105 欧元 [1]。", s) == []
    issues = check("CVEC 是 150 欧元 [1]。", s)
    assert [i.kind for i in issues] == ["not_in_cited"] and issues[0].value == "150"


def test_wrong_citation_reported_as_such():
    s = [src(1, "rien"), src(2, "un stage de 22 semaines")]
    issues = check("实习至少 22 周 [1]。另见 [2]。", s)
    assert issues and "引用标错" in issues[0].detail


def test_chinese_date_is_month_first():
    s = [src(1, "Début des cours : 07/09/2026")]
    assert extract("2026 年 9 月 7 日").dates == {(7, 9)}
    assert kinds("开课是 9 月 7 日 [1]。", s) == []
    assert kinds("开课是 9 月 8 日 [1]。", s) == ["not_in_cited"]


def test_compact_day_list_in_source():
    # 原文"14 & 15/01/2027"只能直接认出 15 日
    assert kinds("统考在 1 月 14 日和 15 日 [1]。", [src(1, "Contrôles bloqués : 14 & 15/01/2027")]) == []


def test_french_and_english_month_names():
    s = [src(1, "date limite : 1er mars ; deadline April 15, 2026")]
    assert kinds("截止是 3 月 1 日 [1]，或 April 15 [1]。", s) == []


def test_twelve_hour_clock():
    s = [src(1, "Monday to Friday, from 9:00 a.m. to 12:00 p.m. and from 2:00 p.m. to 5:00 p.m.")]
    assert kinds("Open 9:00–12:00 and 14:00–17:00 [1].", s) == []
    assert kinds("Open 14:00–18:00 [1].", s) == ["not_in_cited"]


def test_number_words_in_source():
    s = [src(1, "un stage de quatre semaines, puis vingt-deux semaines ; trois électifs")]
    assert kinds("先实习 4 周，最后 22 周 [1]；选 3 门 [1]。", s) == []


def test_wan_and_thousands_separators():
    s = [src(1, "plus de 110 000 étudiants"), src(2, "125,000 students")]
    assert kinds("超过 11 万名学生 [1]；另一份写 125 000 名 [2]。", s) == []
    assert kinds("超过 12 万名学生 [1]。", s) == ["not_in_cited"]


def test_spoken_duration():
    assert kinds("每次半小时 [1]。", [src(1, "séance de 30 min")]) == []


def test_small_numbers_without_unit_ignored():
    # "两类""第 3 点""S9 项目"不核对
    assert kinds("分 3 点说明 [1]：S8、S9 项目都有 [1]。", [src(1, "texte")]) == []


def test_year_in_citation_counts():
    # "2026-27 指南写……"：学年写在出处标题里，不在正文
    s = [src(1, "Wi-Fi : 8 € par mois", citation="[cl-050 · Welcome guide 2026-27]")]
    assert kinds("2026-27 指南写每月 8 欧元 [1]。", s) == []


def test_phone_email_url():
    s = [src(1, "Tél : +33 (0)3 62 26 93 00 — referent.handicap@centralelille.fr — https://example.org/a/")]
    assert kinds("电话 03 62 26 93 00，邮箱 referent.handicap@centralelille.fr，见 example.org/a [1]。", s) == []
    assert kinds("电话 03 62 26 93 01 [1]。", s) == ["not_in_cited"]


def test_clause_level_citations():
    # 一句里分段引用：值归它后面最近的那组编号
    s = [src(1, "4 semaines"), src(2, "16 semaines")]
    assert kinds("一年级 4 周 [1]，最后 16 周 [2]。", s) == []


def test_leading_marker_as_subject():
    # "[2] states that …"：编号在句首当主语，不能只算给上一句
    s = [src(1, "125,000 students"), src(2, "more than 110,000 students")]
    assert kinds("Figures differ. [1] states 125,000. [2] states more than 110,000.", s) == []


def test_marker_after_full_stop_belongs_to_previous_sentence():
    sents = split_sentences("不能。[1] 另外每次 45 分钟 [2]。")
    assert sents[0].cites == [1]


def test_colon_lead_in_uses_list_citations():
    s = [src(1, "7 laboratoires"), src(2, "8 laboratoires")]
    assert kinds("资料说法不同，有 7 个和 8 个两种：\n- 一份写 7 个 [1]\n- 另一份写 8 个 [2]", s) == []


def test_uncited_sentence_with_exact_value():
    # 没标引用：数值在回答引用过的资料里有（复述）就不报，哪里都没有才报
    assert kinds("每次 45 分钟。其他说明 [1]。", [src(1, "45 minutes")]) == []
    assert kinds("每次 50 分钟。其他说明 [1]。", [src(1, "45 minutes")]) == ["uncited_exact"]


def test_abbreviations_do_not_split_sentences():
    s = [src(1, "from 9:00 a.m. to 12:00 p.m.; FLE (1 ECTS) and other components (5 ECTS)")]
    assert kinds("Open 9:00 a.m. to 12:00 p.m. on weekdays [1].", s) == []
    assert kinds("Components: FLE, 1 ECTS; i.e. other components, 5 ECTS [1].", s) == []


def test_list_point_numbers_are_not_times():
    assert kinds("上述第 1、2 点出自旧版资料 [1]。", [src(1, "texte")]) == []


def test_semicolon_does_not_split_sentence():
    # "；"后面才标引用的，前半句的值也算有引用
    assert kinds("每次 45 分钟；内容保密 [1]。", [src(1, "séances de 45 minutes")]) == []


def test_archived_needs_notice():
    s = [src(1, "Le port du masque est obligatoire.", validity="archived")]
    assert kinds("必须戴口罩 [1]。", s) == ["archived_no_notice"]
    assert kinds("按已归档的旧版规定，必须戴口罩 [1]。", s) == []
    assert kinds("Masks were required (archived rules) [1].", s) == []


def test_more_false_alarms_from_live_run():
    # 12-12 全量索引实跑里剩下的三类误报
    assert kinds("G3：minimum 36 semaines, dont S3: 16 semaines [1].", [src(1, "36 semaines ; 16 semaines")]) == []
    assert kinds("Semestre 6/7：五个教学系各选 1 门 [1]。", [src(1, "semestres 6 et 7")]) == []
    assert kinds("资料中没有 2026-27 学年的规定。旧规定见 [1]。", [src(1, "2021-22")]) == []
    assert extract("Début : 07/09/2026 ; 07/09").dates == {(7, 9)}
