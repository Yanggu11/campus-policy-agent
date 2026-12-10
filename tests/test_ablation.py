"""消融脚本的配置和表格：不连数据库。"""
from evals.ablation import CONFIGS, by_type_table, markdown_table


def test_each_step_adds_exactly_one_module():
    # 递进链上相邻两行只能差一个开关，否则 Δ 说不清是哪个模块带来的
    chain = [c for c in CONFIGS if c.kind == "chain"]
    for a, b in zip(chain, chain[1:]):
        diff = (a.mode != b.mode) + (a.rewrite != b.rewrite) + (a.dedupe != b.dedupe)
        assert diff == 1, (a.key, b.key)
    assert chain[0].mode == "vector" and not chain[0].rewrite and not chain[0].dedupe   # 起点是基础向量 RAG


def _res(label, hit6, kind="chain", answer=None):
    m = {"hit@1": 0.5, "hit@3": 0.6, "hit@6": hit6, "recall@6": hit6, "rr": 0.55, "n": 10}
    return {"label": label, "kind": kind, "reference": kind == "ref", "answer": answer,
            "retrieval": {"fact": m, "全部": m}}


def test_delta_compares_with_previous_chain_row_and_skips_reference():
    rows = [_res("A", 0.60), _res("参考", 0.90, kind="ref"), _res("B", 0.70)]
    lines = markdown_table(rows, with_answer=False).splitlines()
    assert lines[2].endswith("|  |")            # 第一行没有 Δ
    assert lines[3].endswith("|  |")            # 参考行不算 Δ
    assert "+0.10" in lines[4]                  # B 和 A 比，不和参考行比


def test_answer_columns_show_dash_when_missing():
    rows = [_res("A", 0.6, answer={"false_refusal_rate": 0.04, "refusal_rate": 1.0, "citation_precision": None,
                                   "point_coverage": 0.87, "latency_p95": 7.2})]
    table = markdown_table(rows, with_answer=True)
    assert "误拒率" in table and "| — |" in table and "7.2" in table


def test_by_type_table_lists_counts():
    assert "fact（10）" in by_type_table([_res("A", 0.6)])


def test_minus_rows_compare_with_current_system():
    # 「当前系统 − X」和递进链最后一行（当前系统）比，不和上一行比
    rows = [_res("A", 0.60), _res("全", 0.90), _res("全−X", 0.80, kind="minus"), _res("全−Y", 0.92, kind="minus")]
    lines = markdown_table(rows, with_answer=False).splitlines()
    assert "-0.10" in lines[4] and "+0.02" in lines[5]


def test_minus_rows_differ_from_full_system_by_one_switch():
    full = [c for c in CONFIGS if c.kind == "chain"][-1]
    for c in (c for c in CONFIGS if c.kind == "minus"):
        diff = (c.mode != full.mode) + (c.rewrite != full.rewrite) + (c.dedupe != full.dedupe)
        assert diff == 1, c.key
