"""版本专项统计口径回归：状态校验、适用版本、目标文档族召回与条件排序分开计数。"""
from evals import version_dev as vd


def _case(cid, applicable):
    return {"id": cid, "applicable": applicable}


def test_version_dev_summary_excludes_missing_family_and_no_applicable_from_ranking():
    # 10 例：9 例有适用版本（其中 1 例两组均未召回目标文档族），1 例无适用版本
    cases, outcomes = [], []
    # 8 个适用且召回用例：关闭规则 4 个正确、开启规则 8 个正确
    for i in range(8):
        cases.append(_case(f"ok-{i}", ["target"]))
        outcomes.append({
            "state_ok": True, "rank_ok": i < 4, "applicable": True,
            "first_off": "target" if i < 4 else "wrong",
            "first_on": "target",
            "recalled_off": True, "recalled_on": True,
        })
    # 1 个适用但两组均未召回目标文档族
    cases.append(_case("missed", ["target"]))
    outcomes.append({
        "state_ok": True, "rank_ok": True, "applicable": True,
        "first_off": None, "first_on": None,
        "recalled_off": False, "recalled_on": False,
    })
    # 1 个没有适用版本，不进入排序分母
    cases.append(_case("no-app", []))
    outcomes.append({
        "state_ok": True, "rank_ok": True, "applicable": False,
        "first_off": "some-doc", "first_on": "some-doc",
        "recalled_off": True, "recalled_on": True,
    })
    sm = vd.summarize_results(cases, outcomes)
    assert sm["n_cases"] == 10 and sm["state_passed"] == 10
    assert sm["n_applicable"] == 9 and sm["no_applicable"] == ["no-app"]
    off, on = sm["ranking"]["off"], sm["ranking"]["on"]
    assert off["recalled"] == 8 and off["missed"] == ["missed"]
    assert on["recalled"] == 8 and on["missed"] == ["missed"]
    assert off["correct_recalled"] == 4 and off["rate_recalled"] == 0.5
    assert on["correct_recalled"] == 8 and on["rate_recalled"] == 1.0
    # 以 9 个适用版本用例为分母（未召回计未命中）
    assert off["rate_applicable"] == 4 / 9 and on["rate_applicable"] == 8 / 9


def test_version_dev_state_failure_not_masked_by_no_applicable():
    cases = [_case("x", [])]
    sm = vd.summarize_results(cases, [{
        "state_ok": False, "rank_ok": True, "applicable": False,
        "first_off": None, "first_on": None, "recalled_off": False, "recalled_on": False,
    }])
    assert sm["state_passed"] == 0 and sm["n_applicable"] == 0
    assert sm["ranking"]["off"]["rate_recalled"] is None
