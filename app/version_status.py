"""版本状态码和"要不要时效说明"的统一判断：检索、生成、Verifier、评判都用这里（12-13 Codex 审查第 2 条）。

版本规则开启时，每条结果带检索层按 as_of 算出的 version_code，以它为准；没开（version_code 为空）时
保持原来的行为：只看核对日那天的 validity，archived 才提示。

三种时间分开看（第 1 条）：
  发布（issued_on）：as_of 之前发布了没有 → 没发布是 unpublished；
  生效（effective_from/to）：写明的生效区间 → 还没生效是 not_effective，过了是 expired；
  适用学年（academic_year）：只说明文件管哪一学年，不说明发布了没有 → 已发布、管以后学年的是 upcoming。
"""
OUTDATED = {"expired", "other_year", "older_edition", "superseded", "stale", "unpublished", "not_effective"}
NOT_AVAILABLE = {"unpublished", "not_effective"}        # as_of 那天还用不了：排到最后，也不能当 prefer 候选
DEFERRED = OUTDATED | {"upcoming"}                      # 同族里排到适用版本后面
NEEDS_NOTICE = OUTDATED | {"upcoming"}                  # 引用了要在回答里说明是哪一版

ARCHIVED_NOTE = "｜状态：archived（旧版本，可能已过期）"


def needs_notice(validity: str, version_code: str = "") -> bool:
    """引用这份资料时，回答里要不要有时效说明。"""
    if version_code:
        return version_code in NEEDS_NOTICE
    return validity == "archived"


def source_note(validity: str, version_note: str = "", version_code: str = "") -> str:
    """出处后面的状态说明。版本规则开启时只用检索层的说明（unknown 就不加，不再拿静态 archived 补）；
    没开时只标 archived：标出 unknown 时，模型会把"状态未知"也说成"可能已过期"（实测"第二次考试"）。"""
    if version_code or version_note:
        return version_note
    return ARCHIVED_NOTE if validity == "archived" else ""
