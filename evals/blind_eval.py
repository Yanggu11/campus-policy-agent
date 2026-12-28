"""T16 正式单轮评测盲评导出、人工录入、锁分抽查、复核核验、修订记录、揭晓与脱敏汇总 CLI。

严格对齐 docs/formal-evaluation-plan.md 第 3 节与 TASKS.md 第 6–7 项及首审返修要求：
- 本地独立混排：使用独立于执行顺序的随机源，为 2N 份回答分配不含路径信息的匿名编号（B-001..）；
- 冻结标准绑定：export 与 reveal 均校验 items_path 文件字节 SHA256 与 manifest.dataset_sha256 一致，
  拒绝使用变更后的评分标准或分组来源；
- 目录与内容严格白名单：blind_pack/ 仅允许 blind_index.json、review_sheet.jsonl 与 blind_items/B-XXX.json，
  所有键结构、目录文件与值均通过白名单 + 禁用键 + 敏感标识扫描；
- 内容摘要全链绑定：锁分、抽查、复核录入、修订、终锁与揭晓前均从磁盘实际内容重算 pack_sha256、
  initial_scores_sha256、initial_lock_sha256、revisions_sha256、audit_scores_sha256 与 final_scores_sha256，
  并在揭晓前重放 initial + revisions 核验终评一致、映射与实际回答内容一一对应；禁止二次揭晓覆盖原结果；
- 真实抽查完成核验：sample-audit 绑定 initial_scores_sha256 且隐藏初判；须通过 grade-audit / import-audit
  （或填写 audit_sheet.jsonl）补齐全部 min(10, 2N) 份复核结论，所有与初评存在分歧的编号必须在 revisions.jsonl
  中登记明确处置结论，否则禁止终锁或带复核声明揭晓；
- 脱敏汇总与请求分类统计：输出负责人本地 owner_detail.json 与可交 Codex 复算的 sanitized_summary.{json,md}，
  按 query_rewrite / answer_initial / format_retry / supplement_answer / targeted_rewrite 分别统计并与账本总次数核对，
  逐一核验脱敏 JSON 与 Markdown 不含任何逐题材料。
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random
import re
import secrets
import statistics
from typing import Any

from evals.formal_guard import (
    CALL_KINDS,
    FormalRecoveryError,
    canonical_json_sha256,
    fmt_decimal,
    inspect_run_dir,
    parse_decimal,
)

VALID_LABELS = (
    "strict",
    "partial",
    "wrong",
    "false_refusal",
    "miss_refusal",
    "failed",
    "not_run",
)
VALID_LABELS_SET = frozenset(VALID_LABELS)
_BLIND_ID_RE = re.compile(r"^B-\d{3,}$")
_SLOT_TOKEN_RE = re.compile(r"::(?:A|C)(?:\b|$)")

# 盲评导出严格白名单（文件集合、来源卡片字段、单份文件字段、标准字段、索引字段、评分表字段）
ALLOWED_SOURCE_FIELDS = frozenset({
    "n", "citation", "doc_id", "source_url", "validity", "version", "version_note", "text",
})
ALLOWED_BLIND_ITEM_FIELDS = frozenset({
    "blind_id", "question", "as_of", "found", "answer", "sources", "rubric",
})
REQUIRED_BLIND_ITEM_FIELDS = frozenset({
    "blind_id", "question", "as_of", "found", "answer", "sources",
})
ALLOWED_RUBRIC_FIELDS = frozenset({
    "answerable", "refuse_kind", "answer_points", "evidence", "missing_point", "notes",
})
ALLOWED_EVIDENCE_FIELDS = frozenset({
    "doc_id", "quote", "section_id", "page",
})
ALLOWED_BLIND_INDEX_FIELDS = frozenset({
    "format", "exported_at_utc", "batch_complete", "n_blind_items", "blind_ids", "pack_sha256",
    "rubric_bound", "dataset_sha256",
})
ALLOWED_REVIEW_SHEET_FIELDS = frozenset({
    "blind_id", "label", "is_correct_refusal", "reason", "doc_location",
})
ALLOWED_AUDIT_SHEET_FIELDS = frozenset({
    "blind_id", "audit_sample_sha256", "question", "as_of", "found", "answer", "sources", "rubric",
    "audit_label", "audit_is_correct_refusal", "audit_reason", "audit_doc_location",
})
ALLOWED_AUDIT_PACK_FILES = frozenset({
    "audit_sample_meta.json", "audit_sheet.jsonl", "audit_scores.jsonl",
})
AUDIT_MATERIAL_FIELDS = ("question", "as_of", "found", "answer", "sources", "rubric")
# 初评专用键严禁在复核导入/复核记录中冒充独立复核输入
FORBIDDEN_INITIAL_AUDIT_KEYS = frozenset({
    "label", "reason", "is_correct_refusal", "doc_location", "graded_at_utc",
})

# 任何盲评/抽查包文件键名中严禁出现的字段（防路径/顺序/映射/耗时/费用/初判泄露）
FORBIDDEN_BLIND_KEYS = frozenset({
    "item_id", "slot_id", "path", "path_id", "single_turn_path", "engine",
    "execution_seed", "blind_seed", "order_index", "timing", "latency",
    "usage", "usage_rewrite", "usage_answer", "cost", "cost_rmb", "verify",
    "rewrite", "rewrite_digest", "mapping", "request_digests", "first_hits_meta",
    "first_hits_sha256", "llm_calls", "retrieval_mode", "live_rewrite_used",
    "live_rewrite_status", "schedule", "initial_label", "initial_reason",
    "initial_is_correct_refusal",
})

MIN_DISCLOSURE_GROUP_SIZE = 5


class BlindEvalError(ValueError):
    """盲评导出、录入、锁分、抽查、揭晓或防泄露校验失败。"""


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path, label: str) -> Any:
    if not path.exists():
        raise BlindEvalError(f"找不到 {label}：{path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BlindEvalError(f"{label} JSON 解析失败：{exc}") from exc


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BlindEvalError(f"{label} 第 {idx} 行 JSON 解析失败：{exc}") from exc
        if not isinstance(obj, dict):
            raise BlindEvalError(f"{label} 第 {idx} 行不是 JSON 对象")
        out.append(obj)
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _sanitize_source(src: dict[str, Any]) -> dict[str, Any]:
    return {k: src[k] for k in ALLOWED_SOURCE_FIELDS if k in src}


def _sanitize_evidence(ev: Any) -> list[list[dict[str, Any]]]:
    if not isinstance(ev, list):
        return []
    out: list[list[dict[str, Any]]] = []
    for grp in ev:
        if not isinstance(grp, list):
            continue
        cleaned_grp = [
            {k: item[k] for k in ALLOWED_EVIDENCE_FIELDS if k in item}
            for item in grp if isinstance(item, dict)
        ]
        out.append(cleaned_grp)
    return out


def _sanitize_rubric(it: dict[str, Any]) -> dict[str, Any]:
    out = {k: it[k] for k in ALLOWED_RUBRIC_FIELDS if k in it}
    if "evidence" in out:
        out["evidence"] = _sanitize_evidence(out["evidence"])
    return out


def _verify_frozen_items_file(items_path: Path, expected_dataset_sha256: str) -> list[dict[str, Any]]:
    """按 manifest 冻结的 dataset_sha256 严格校验标准/分组来源文件，禁止使用变更后的标准。"""
    if not items_path.exists():
        raise BlindEvalError(f"找不到冻结题集/标准文件：{items_path}")
    actual_sha = hashlib.sha256(items_path.read_bytes()).hexdigest()
    if actual_sha != expected_dataset_sha256:
        raise BlindEvalError(
            f"标准/题集文件 SHA256 与冻结运行 manifest.dataset_sha256 不符（拒绝变更后的标准）："
            f"期望 {expected_dataset_sha256[:12]}，实际 {actual_sha[:12]}"
        )
    return _read_jsonl(items_path, items_path.name)


def scan_blind_pack_for_leaks(blind_pack_dir: Path, *, forbidden_tokens: set[str] | None = None) -> list[str]:
    """按目录白名单 + 内容白名单 + 禁用键/标识扫描盲评包，拒绝任何夹带文件、多余字段或路径泄露。"""
    violations: list[str] = []
    if not blind_pack_dir.exists() or not blind_pack_dir.is_dir():
        return [f"盲评包目录不存在：{blind_pack_dir}"]

    forbidden_lower = {k.lower() for k in FORBIDDEN_BLIND_KEYS}

    def _walk_forbidden(obj: Any, loc: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() in forbidden_lower:
                    violations.append(f"{loc}: 禁止键名 {k!r}")
                _walk_forbidden(v, f"{loc}.{k}")
        elif isinstance(obj, list):
            for i, elem in enumerate(obj):
                _walk_forbidden(elem, f"{loc}[{i}]")
        elif isinstance(obj, str):
            if _SLOT_TOKEN_RE.search(obj):
                violations.append(f"{loc}: 文本值疑似泄露题位路径标识")

    # 1) 顶层目录白名单检查
    for entry in sorted(blind_pack_dir.iterdir()):
        if entry.is_dir():
            if entry.name != "blind_items":
                violations.append(f"盲评包包含非白名单子目录：{entry.name}")
        elif entry.is_file():
            if entry.name not in ("blind_index.json", "review_sheet.jsonl"):
                violations.append(f"盲评包包含非白名单文件：{entry.name}")
        else:
            violations.append(f"盲评包包含非法条目：{entry.name}")

    idx_path = blind_pack_dir / "blind_index.json"
    if not idx_path.exists():
        violations.append("盲评包缺少 blind_index.json")
        return violations
    idx_data = _read_json(idx_path, "blind_index.json")
    if not isinstance(idx_data, dict):
        violations.append("blind_index.json 不是 JSON 对象")
        return violations
    extra_idx_keys = set(idx_data.keys()) - ALLOWED_BLIND_INDEX_FIELDS
    if extra_idx_keys:
        violations.append(f"blind_index.json 含非白名单字段：{sorted(extra_idx_keys)}")
    _walk_forbidden(idx_data, "blind_index.json")

    blind_ids = idx_data.get("blind_ids")
    if not isinstance(blind_ids, list) or not blind_ids or len(blind_ids) != len(set(blind_ids)):
        violations.append("blind_index.json 的 blind_ids 非法或含重复编号")
        return violations
    for bid in blind_ids:
        if not isinstance(bid, str) or not _BLIND_ID_RE.fullmatch(bid):
            violations.append(f"blind_ids 含非法匿名编号：{bid!r}")

    # 2) blind_items/ 目录文件一一对应检查与单份白名单结构检查
    items_dir = blind_pack_dir / "blind_items"
    if not items_dir.exists() or not items_dir.is_dir():
        violations.append("盲评包缺少 blind_items/ 目录")
        return violations
    expected_item_files = {f"{bid}.json" for bid in blind_ids}
    actual_entries = list(items_dir.iterdir())
    actual_files: set[str] = set()
    for p in sorted(actual_entries):
        if not p.is_file():
            violations.append(f"blind_items/ 含非白名单子目录或条目：{p.name}")
            continue
        actual_files.add(p.name)
        if forbidden_tokens:
            for tok in forbidden_tokens:
                if tok and tok in p.name:
                    violations.append(f"文件名含敏感标识 {tok!r}: blind_items/{p.name}")
    if actual_files != expected_item_files:
        missing_f = sorted(expected_item_files - actual_files)
        extra_f = sorted(actual_files - expected_item_files)
        if missing_f:
            violations.append(f"blind_items/ 缺少文件：{missing_f[:5]}")
        if extra_f:
            violations.append(f"blind_items/ 含非白名单多余文件：{extra_f[:5]}")

    for bid in blind_ids:
        fp = items_dir / f"{bid}.json"
        if not fp.exists():
            continue
        doc = _read_json(fp, f"blind_items/{bid}.json")
        if not isinstance(doc, dict):
            violations.append(f"blind_items/{bid}.json 不是 JSON 对象")
            continue
        keys = set(doc.keys())
        if not REQUIRED_BLIND_ITEM_FIELDS.issubset(keys):
            violations.append(f"blind_items/{bid}.json 缺必要字段：{sorted(REQUIRED_BLIND_ITEM_FIELDS - keys)}")
        extra_keys = keys - ALLOWED_BLIND_ITEM_FIELDS
        if extra_keys:
            violations.append(f"blind_items/{bid}.json 含非白名单字段：{sorted(extra_keys)}")
        if doc.get("blind_id") != bid:
            violations.append(f"blind_items/{bid}.json 内部 blind_id 不匹配：{doc.get('blind_id')!r}")
        if not isinstance(doc.get("sources"), list):
            violations.append(f"blind_items/{bid}.json 的 sources 不是列表")
        else:
            for si, src in enumerate(doc["sources"]):
                if not isinstance(src, dict):
                    violations.append(f"blind_items/{bid}.json.sources[{si}] 不是对象")
                else:
                    ex_s = set(src.keys()) - ALLOWED_SOURCE_FIELDS
                    if ex_s:
                        violations.append(f"blind_items/{bid}.json.sources[{si}] 含非白名单字段：{sorted(ex_s)}")
        if "rubric" in doc:
            rub = doc["rubric"]
            if not isinstance(rub, dict):
                violations.append(f"blind_items/{bid}.json.rubric 不是对象")
            else:
                ex_r = set(rub.keys()) - ALLOWED_RUBRIC_FIELDS
                if ex_r:
                    violations.append(f"blind_items/{bid}.json.rubric 含非白名单字段：{sorted(ex_r)}")
                if "evidence" in rub and isinstance(rub["evidence"], list):
                    for gi, grp in enumerate(rub["evidence"]):
                        if isinstance(grp, list):
                            for ei, evi in enumerate(grp):
                                if isinstance(evi, dict):
                                    ex_e = set(evi.keys()) - ALLOWED_EVIDENCE_FIELDS
                                    if ex_e:
                                        violations.append(
                                            f"blind_items/{bid}.json.rubric.evidence[{gi}][{ei}] 含非白名单字段：{sorted(ex_e)}"
                                        )
        _walk_forbidden(doc, f"blind_items/{bid}.json")

    # 3) review_sheet.jsonl 白名单结构检查
    sheet_path = blind_pack_dir / "review_sheet.jsonl"
    if sheet_path.exists():
        for idx, row in enumerate(_read_jsonl(sheet_path, "review_sheet.jsonl"), 1):
            ex_sh = set(row.keys()) - ALLOWED_REVIEW_SHEET_FIELDS
            if ex_sh:
                violations.append(f"review_sheet.jsonl:{idx} 含非白名单字段：{sorted(ex_sh)}")
            _walk_forbidden(row, f"review_sheet.jsonl:{idx}")

    return violations


def _verify_blind_pack_integrity(blind_dir: Path) -> tuple[list[str], dict[str, Any], dict[str, dict[str, Any]]]:
    """每次锁分/抽查/修订/终锁/揭晓前，从磁盘实际 blind_items/*.json 重算 pack_sha256 并通过白名单防泄露检查。"""
    blind_pack_dir = blind_dir / "blind_pack"
    leaks = scan_blind_pack_for_leaks(blind_pack_dir)
    if leaks:
        raise BlindEvalError("盲评包白名单/防泄露校验失败：" + "；".join(leaks[:5]))
    idx = _read_json(blind_pack_dir / "blind_index.json", "blind_index.json")
    bids = list(idx["blind_ids"])
    items_by_bid: dict[str, dict[str, Any]] = {}
    ordered_docs: list[dict[str, Any]] = []
    for bid in bids:
        doc = _read_json(blind_pack_dir / "blind_items" / f"{bid}.json", f"blind_items/{bid}.json")
        items_by_bid[bid] = doc
        ordered_docs.append(doc)
    recomputed_sha = canonical_json_sha256({"blind_ids": bids, "items": ordered_docs})
    if recomputed_sha != idx.get("pack_sha256"):
        raise BlindEvalError(
            f"盲评包内容已被修改（实算 pack_sha256={recomputed_sha[:12]}，索引记录={str(idx.get('pack_sha256'))[:12]}），拒绝继续"
        )
    return bids, idx, items_by_bid


def export_blind_pack(
    *,
    run_dir: Path,
    blind_dir: Path,
    items_path: Path | None = None,
    blind_seed: int | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """从隔离运行目录导出严格盲态单份作答包与独立封存映射（使用独立随机源，校验冻结标准 SHA256）。"""
    inspection = inspect_run_dir(run_dir)
    if inspection.manifest is None:
        raise BlindEvalError(f"运行目录为空或缺少 manifest.json：{run_dir}")

    is_complete_run = (inspection.status == "completed")
    if not is_complete_run and not allow_partial:
        raise BlindEvalError(
            f"运行尚未完成或未通过终态核账与索引复核（状态={inspection.status}），禁止导出正式全量盲评包；"
            f"详见：{inspection.issues or ['未完成全部 2N 题位']}"
        )

    exec_seed = inspection.manifest["auth"]["execution_seed"]
    if blind_seed is None:
        blind_seed = secrets.randbits(64)
        while blind_seed == exec_seed:
            blind_seed = secrets.randbits(64)
    elif blind_seed == exec_seed:
        raise BlindEvalError("盲评混排种子必须独立于执行顺序种子（blind_seed != execution_seed）")

    blind_pack_dir = blind_dir / "blind_pack"
    sealed_dir = blind_dir / "sealed"
    if (blind_pack_dir / "blind_index.json").exists() or (sealed_dir / "mapping.json").exists():
        raise BlindEvalError(f"盲评目录已存在导出文件，禁止覆盖：{blind_dir}")

    rubric_by_id: dict[str, dict[str, Any]] = {}
    if items_path is None:
        if not allow_partial:
            raise BlindEvalError("正式全量盲评导出必须提供冻结题集/标准文件 --items，缺标准不得导出")
    else:
        frozen_rows = _verify_frozen_items_file(items_path, inspection.manifest["dataset_sha256"])
        for row in frozen_rows:
            if isinstance(row.get("id"), str):
                rubric_by_id[row["id"]] = _sanitize_rubric(row)

    slots = list(inspection.completed_slots.values())
    if not slots:
        raise BlindEvalError("运行目录没有已完成的题位，无法导出盲评材料")
    for s in slots:
        if s.get("error"):
            raise BlindEvalError("检测到含执行错误的题位，错误题位不得导出为可人工改对的盲评完成材料")
        if items_path is not None and s["item_id"] not in rubric_by_id:
            raise BlindEvalError(f"冻结标准文件缺少已完成题位对应的评分标准：{s['item_id']}")

    rng = random.Random(blind_seed)
    rng.shuffle(slots)

    width = max(3, len(str(len(slots))))
    blind_ids: list[str] = []
    mapping_entries: dict[str, dict[str, Any]] = {}
    template_rows: list[dict[str, Any]] = []
    blind_items_dir = blind_pack_dir / "blind_items"
    blind_items_dir.mkdir(parents=True, exist_ok=True)

    for idx, slot in enumerate(slots, 1):
        bid = f"B-{idx:0{width}d}"
        blind_ids.append(bid)
        item_doc: dict[str, Any] = {
            "blind_id": bid,
            "question": slot["question"],
            "as_of": slot["as_of"],
            "found": slot["found"],
            "answer": slot["answer"],
            "sources": [_sanitize_source(s) for s in (slot.get("sources") or []) if isinstance(s, dict)],
        }
        if slot["item_id"] in rubric_by_id:
            item_doc["rubric"] = rubric_by_id[slot["item_id"]]
        assert set(item_doc.keys()) <= ALLOWED_BLIND_ITEM_FIELDS
        _write_json(blind_items_dir / f"{bid}.json", item_doc)

        template_rows.append({
            "blind_id": bid,
            "label": "",
            "is_correct_refusal": False,
            "reason": "",
            "doc_location": "",
        })
        mapping_entries[bid] = {
            "slot_id": slot["slot_id"],
            "item_id": slot["item_id"],
            "path": slot["path"],
            "order_index": slot["order_index"],
            "as_of": slot["as_of"],
            "item_doc_sha256": canonical_json_sha256(item_doc),
        }

    pack_sha = canonical_json_sha256({
        "blind_ids": blind_ids,
        "items": [
            json.loads((blind_items_dir / f"{bid}.json").read_text(encoding="utf-8"))
            for bid in blind_ids
        ],
    })
    pack_payload = {
        "format": "formal_blind_pack_v2",
        "exported_at_utc": _now_utc_iso(),
        "batch_complete": is_complete_run,
        "rubric_bound": bool(items_path is not None),
        "dataset_sha256": inspection.manifest["dataset_sha256"],
        "n_blind_items": len(blind_ids),
        "blind_ids": blind_ids,
        "pack_sha256": pack_sha,
    }
    _write_json(blind_pack_dir / "blind_index.json", pack_payload)
    _write_jsonl(blind_pack_dir / "review_sheet.jsonl", template_rows)

    # 盲评导出防泄露与目录白名单自检
    forbidden_file_tokens = {slot["item_id"] for slot in slots} | {slot["slot_id"] for slot in slots}
    leaks = scan_blind_pack_for_leaks(blind_pack_dir, forbidden_tokens=forbidden_file_tokens)
    if leaks:
        raise BlindEvalError("盲评包防泄露自检失败：" + "；".join(leaks[:5]))

    manifest_sha = hashlib.sha256((run_dir / "manifest.json").read_bytes()).hexdigest()
    mapping_core = {
        "format": "formal_blind_mapping_v2",
        "run_manifest_sha256": manifest_sha,
        "dataset_sha256": inspection.manifest["dataset_sha256"],
        "pack_sha256": pack_sha,
        "n_blind_items": len(blind_ids),
        "blind_seed": blind_seed,
        "entries": mapping_entries,
    }
    mapping_doc = mapping_core | {"mapping_sha256": canonical_json_sha256(mapping_core)}
    _write_json(sealed_dir / "mapping.json", mapping_doc)

    # 终端返回值严格不包含映射、种子或路径信息
    return {
        "blind_pack_dir": str(blind_pack_dir),
        "n_blind_items": len(blind_ids),
        "batch_complete": is_complete_run,
        "pack_sha256": pack_sha,
        "leak_check": "passed",
    }


def _ensure_not_locked(blind_dir: Path) -> None:
    if (blind_dir / "scores_initial_locked.json").exists():
        raise BlindEvalError("初评已锁定（scores_initial_locked.json 已存在），禁止直接修改评分；请通过修订记录流程处理")


def _validate_single_score_row(row: dict[str, Any], expected_set: set[str]) -> dict[str, Any]:
    bid = row.get("blind_id")
    if not isinstance(bid, str) or bid not in expected_set:
        raise BlindEvalError(f"未知或非法的 blind_id：{bid!r}")
    label = row.get("label")
    if label not in VALID_LABELS_SET:
        raise BlindEvalError(f"{bid} 的判定标签非法：{label!r}（仅允许 {', '.join(VALID_LABELS)}）")
    reason = row.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise BlindEvalError(f"{bid} 缺少非空评判理由 reason")
    is_cr = row.get("is_correct_refusal", False)
    if type(is_cr) is not bool:
        raise BlindEvalError(f"{bid} 的 is_correct_refusal 必须为布尔值：{is_cr!r}")
    if is_cr and label != "strict":
        raise BlindEvalError(f"{bid} 标为正确拒答（is_correct_refusal=true）时，label 必须为 'strict'")
    raw_loc = row.get("doc_location")
    if not isinstance(raw_loc, str) or not raw_loc.strip():
        raise BlindEvalError(f"{bid} 缺少原件位置 doc_location（须填写可定位出处；无法定位时请明确填写原因）")
    doc_loc = raw_loc.strip()
    return {
        "blind_id": bid,
        "label": label,
        "is_correct_refusal": is_cr,
        "reason": reason.strip(),
        "doc_location": doc_loc,
        "graded_at_utc": row.get("graded_at_utc") or _now_utc_iso(),
    }


def _load_and_verify_initial_locked(
    blind_dir: Path,
    *,
    expected_pack_sha: str,
    expected_blind_ids: list[str],
) -> dict[str, Any]:
    """从磁盘读取 scores_initial_locked.json 并从实际内容重算全部摘要，拒绝任何事后改分。"""
    locked = _read_json(blind_dir / "scores_initial_locked.json", "scores_initial_locked.json")
    if not isinstance(locked, dict):
        raise BlindEvalError("scores_initial_locked.json 不是 JSON 对象")
    if locked.get("pack_sha256") != expected_pack_sha:
        raise BlindEvalError("scores_initial_locked.json 的 pack_sha256 与当前盲评包不一致")
    scores = locked.get("scores")
    if not isinstance(scores, list) or len(scores) != len(expected_blind_ids):
        raise BlindEvalError("scores_initial_locked.json 评分条数与盲评包不符")
    expected_set = set(expected_blind_ids)
    seen: set[str] = set()
    for pos, row in enumerate(scores):
        if not isinstance(row, dict):
            raise BlindEvalError(f"scores_initial_locked.json 第 {pos + 1} 条不是对象")
        bid = row.get("blind_id")
        if bid != expected_blind_ids[pos] or bid in seen:
            raise BlindEvalError(f"scores_initial_locked.json 编号顺序或唯一性异常（位置 {pos}）")
        seen.add(bid)
        _validate_single_score_row(row, expected_set)

    recomputed_scores_sha = canonical_json_sha256(scores)
    if recomputed_scores_sha != locked.get("initial_scores_sha256"):
        raise BlindEvalError("scores_initial_locked.json 内容已被篡改（initial_scores_sha256 校验失败）")
    if "initial_lock_sha256" in locked:
        core = {k: v for k, v in locked.items() if k != "initial_lock_sha256"}
        if canonical_json_sha256(core) != locked.get("initial_lock_sha256"):
            raise BlindEvalError("scores_initial_locked.json 外层封签 initial_lock_sha256 校验失败")
    return locked


def record_score(
    *,
    blind_dir: Path,
    blind_id: str,
    label: str,
    reason: str,
    doc_location: str = "",
    is_correct_refusal: bool = False,
    overwrite_draft: bool = False,
) -> dict[str, Any]:
    """人工录入单条盲评评分（锁分前写入草稿 scores_draft.jsonl，默认拦截重复评分）。"""
    _ensure_not_locked(blind_dir)
    expected_ids, _, _ = _verify_blind_pack_integrity(blind_dir)
    expected_set = set(expected_ids)
    cleaned = _validate_single_score_row(
        {
            "blind_id": blind_id,
            "label": label,
            "reason": reason,
            "doc_location": doc_location,
            "is_correct_refusal": is_correct_refusal,
        },
        expected_set,
    )
    draft_path = blind_dir / "scores_draft.jsonl"
    existing = _read_jsonl(draft_path, "scores_draft.jsonl")
    by_id = {r["blind_id"]: r for r in existing}
    if blind_id in by_id and not overwrite_draft:
        raise BlindEvalError(f"重复评分：{blind_id} 已有草稿记录（如需覆盖请显式传 --overwrite-draft）")
    by_id[blind_id] = cleaned
    ordered_rows = [by_id[b] for b in expected_ids if b in by_id]
    _write_jsonl(draft_path, ordered_rows)
    return {
        "blind_id": blind_id,
        "graded_count": len(ordered_rows),
        "total_expected": len(expected_ids),
    }


def import_scores(blind_dir: Path, scores_file: Path) -> dict[str, Any]:
    """从人工填写的 JSONL 文件批量导入评分（严格拦截重复评分、未知编号与非法标签）。"""
    _ensure_not_locked(blind_dir)
    expected_ids, _, _ = _verify_blind_pack_integrity(blind_dir)
    expected_set = set(expected_ids)
    raw_rows = _read_jsonl(scores_file, scores_file.name)
    seen: set[str] = set()
    cleaned_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        bid = row.get("blind_id")
        if bid in seen:
            raise BlindEvalError(f"评分文件存在重复编号：{bid}")
        seen.add(bid)
        cleaned_rows.append(_validate_single_score_row(row, expected_set))
    _write_jsonl(blind_dir / "scores_draft.jsonl", cleaned_rows)
    missing = [b for b in expected_ids if b not in seen]
    return {
        "imported": len(cleaned_rows),
        "total_expected": len(expected_ids),
        "missing_blind_ids": missing,
        "complete": len(missing) == 0,
    }


def validate_draft_scores(blind_dir: Path) -> dict[str, Any]:
    """完整性校验：校验盲评包未被篡改且草稿评分无重复、无缺号、无未知编号、标签与理由全部合法。"""
    expected_ids, _, _ = _verify_blind_pack_integrity(blind_dir)
    expected_set = set(expected_ids)
    rows = _read_jsonl(blind_dir / "scores_draft.jsonl", "scores_draft.jsonl")
    seen: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        bid = row.get("blind_id")
        if bid in seen:
            raise BlindEvalError(f"草稿存在重复评分：{bid}")
        seen.add(bid)
        by_id[bid] = _validate_single_score_row(row, expected_set)
    missing = [b for b in expected_ids if b not in seen]
    if missing:
        raise BlindEvalError(f"评分不完整，缺少以下匿名编号：{missing}")
    return {
        "valid": True,
        "n_scored": len(by_id),
        "scores_by_id": by_id,
    }


def lock_initial_scores(blind_dir: Path) -> dict[str, Any]:
    """锁定初评：从实际内容重算 pack_sha256、校验白名单与 2N 份评分齐备，写入不可变 scores_initial_locked.json。"""
    _ensure_not_locked(blind_dir)
    expected_ids, idx, _ = _verify_blind_pack_integrity(blind_dir)
    val = validate_draft_scores(blind_dir)
    ordered = [val["scores_by_id"][b] for b in expected_ids]
    core = {
        "format": "formal_initial_scores_locked_v2",
        "locked_at_utc": _now_utc_iso(),
        "pack_sha256": idx["pack_sha256"],
        "n_scored": len(ordered),
        "initial_scores_sha256": canonical_json_sha256(ordered),
        "scores": ordered,
    }
    locked = core | {"initial_lock_sha256": canonical_json_sha256(core)}
    _write_json(blind_dir / "scores_initial_locked.json", locked)
    return {
        "locked": True,
        "n_scored": len(ordered),
        "initial_scores_sha256": locked["initial_scores_sha256"],
    }


def sample_audit_items(blind_dir: Path, *, audit_seed: int | None = None) -> dict[str, Any]:
    """初评锁定后，无放回随机抽取 min(10, 2N) 份复核材料，绑定 initial_scores_sha256 且严格隐藏初判。"""
    expected_ids, idx, items_by_bid = _verify_blind_pack_integrity(blind_dir)
    locked = _load_and_verify_initial_locked(
        blind_dir, expected_pack_sha=idx["pack_sha256"], expected_blind_ids=expected_ids
    )
    audit_meta_path = blind_dir / "audit_pack" / "audit_sample_meta.json"
    if audit_meta_path.exists():
        raise BlindEvalError("复核抽样已生成，禁止重复抽样或覆盖原抽样记录")

    k = min(10, len(expected_ids))
    seed = secrets.randbits(64) if audit_seed is None else int(audit_seed)
    rng = random.Random(seed)
    sampled_ids = rng.sample(expected_ids, k)
    audit_sample_sha = canonical_json_sha256(sampled_ids)

    audit_dir = blind_dir / "audit_pack"
    audit_dir.mkdir(parents=True, exist_ok=True)
    sheet_rows: list[dict[str, Any]] = []
    for bid in sampled_ids:
        item_doc = items_by_bid[bid]
        # 严格隐藏初判并绑定抽样身份：仅包含盲评原文、出处、标准与 audit_* 专用复核列
        row: dict[str, Any] = {
            "blind_id": bid,
            "audit_sample_sha256": audit_sample_sha,
            "question": item_doc["question"],
            "as_of": item_doc["as_of"],
            "found": item_doc["found"],
            "answer": item_doc["answer"],
            "sources": item_doc["sources"],
            "audit_label": "",
            "audit_is_correct_refusal": False,
            "audit_reason": "",
            "audit_doc_location": "",
        }
        if "rubric" in item_doc:
            row["rubric"] = item_doc["rubric"]
        sheet_rows.append(row)
    _write_jsonl(audit_dir / "audit_sheet.jsonl", sheet_rows)
    meta_core = {
        "format": "formal_audit_sample_v2",
        "sampled_at_utc": _now_utc_iso(),
        "pack_sha256": idx["pack_sha256"],
        "initial_scores_sha256": locked["initial_scores_sha256"],
        "n_total": len(expected_ids),
        "n_sampled": k,
        "blind_ids": sampled_ids,
        "audit_sample_sha256": audit_sample_sha,
        "initial_judgments_hidden": True,
        "reviewer_disclosure": "owner_self_audit",
    }
    meta = meta_core | {"audit_meta_sha256": canonical_json_sha256(meta_core)}
    _write_json(audit_meta_path, meta)
    return {
        "n_sampled": k,
        "blind_ids": sampled_ids,
        "audit_sample_sha256": audit_sample_sha,
        "initial_scores_sha256": locked["initial_scores_sha256"],
        "initial_judgments_hidden": True,
    }


def _audit_entry_core(entry: dict[str, Any]) -> dict[str, Any]:
    """提取抽查复核记录的稳定语义核心（不含动态时间戳，确保跨秒/跨日锁分与揭晓摘要稳定一致）。"""
    return {
        "blind_id": entry["blind_id"],
        "audit_sample_sha256": entry["audit_sample_sha256"],
        "audit_label": entry["audit_label"],
        "audit_is_correct_refusal": entry["audit_is_correct_refusal"],
        "audit_reason": entry["audit_reason"],
        "audit_doc_location": entry["audit_doc_location"],
    }


def _verify_audit_row_material(
    row: dict[str, Any],
    item_doc: dict[str, Any],
    *,
    source_label: str,
    require_all_fields: bool,
) -> None:
    """逐项核对抽查行中的原文材料（question/as_of/found/answer/sources/rubric）与原盲评包完全一致。"""
    bid = item_doc["blind_id"]
    for field in ("question", "as_of", "found", "answer", "sources"):
        if require_all_fields or field in row:
            if field not in row or row[field] != item_doc[field]:
                raise BlindEvalError(
                    f"{source_label} 中 {bid} 的材料字段 {field} 与原盲评包不一致（可能被篡改），拒绝采信复核"
                )
    if "rubric" in item_doc:
        if require_all_fields or "rubric" in row:
            if row.get("rubric") != item_doc["rubric"]:
                raise BlindEvalError(
                    f"{source_label} 中 {bid} 的评分标准 rubric 与原盲评包不一致（可能被篡改），拒绝采信复核"
                )
    elif "rubric" in row:
        raise BlindEvalError(f"{source_label} 中 {bid} 多出原盲评包不存在的 rubric 字段")


def _verify_audit_sheet_on_disk(
    blind_dir: Path,
    *,
    meta: dict[str, Any],
    items_by_bid: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """校验 audit_pack/audit_sheet.jsonl 存在、抽样身份一致、隐藏初判且逐项材料与原盲评包完全吻合。"""
    sampled_ids = list(meta["blind_ids"])
    expected_sample_sha = str(meta["audit_sample_sha256"])
    sheet_path = blind_dir / "audit_pack" / "audit_sheet.jsonl"
    if not sheet_path.exists():
        raise BlindEvalError("缺少 audit_pack/audit_sheet.jsonl，无法核验隐藏初判的抽查表")
    sheet_rows = _read_jsonl(sheet_path, "audit_sheet.jsonl")
    if [r.get("blind_id") for r in sheet_rows] != sampled_ids:
        raise BlindEvalError("audit_sheet.jsonl 编号与抽样清单不一致")
    forbidden_lower = {k.lower() for k in FORBIDDEN_BLIND_KEYS}
    for pos, row in enumerate(sheet_rows, 1):
        extra_k = set(row.keys()) - ALLOWED_AUDIT_SHEET_FIELDS
        if extra_k:
            raise BlindEvalError(f"audit_sheet.jsonl 第 {pos} 行含非白名单字段（可能泄露初判或路径）：{sorted(extra_k)}")
        if any(str(k).lower() in forbidden_lower for k in row.keys()):
            raise BlindEvalError(f"audit_sheet.jsonl 第 {pos} 行含禁止字段")
        if row.get("audit_sample_sha256") != expected_sample_sha:
            raise BlindEvalError(f"audit_sheet.jsonl 第 {pos} 行缺少或错配 audit_sample_sha256")
        bid = row["blind_id"]
        _verify_audit_row_material(row, items_by_bid[bid], source_label="audit_sheet.jsonl", require_all_fields=True)
    return sheet_rows


def _validate_single_audit_row(
    row: dict[str, Any],
    sampled_set: set[str],
    *,
    expected_sample_sha: str,
) -> dict[str, Any]:
    """严格校验专用复核字段与抽样身份，拒绝任何初评格式（scores_draft.jsonl 或其子集）直接冒充复核输入。"""
    if not isinstance(row, dict):
        raise BlindEvalError("复核记录不是 JSON 对象")
    bad_init_keys = set(row.keys()) & FORBIDDEN_INITIAL_AUDIT_KEYS
    if bad_init_keys:
        raise BlindEvalError(
            f"复核记录包含初评专用字段 {sorted(bad_init_keys)}，禁止将初评草稿直接导入为独立复核；"
            "请使用 audit_sheet.jsonl 的专用 audit_* 字段或 grade-audit 命令录入"
        )
    bid = row.get("blind_id")
    if not isinstance(bid, str) or bid not in sampled_set:
        raise BlindEvalError(f"复核记录包含不在抽样集合中的 blind_id：{bid!r}")
    if row.get("audit_sample_sha256") != expected_sample_sha:
        raise BlindEvalError(
            f"抽查项 {bid} 缺少或错配抽样身份 audit_sample_sha256，禁止导入非本次抽样来源的评分记录"
        )
    if "audit_label" not in row or "audit_reason" not in row:
        raise BlindEvalError(f"抽查项 {bid} 缺少专用复核字段 audit_label / audit_reason")
    label = row.get("audit_label")
    if label not in VALID_LABELS_SET:
        raise BlindEvalError(f"抽查项 {bid} 缺少合法复核标签 audit_label：{label!r}")
    reason = row.get("audit_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise BlindEvalError(f"抽查项 {bid} 缺少非空复核理由 audit_reason")
    raw_cr = row.get("audit_is_correct_refusal", False)
    if raw_cr is None:
        raw_cr = False
    if type(raw_cr) is not bool:
        raise BlindEvalError(f"抽查项 {bid} 的 audit_is_correct_refusal 必须为布尔值：{raw_cr!r}")
    if raw_cr and label != "strict":
        raise BlindEvalError(f"抽查项 {bid} 标为正确拒答时，audit_label 必须为 'strict'")
    raw_loc = row.get("audit_doc_location")
    if raw_loc is not None and not isinstance(raw_loc, str):
        raise BlindEvalError(f"抽查项 {bid} 的 audit_doc_location 必须为字符串：{raw_loc!r}")
    doc_loc = (raw_loc or "").strip()
    out: dict[str, Any] = {
        "blind_id": bid,
        "audit_sample_sha256": expected_sample_sha,
        "audit_label": label,
        "audit_is_correct_refusal": raw_cr,
        "audit_reason": reason.strip(),
        "audit_doc_location": doc_loc,
    }
    if isinstance(row.get("audited_at_utc"), str) and row["audited_at_utc"].strip():
        out["audited_at_utc"] = row["audited_at_utc"].strip()
    return out


def record_audit_score(
    *,
    blind_dir: Path,
    blind_id: str,
    label: str,
    reason: str,
    doc_location: str = "",
    is_correct_refusal: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """人工录入单条盲态复核结论（写入 audit_pack/audit_scores.jsonl，绑定抽样身份，供终锁前核验）。"""
    if (blind_dir / "scores_final_locked.json").exists():
        raise BlindEvalError("最终评分已锁定，禁止再修改抽查复核记录")
    expected_ids, idx, items_by_bid = _verify_blind_pack_integrity(blind_dir)
    locked = _load_and_verify_initial_locked(
        blind_dir, expected_pack_sha=idx["pack_sha256"], expected_blind_ids=expected_ids
    )
    meta = _load_and_verify_audit_meta(
        blind_dir, expected_pack_sha=idx["pack_sha256"], expected_initial_sha=locked["initial_scores_sha256"],
        expected_total=len(expected_ids),
    )
    _verify_audit_sheet_on_disk(blind_dir, meta=meta, items_by_bid=items_by_bid)
    sampled_ids = list(meta["blind_ids"])
    sample_sha = str(meta["audit_sample_sha256"])
    cleaned = _validate_single_audit_row(
        {
            "blind_id": blind_id,
            "audit_sample_sha256": sample_sha,
            "audit_label": label,
            "audit_reason": reason,
            "audit_doc_location": doc_location,
            "audit_is_correct_refusal": is_correct_refusal,
            "audited_at_utc": _now_utc_iso(),
        },
        set(sampled_ids),
        expected_sample_sha=sample_sha,
    )
    scores_path = blind_dir / "audit_pack" / "audit_scores.jsonl"
    existing = _read_jsonl(scores_path, "audit_scores.jsonl")
    by_id = {r["blind_id"]: r for r in existing}
    if blind_id in by_id and not overwrite:
        raise BlindEvalError(f"抽查项 {blind_id} 已有复核记录（如需覆盖请显式传 --overwrite）")
    by_id[blind_id] = cleaned
    ordered = [by_id[b] for b in sampled_ids if b in by_id]
    _write_jsonl(scores_path, ordered)
    return {
        "blind_id": blind_id,
        "audited_count": len(ordered),
        "n_sampled": len(sampled_ids),
        "complete": len(ordered) == len(sampled_ids),
    }


def import_audit_scores(blind_dir: Path, audit_file: Path) -> dict[str, Any]:
    """批量导入已填写的抽查复核表（严查专用复核字段、抽样身份与原文材料一致性，拒收初评草稿）。"""
    if (blind_dir / "scores_final_locked.json").exists():
        raise BlindEvalError("最终评分已锁定，禁止再导入抽查复核记录")
    expected_ids, idx, items_by_bid = _verify_blind_pack_integrity(blind_dir)
    locked = _load_and_verify_initial_locked(
        blind_dir, expected_pack_sha=idx["pack_sha256"], expected_blind_ids=expected_ids
    )
    meta = _load_and_verify_audit_meta(
        blind_dir, expected_pack_sha=idx["pack_sha256"], expected_initial_sha=locked["initial_scores_sha256"],
        expected_total=len(expected_ids),
    )
    _verify_audit_sheet_on_disk(blind_dir, meta=meta, items_by_bid=items_by_bid)
    sampled_ids = list(meta["blind_ids"])
    sampled_set = set(sampled_ids)
    sample_sha = str(meta["audit_sample_sha256"])

    raw_rows = _read_jsonl(audit_file, audit_file.name)
    if not raw_rows:
        raise BlindEvalError(f"复核导入文件为空：{audit_file.name}")
    seen: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    now_ts = _now_utc_iso()
    for row in raw_rows:
        bid = row.get("blind_id")
        if bid in seen:
            raise BlindEvalError(f"抽查复核文件存在重复编号：{bid}")
        seen.add(bid)
        cleaned = _validate_single_audit_row(row, sampled_set, expected_sample_sha=sample_sha)
        # 若导入文件携带材料字段（如填好的 audit_sheet.jsonl），逐项比对原盲评包防止篡改抽查材料
        if any(f in row for f in AUDIT_MATERIAL_FIELDS):
            _verify_audit_row_material(row, items_by_bid[bid], source_label=audit_file.name, require_all_fields=False)
        cleaned.setdefault("audited_at_utc", now_ts)
        by_id[bid] = cleaned
    ordered = [by_id[b] for b in sampled_ids if b in by_id]
    _write_jsonl(blind_dir / "audit_pack" / "audit_scores.jsonl", ordered)
    missing = [b for b in sampled_ids if b not in seen]
    return {
        "imported": len(ordered),
        "n_sampled": len(sampled_ids),
        "missing_blind_ids": missing,
        "complete": len(missing) == 0,
    }


def _load_and_verify_audit_meta(
    blind_dir: Path,
    *,
    expected_pack_sha: str,
    expected_initial_sha: str,
    expected_total: int,
) -> dict[str, Any]:
    audit_dir = blind_dir / "audit_pack"
    if not audit_dir.exists() or not audit_dir.is_dir():
        raise BlindEvalError("未执行随机复核抽样（缺少 audit_pack/），禁止终锁或带复核声明揭晓")
    for p in sorted(audit_dir.iterdir()):
        if not p.is_file() or p.name not in ALLOWED_AUDIT_PACK_FILES:
            raise BlindEvalError(f"audit_pack/ 含非白名单文件或子目录：{p.name}")
    meta = _read_json(audit_dir / "audit_sample_meta.json", "audit_sample_meta.json")
    if not isinstance(meta, dict):
        raise BlindEvalError("audit_sample_meta.json 不是 JSON 对象")
    if "audit_meta_sha256" in meta:
        core = {k: v for k, v in meta.items() if k != "audit_meta_sha256"}
        if canonical_json_sha256(core) != meta.get("audit_meta_sha256"):
            raise BlindEvalError("audit_sample_meta.json 封签校验失败（可能已篡改）")
    if meta.get("pack_sha256") != expected_pack_sha:
        raise BlindEvalError("audit_sample_meta.json 的 pack_sha256 与当前盲评包不符")
    if meta.get("initial_scores_sha256") != expected_initial_sha:
        raise BlindEvalError("audit_sample_meta.json 未绑定当前初评锁分摘要（initial_scores_sha256 不符）")
    if meta.get("initial_judgments_hidden") is not True:
        raise BlindEvalError("audit_sample_meta.json 未确认隐藏初判")
    sampled_ids = meta.get("blind_ids")
    want_k = min(10, expected_total)
    if (
        not isinstance(sampled_ids, list)
        or len(sampled_ids) != want_k
        or len(set(sampled_ids)) != want_k
        or meta.get("n_sampled") != want_k
    ):
        raise BlindEvalError(f"抽查样本数不合法：期望无放回 {want_k} 份，实际 {len(sampled_ids) if isinstance(sampled_ids, list) else sampled_ids!r}")
    if canonical_json_sha256(sampled_ids) != meta.get("audit_sample_sha256"):
        raise BlindEvalError("audit_sample_meta.json 的 audit_sample_sha256 校验失败")
    return meta


def _load_filled_audit_by_id(
    blind_dir: Path,
    *,
    meta: dict[str, Any],
    items_by_bid: dict[str, dict[str, Any]],
    allow_incomplete: bool = False,
) -> dict[str, dict[str, Any]]:
    """读取并校验当前已填写的复核结论（audit_scores.jsonl 优先，否则直接读取已填写的 audit_sheet.jsonl）。"""
    sheet_rows = _verify_audit_sheet_on_disk(blind_dir, meta=meta, items_by_bid=items_by_bid)
    sampled_ids = list(meta["blind_ids"])
    sampled_set = set(sampled_ids)
    sample_sha = str(meta["audit_sample_sha256"])

    scores_path = blind_dir / "audit_pack" / "audit_scores.jsonl"
    raw_audit_rows = _read_jsonl(scores_path, "audit_scores.jsonl") if scores_path.exists() else sheet_rows
    if not raw_audit_rows:
        if allow_incomplete:
            return {}
        raise BlindEvalError("抽查表尚未填写任何复核结论，禁止终锁或带复核声明揭晓")

    seen: set[str] = set()
    audit_by_id: dict[str, dict[str, Any]] = {}
    for row in raw_audit_rows:
        bid = row.get("blind_id")
        if allow_incomplete and (not row.get("audit_label") and not row.get("audit_reason")):
            continue
        if bid in seen:
            raise BlindEvalError(f"抽查复核存在重复编号：{bid}")
        seen.add(bid)
        audit_by_id[bid] = _validate_single_audit_row(row, sampled_set, expected_sample_sha=sample_sha)
    return audit_by_id


def verify_audit_completed(
    blind_dir: Path,
    *,
    expected_pack_sha: str,
    initial_locked: dict[str, Any],
    items_by_bid: dict[str, dict[str, Any]],
    revisions: list[dict[str, Any]],
) -> dict[str, Any]:
    """严格核验抽查复核记录完整性：抽查材料一致、隐藏初判、全部样本使用专用格式填写、
    跨时间摘要稳定、且所有分歧均已在填写复核结论之后绑定登记明确裁决。"""
    initial_scores = initial_locked["scores"]
    initial_by_id = {r["blind_id"]: r for r in initial_scores}
    meta = _load_and_verify_audit_meta(
        blind_dir,
        expected_pack_sha=expected_pack_sha,
        expected_initial_sha=initial_locked["initial_scores_sha256"],
        expected_total=len(initial_scores),
    )
    sampled_ids = list(meta["blind_ids"])
    sample_sha = str(meta["audit_sample_sha256"])
    audit_by_id = _load_filled_audit_by_id(
        blind_dir, meta=meta, items_by_bid=items_by_bid, allow_incomplete=False
    )

    missing = [b for b in sampled_ids if b not in audit_by_id]
    if missing:
        raise BlindEvalError(f"抽查复核未完成，以下抽查编号尚未独立填写：{missing}")

    ordered_audit_cores = [_audit_entry_core(audit_by_id[b]) for b in sampled_ids]
    disagreement_ids: list[str] = []
    for bid in sampled_ids:
        init_r = initial_by_id[bid]
        aud_r = audit_by_id[bid]
        if (aud_r["audit_label"] != init_r["label"]) or (aud_r["audit_is_correct_refusal"] != init_r["is_correct_refusal"]):
            disagreement_ids.append(bid)

    # 核对每条分歧都绑定了针对当前已填写复核结论（audit_entry_sha256）的明确裁决，拒绝早于复核的过期修订
    unresolved: list[str] = []
    for bid in disagreement_ids:
        aud_r = audit_by_id[bid]
        want_entry_sha = canonical_json_sha256(_audit_entry_core(aud_r))
        matched = any(
            r.get("blind_id") == bid
            and isinstance(r.get("revision_reason"), str)
            and r["revision_reason"].strip()
            and r.get("adjudicates_audit_sample_sha256") == sample_sha
            and r.get("adjudicates_audit_entry_sha256") == want_entry_sha
            and r.get("adjudicates_audit_label") == aud_r["audit_label"]
            and r.get("adjudicates_audit_is_correct_refusal") == aud_r["audit_is_correct_refusal"]
            for r in revisions
        )
        if not matched:
            unresolved.append(bid)

    if unresolved:
        raise BlindEvalError(
            f"抽查复核发现与初评存在分歧，但缺少绑定当前复核结论的有效裁决记录：{unresolved}；"
            "请在完成该项复核填写后使用 record-revision 登记明确裁决再终锁（早于复核的旧修订不计入分歧解决）"
        )

    return {
        "audit_completed": True,
        "initial_judgments_hidden": True,
        "n_sampled": len(sampled_ids),
        "n_audit_completed": len(ordered_audit_cores),
        "n_audit_disagreements": len(disagreement_ids),
        "n_disagreements_resolved": len(disagreement_ids),
        "audit_sample_sha256": sample_sha,
        "audit_scores_sha256": canonical_json_sha256(ordered_audit_cores),
    }


def record_revision(
    *,
    blind_dir: Path,
    blind_id: str,
    revised_label: str,
    revision_reason: str,
    doc_location: str = "",
    is_correct_refusal: bool | None = None,
    broken_blind: bool = False,
) -> dict[str, Any]:
    """保留初评原件不变，追加写入一条复核分歧裁决或修订记录。

    - 若该编号当前已有填写完成的复核结论，自动绑定其 audit_entry_sha256 作为有效分歧裁决；
      若尚未填写复核结论，则不绑定（不会冒充后续复核分歧的裁决）；
    - 当 revised_label 改为非 strict 且未显式传 is_correct_refusal=True 时，自动清除修订后的
      revised_is_correct_refusal（记为 False），同时在 initial_is_correct_refusal 中完整保留初评原判。
    """
    if (blind_dir / "scores_final_locked.json").exists():
        raise BlindEvalError("最终评分已锁定（scores_final_locked.json 已存在），禁止再写入修订")
    expected_ids, idx, items_by_bid = _verify_blind_pack_integrity(blind_dir)
    locked = _load_and_verify_initial_locked(
        blind_dir, expected_pack_sha=idx["pack_sha256"], expected_blind_ids=expected_ids
    )
    by_id = {r["blind_id"]: r for r in locked["scores"]}
    if blind_id not in by_id:
        raise BlindEvalError(f"未知的匿名编号：{blind_id}")
    if revised_label not in VALID_LABELS_SET:
        raise BlindEvalError(f"非法修订标签：{revised_label!r}")
    if not isinstance(revision_reason, str) or not revision_reason.strip():
        raise BlindEvalError("修订记录必须提供非空 revision_reason")
    orig = by_id[blind_id]
    if is_correct_refusal is None:
        eff_cr = bool(orig["is_correct_refusal"]) if revised_label == "strict" else False
    else:
        eff_cr = bool(is_correct_refusal)
    if eff_cr and revised_label != "strict":
        raise BlindEvalError("正确拒答标记（is_correct_refusal=true）仅允许用于 strict 标签")

    # 检查是否针对当前已填写的复核结论作裁决
    adj_sample_sha: str | None = None
    adj_entry_sha: str | None = None
    adj_label: str | None = None
    adj_cr: bool | None = None
    if (blind_dir / "audit_pack" / "audit_sample_meta.json").exists():
        meta = _load_and_verify_audit_meta(
            blind_dir,
            expected_pack_sha=idx["pack_sha256"],
            expected_initial_sha=locked["initial_scores_sha256"],
            expected_total=len(expected_ids),
        )
        filled_audit = _load_filled_audit_by_id(
            blind_dir, meta=meta, items_by_bid=items_by_bid, allow_incomplete=True
        )
        cur_aud = filled_audit.get(blind_id)
        if cur_aud is not None:
            adj_sample_sha = str(meta["audit_sample_sha256"])
            adj_entry_sha = canonical_json_sha256(_audit_entry_core(cur_aud))
            adj_label = cur_aud["audit_label"]
            adj_cr = cur_aud["audit_is_correct_refusal"]

    rev = {
        "blind_id": blind_id,
        "initial_label": orig["label"],
        "initial_is_correct_refusal": orig["is_correct_refusal"],
        "revised_label": revised_label,
        "revised_is_correct_refusal": eff_cr,
        "disagreement": (orig["label"] != revised_label) or (orig["is_correct_refusal"] != eff_cr),
        "revision_reason": revision_reason.strip(),
        "doc_location": doc_location.strip() or orig.get("doc_location", ""),
        "reviewer_note": "owner_self_audit",
        "broken_blind": bool(broken_blind),
        "adjudicates_audit_sample_sha256": adj_sample_sha,
        "adjudicates_audit_entry_sha256": adj_entry_sha,
        "adjudicates_audit_label": adj_label,
        "adjudicates_audit_is_correct_refusal": adj_cr,
        "recorded_at_utc": _now_utc_iso(),
    }
    rev_path = blind_dir / "revisions.jsonl"
    existing = _read_jsonl(rev_path, "revisions.jsonl")
    existing.append(rev)
    _write_jsonl(rev_path, existing)
    return rev


def _replay_revisions(initial_scores: list[dict[str, Any]], revisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """确定性重放初评锁分 + 修订链，验证每条修订的初始标签与初评一致并返回唯一确定的终评列表。"""
    initial_by_id = {r["blind_id"]: r for r in initial_scores}
    final_by_id = {r["blind_id"]: dict(r) for r in initial_scores}
    for idx, rev in enumerate(revisions, 1):
        bid = rev.get("blind_id")
        if bid not in initial_by_id:
            raise BlindEvalError(f"revisions.jsonl 第 {idx} 行含未知 blind_id：{bid!r}")
        orig = initial_by_id[bid]
        if rev.get("initial_label") != orig["label"] or rev.get("initial_is_correct_refusal") != orig["is_correct_refusal"]:
            raise BlindEvalError(f"revisions.jsonl 第 {idx} 行的 initial_label 与初评锁分原件不一致")
        rlab = rev.get("revised_label")
        if rlab not in VALID_LABELS_SET:
            raise BlindEvalError(f"revisions.jsonl 第 {idx} 行 revised_label 非法：{rlab!r}")
        rcr = rev.get("revised_is_correct_refusal")
        if type(rcr) is not bool or (rcr and rlab != "strict"):
            raise BlindEvalError(f"revisions.jsonl 第 {idx} 行 revised_is_correct_refusal 非法")
        reason = rev.get("revision_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise BlindEvalError(f"revisions.jsonl 第 {idx} 行缺少非空 revision_reason")
        final_by_id[bid]["label"] = rlab
        final_by_id[bid]["is_correct_refusal"] = rcr
        final_by_id[bid]["revised"] = True
        final_by_id[bid]["revision_reason"] = reason.strip()
        if rev.get("doc_location"):
            final_by_id[bid]["doc_location"] = str(rev["doc_location"]).strip()
    return [final_by_id[r["blind_id"]] for r in initial_scores]


def lock_final_scores(blind_dir: Path, *, owner_confirm: bool) -> dict[str, Any]:
    """负责人确认后锁定最终评分：强制校验盲评包、初评锁分、真实抽查完成、分歧处置与修订链。"""
    if not owner_confirm:
        raise BlindEvalError("锁定最终评分必须显式提供 --owner-confirm")
    if (blind_dir / "scores_final_locked.json").exists():
        raise BlindEvalError("scores_final_locked.json 已存在，禁止覆盖")

    expected_ids, idx, items_by_bid = _verify_blind_pack_integrity(blind_dir)
    locked = _load_and_verify_initial_locked(
        blind_dir, expected_pack_sha=idx["pack_sha256"], expected_blind_ids=expected_ids
    )
    revisions = _read_jsonl(blind_dir / "revisions.jsonl", "revisions.jsonl")
    audit_info = verify_audit_completed(
        blind_dir,
        expected_pack_sha=idx["pack_sha256"],
        initial_locked=locked,
        items_by_bid=items_by_bid,
        revisions=revisions,
    )
    ordered_final = _replay_revisions(locked["scores"], revisions)
    core = {
        "format": "formal_final_scores_locked_v2",
        "locked_at_utc": _now_utc_iso(),
        "pack_sha256": locked["pack_sha256"],
        "initial_scores_sha256": locked["initial_scores_sha256"],
        "revisions_sha256": canonical_json_sha256(revisions),
        "audit_summary": audit_info,
        "n_revisions": len(revisions),
        "n_label_changes": sum(1 for r in revisions if r.get("disagreement")),
        "any_broken_blind": any(bool(r.get("broken_blind")) for r in revisions),
        "final_scores_sha256": canonical_json_sha256(ordered_final),
        "revisions": revisions,
        "scores": ordered_final,
    }
    doc = core | {"final_lock_sha256": canonical_json_sha256(core)}
    _write_json(blind_dir / "scores_final_locked.json", doc)
    return {
        "locked": True,
        "initial_scores_sha256": doc["initial_scores_sha256"],
        "final_scores_sha256": doc["final_scores_sha256"],
        "audit_completed": True,
        "n_sampled": audit_info["n_sampled"],
        "n_audit_disagreements": audit_info["n_audit_disagreements"],
        "n_revisions": doc["n_revisions"],
        "n_label_changes": doc["n_label_changes"],
    }


def nearest_rank_p95(values: list[float]) -> float | None:
    """正式口径最近秩 P95：升序排列后取第 ceil(0.95 × N) 项（1-based）。"""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    idx = max(1, math.ceil(0.95 * len(s))) - 1
    return round(s[idx], 6)


def median_latency(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(statistics.median(float(v) for v in values)), 6)


def _slot_latency_seconds(slot: dict[str, Any]) -> float:
    t = slot.get("timing") or {}
    base = float(t.get("retrieve", 0.0)) + float(t.get("generate", 0.0))
    if slot.get("path") == "C":
        base += float(t.get("rewrite", 0.0))
    return base


def _summarize_path_ledger_costs(inspection, path: str | None) -> dict[str, Any]:
    """从经核验的待结与结算流水按精确 Decimal 汇总费用，并细分 5 类真实请求次数并与总调用数核对。"""
    seqs = [
        seq for seq, rec in sorted(inspection.pending_by_seq.items())
        if path is None or rec.get("path") == path
    ]
    known_cost = Decimal("0")
    unknown_reserved = Decimal("0")
    known_calls = 0
    unknown_calls = 0
    kind_counts: Counter[str] = Counter()

    for seq in seqs:
        p_rec = inspection.pending_by_seq[seq]
        ck = str(p_rec.get("call_kind") or ("query_rewrite" if p_rec.get("role") == "rewrite" else "answer_initial"))
        kind_counts[ck] += 1
        s_rec = inspection.settled_by_seq.get(seq)
        if s_rec is None:
            unknown_calls += 1
            unknown_reserved += parse_decimal(p_rec["reserve_rmb"], field_name=f"pending[{seq}].reserve_rmb")
            continue
        if s_rec.get("usage_known") is True and s_rec.get("cost_rmb") is not None:
            known_calls += 1
            known_cost += parse_decimal(s_rec["cost_rmb"], field_name=f"settled[{seq}].cost_rmb", allow_zero=True)
        else:
            unknown_calls += 1
        if s_rec.get("retained_reserve_rmb") is not None:
            unknown_reserved += parse_decimal(
                s_rec["retained_reserve_rmb"], field_name=f"settled[{seq}].retained_reserve_rmb", allow_zero=True
            )

    breakdown = {k: int(kind_counts.get(k, 0)) for k in CALL_KINDS}
    assert sum(breakdown.values()) == len(seqs)

    return {
        "calls": len(seqs),
        "call_breakdown": breakdown,
        "format_retries": breakdown["format_retry"],
        "supplement_answers": breakdown["supplement_answer"],
        "targeted_rewrites": breakdown["targeted_rewrite"],
        "known_usage_calls": known_calls,
        "unknown_usage_calls": unknown_calls,
        "known_cost_rmb": fmt_decimal(known_cost),
        "unknown_reserved_rmb": fmt_decimal(unknown_reserved),
        "total_budget_occupied_rmb": fmt_decimal(known_cost + unknown_reserved),
        "cost_complete": unknown_calls == 0,
        "provider_bill_rmb": None,
    }


def _safe_subgroup_counts(
    item_meta_by_id: dict[str, dict[str, Any]],
    item_ids: list[str],
    field: str,
    *,
    min_group_size: int = MIN_DISCLOSURE_GROUP_SIZE,
) -> dict[str, Any]:
    """对语言/题型分组计数：小于 min_group_size 的可识别小组合并为 other_merged；合并后仍不足则抑制外发。"""
    raw_counts = Counter(str(item_meta_by_id.get(iid, {}).get(field, "unknown")) for iid in item_ids)
    kept: dict[str, int] = {}
    merged_total = 0
    merged_keys: list[str] = []
    for k, cnt in sorted(raw_counts.items()):
        if cnt >= min_group_size:
            kept[k] = cnt
        else:
            merged_total += cnt
            merged_keys.append(k)
    suppressed = False
    if merged_total >= min_group_size:
        kept["other_merged"] = merged_total
    elif merged_total > 0:
        suppressed = True
    return {
        "counts": kept,
        "min_group_size": min_group_size,
        "small_groups_merged_or_suppressed": bool(merged_keys),
        "suppressed_residual_count": merged_total if suppressed else 0,
    }


def _path_label_summary(labels_and_cr: list[tuple[str, bool]], n_items: int) -> dict[str, Any]:
    counts = {lab: 0 for lab in VALID_LABELS}
    correct_refusal = 0
    for lab, is_cr in labels_and_cr:
        counts[lab] += 1
        if is_cr:
            correct_refusal += 1
    assert sum(counts.values()) == n_items
    return {
        **counts,
        "total": n_items,
        "strict_rate": round(counts["strict"] / n_items, 4) if n_items else None,
        "correct_refusal": correct_refusal,
        "wrong_plus_miss_refusal": counts["wrong"] + counts["miss_refusal"],
    }


def _verify_sanitized_no_per_item_leak(
    sanitized_json_text: str,
    sanitized_md_text: str,
    *,
    forbidden_exact_tokens: set[str],
    forbidden_long_texts: set[str],
) -> None:
    """核对脱敏 JSON 与 Markdown 均不含任何题号、slot_id、盲评编号、原问、回答原文或评分理由。"""
    for label, blob in (("sanitized_summary.json", sanitized_json_text), ("sanitized_summary.md", sanitized_md_text)):
        for tok in sorted(forbidden_exact_tokens):
            if tok and tok in blob:
                raise BlindEvalError(f"脱敏汇总防泄露检查失败（{label}）：发现逐题或盲评标识 {tok!r}")
        for txt in sorted(forbidden_long_texts):
            s = txt.strip()
            if len(s) >= 8 and s in blob:
                raise BlindEvalError(f"脱敏汇总防泄露检查失败（{label}）：发现逐题文本材料泄露")


def reveal_and_summarize(
    *,
    run_dir: Path,
    blind_dir: Path,
    owner_confirm: bool,
    items_path: Path | None = None,
    min_group_size: int = MIN_DISCLOSURE_GROUP_SIZE,
) -> dict[str, Any]:
    """负责人确认后解封映射，全链复核运行终态、账本、盲评包、初评、真实抽查与终评，输出本地明细与脱敏汇总。"""
    if not owner_confirm:
        raise BlindEvalError("揭晓与汇总必须显式提供 --owner-confirm")

    # 禁止二次揭晓覆盖原结果
    owner_dir = blind_dir / "owner_revealed"
    codex_dir = blind_dir / "codex_summary"
    for existing_out in (
        owner_dir / "owner_detail.json",
        codex_dir / "sanitized_summary.json",
        codex_dir / "sanitized_summary.md",
    ):
        if existing_out.exists():
            raise BlindEvalError(f"揭晓结果已存在（{existing_out.name}），禁止二次揭晓覆盖原结果")

    # 1) 统一核验运行目录：含完成封签、前后索引 v2 一致、账本复算与题位完整性
    inspection = inspect_run_dir(run_dir)
    if inspection.manifest is None:
        raise BlindEvalError(f"运行目录缺少 manifest.json：{run_dir}")
    if inspection.status != "completed":
        raise BlindEvalError(
            f"运行未完成或未通过终态核账与索引复核（状态={inspection.status}），禁止发布完整成绩；"
            f"详见：{inspection.issues or ['未完成全部 2N 题位']}"
        )

    # 2) 强制校验冻结标准/分组来源文件 SHA256（正式全量发布不得省略 --items）
    if items_path is None:
        raise BlindEvalError("正式揭晓必须提供冻结题集/标准文件 --items，缺标准与分组来源不得发布完整成绩")
    item_meta_by_id: dict[str, dict[str, Any]] = {}
    frozen_rows = _verify_frozen_items_file(items_path, inspection.manifest["dataset_sha256"])
    for row in frozen_rows:
        if isinstance(row.get("id"), str):
            item_meta_by_id[row["id"]] = row

    # 3) 从实际内容重算并校验盲评包、映射、初评、修订链、真实抽查与终评
    expected_ids, blind_idx, items_by_bid = _verify_blind_pack_integrity(blind_dir)
    if blind_idx.get("rubric_bound") is not True or any("rubric" not in doc for doc in items_by_bid.values()):
        raise BlindEvalError("盲评包导出时未绑定冻结评分标准（rubric），禁止发布正式成绩")
    initial_locked = _load_and_verify_initial_locked(
        blind_dir, expected_pack_sha=blind_idx["pack_sha256"], expected_blind_ids=expected_ids
    )

    final_scores_path = blind_dir / "scores_final_locked.json"
    if not final_scores_path.exists():
        raise BlindEvalError("必须先完成最终锁分（lock-final --owner-confirm），才能揭晓结果")
    final_doc = _read_json(final_scores_path, "scores_final_locked.json")
    if not isinstance(final_doc, dict):
        raise BlindEvalError("scores_final_locked.json 不是 JSON 对象")
    if "final_lock_sha256" in final_doc:
        fcore = {k: v for k, v in final_doc.items() if k != "final_lock_sha256"}
        if canonical_json_sha256(fcore) != final_doc.get("final_lock_sha256"):
            raise BlindEvalError("scores_final_locked.json 外层封签 final_lock_sha256 校验失败（可能已篡改）")
    if final_doc.get("pack_sha256") != blind_idx["pack_sha256"]:
        raise BlindEvalError("终评文件的 pack_sha256 与盲评包不一致，拒绝揭晓")
    if final_doc.get("initial_scores_sha256") != initial_locked["initial_scores_sha256"]:
        raise BlindEvalError("终评文件的 initial_scores_sha256 与初评锁分原件不一致，拒绝揭晓")

    disk_revisions = _read_jsonl(blind_dir / "revisions.jsonl", "revisions.jsonl")
    if disk_revisions != (final_doc.get("revisions") or []):
        raise BlindEvalError("revisions.jsonl 与 scores_final_locked.json 内嵌修订链不一致，拒绝揭晓")
    if "revisions_sha256" in final_doc and canonical_json_sha256(disk_revisions) != final_doc["revisions_sha256"]:
        raise BlindEvalError("终评文件 revisions_sha256 校验失败")

    replayed_final = _replay_revisions(initial_locked["scores"], disk_revisions)
    score_rows = final_doc.get("scores") or []
    if canonical_json_sha256(score_rows) != final_doc.get("final_scores_sha256"):
        raise BlindEvalError("终评文件 scores 内容与 final_scores_sha256 不符（可能已篡改），拒绝揭晓")
    if score_rows != replayed_final:
        raise BlindEvalError("终评文件 scores 与初评锁分叠加修订链的重放结果不符（可能已篡改），拒绝揭晓")

    audit_info = verify_audit_completed(
        blind_dir,
        expected_pack_sha=blind_idx["pack_sha256"],
        initial_locked=initial_locked,
        items_by_bid=items_by_bid,
        revisions=disk_revisions,
    )
    if (final_doc.get("audit_summary") or {}).get("audit_scores_sha256") != audit_info["audit_scores_sha256"]:
        raise BlindEvalError("终评文件绑定的复核摘要与当前 audit_pack 内容不一致，拒绝揭晓")

    # 4) 校验密封映射完整性与内容一一对应
    mapping_doc = _read_json(blind_dir / "sealed" / "mapping.json", "sealed/mapping.json")
    expected_manifest_sha = hashlib.sha256((run_dir / "manifest.json").read_bytes()).hexdigest()
    if mapping_doc.get("run_manifest_sha256") != expected_manifest_sha:
        raise BlindEvalError("映射文件的 run_manifest_sha256 与当前运行目录不匹配，拒绝揭晓")
    if mapping_doc.get("pack_sha256") != blind_idx["pack_sha256"]:
        raise BlindEvalError("映射文件的 pack_sha256 与盲评包不一致，拒绝揭晓")
    if mapping_doc.get("dataset_sha256") and mapping_doc.get("dataset_sha256") != inspection.manifest["dataset_sha256"]:
        raise BlindEvalError("映射文件的 dataset_sha256 与运行目录不一致，拒绝揭晓")
    mapping_core = {k: v for k, v in mapping_doc.items() if k != "mapping_sha256"}
    if canonical_json_sha256(mapping_core) != mapping_doc.get("mapping_sha256"):
        raise BlindEvalError("映射文件 mapping_sha256 校验失败（文件可能已篡改）")

    entries = mapping_doc.get("entries") or {}
    score_by_bid = {r["blind_id"]: r for r in score_rows}
    if set(entries.keys()) != set(expected_ids) or set(score_by_bid.keys()) != set(expected_ids):
        raise BlindEvalError("映射匿名编号、盲评包编号与终评编号集合不匹配，拒绝揭晓")

    schedule = inspection.manifest["schedule"]
    n_items = int(inspection.manifest["n_items"])
    if len(entries) != 2 * n_items:
        raise BlindEvalError(f"映射数量（{len(entries)}）不等于 2N（{2 * n_items}），拒绝揭晓")

    by_item_path: dict[tuple[str, str], dict[str, Any]] = {}
    item_ids_ordered: list[str] = []
    seen_item_ids: set[str] = set()
    for slot in schedule:
        iid = slot["item_id"]
        if iid not in seen_item_ids:
            seen_item_ids.add(iid)
            item_ids_ordered.append(iid)

    for bid, m in entries.items():
        sid = m["slot_id"]
        if sid not in inspection.completed_slots:
            raise BlindEvalError(f"映射中的 slot_id 不在已完成题位记录中")
        slot_rec = inspection.completed_slots[sid]
        bdoc = items_by_bid[bid]
        # 核实盲评单份材料与运行记录完全一致（防暗换回答或出处）
        if (
            bdoc["question"] != slot_rec["question"]
            or bdoc["as_of"] != slot_rec["as_of"]
            or bdoc["found"] != slot_rec["found"]
            or bdoc["answer"] != slot_rec["answer"]
        ):
            raise BlindEvalError(f"盲评材料 {bid} 与运行目录对应题位内容不符，拒绝揭晓")
        if m.get("item_doc_sha256") and m["item_doc_sha256"] != canonical_json_sha256(bdoc):
            raise BlindEvalError(f"盲评材料 {bid} 内容摘要与封存映射不一致，拒绝揭晓")
        if slot_rec.get("error") and score_by_bid[bid]["label"] != "failed":
            raise BlindEvalError(f"执行错误的题位不得被评为 {score_by_bid[bid]['label']!r}，拒绝揭晓")
        if not slot_rec.get("error") and score_by_bid[bid]["label"] in ("not_run", "failed"):
            raise BlindEvalError(
                f"评分标签与实际执行状态冲突：{bid} 已正常执行完成，不得人工标为 {score_by_bid[bid]['label']!r}；"
                "存在异常或未执行题位时仅可查看进度，禁止发布完整成绩与有效延迟"
            )

        key = (m["item_id"], m["path"])
        if key in by_item_path:
            raise BlindEvalError(f"映射存在重复的 (item_id, path)")
        by_item_path[key] = {
            "blind_id": bid,
            "mapping": m,
            "score": score_by_bid[bid],
            "slot": slot_rec,
        }

    for iid in item_ids_ordered:
        if (iid, "A") not in by_item_path or (iid, "C") not in by_item_path:
            raise BlindEvalError("缺少 A 或 C 的完整配对映射，拒绝揭晓")

    # 5) 按路径统计 7 项与配对四格
    a_pairs = [(by_item_path[(iid, "A")]["score"]["label"], bool(by_item_path[(iid, "A")]["score"]["is_correct_refusal"])) for iid in item_ids_ordered]
    c_pairs = [(by_item_path[(iid, "C")]["score"]["label"], bool(by_item_path[(iid, "C")]["score"]["is_correct_refusal"])) for iid in item_ids_ordered]
    summary_a = _path_label_summary(a_pairs, n_items)
    summary_c = _path_label_summary(c_pairs, n_items)

    both_strict = 0
    only_a_strict = 0
    only_c_strict = 0
    neither_strict = 0
    owner_items: list[dict[str, Any]] = []
    regression_categories: Counter[str] = Counter()

    for iid in item_ids_ordered:
        rec_a = by_item_path[(iid, "A")]
        rec_c = by_item_path[(iid, "C")]
        la = rec_a["score"]["label"]
        lc = rec_c["score"]["label"]
        sa = (la == "strict")
        sc = (lc == "strict")
        if sa and sc:
            both_strict += 1
        elif sa and not sc:
            only_a_strict += 1
            regression_categories[f"A_strict_to_C_{lc}"] += 1
        elif not sa and sc:
            only_c_strict += 1
        else:
            neither_strict += 1

        owner_items.append({
            "item_id": iid,
            "as_of": rec_a["slot"]["as_of"],
            "A": {
                "blind_id": rec_a["blind_id"],
                "label": la,
                "is_correct_refusal": rec_a["score"]["is_correct_refusal"],
                "reason": rec_a["score"]["reason"],
                "doc_location": rec_a["score"].get("doc_location", ""),
                "latency_s": round(_slot_latency_seconds(rec_a["slot"]), 6),
                "llm_calls": rec_a["slot"]["llm_calls"],
            },
            "C": {
                "blind_id": rec_c["blind_id"],
                "label": lc,
                "is_correct_refusal": rec_c["score"]["is_correct_refusal"],
                "reason": rec_c["score"]["reason"],
                "doc_location": rec_c["score"].get("doc_location", ""),
                "latency_s": round(_slot_latency_seconds(rec_c["slot"]), 6),
                "llm_calls": rec_c["slot"]["llm_calls"],
            },
        })

    assert both_strict + only_a_strict + only_c_strict + neither_strict == n_items
    paired_2x2 = {
        "both_strict": both_strict,
        "only_a_strict": only_a_strict,
        "only_c_strict": only_c_strict,
        "neither_strict": neither_strict,
        "c_net_gain": only_c_strict - only_a_strict,
    }
    assert paired_2x2["c_net_gain"] == (summary_c["strict"] - summary_a["strict"])

    # 6) 逐题延迟统计（中位数 + 最近秩 P95）
    latency_by_path: dict[str, dict[str, Any]] = {}
    for p in ("A", "C"):
        p_slots = [by_item_path[(iid, p)]["slot"] for iid in item_ids_ordered]
        has_err = any(bool(s.get("error")) for s in p_slots)
        has_cached = any(
            bool(u.get("cached"))
            for s in p_slots
            for u in list(s.get("usage_rewrite") or []) + list(s.get("usage_answer") or [])
        )
        rw_incomplete = (p == "C") and any(s.get("live_rewrite_used") is not True for s in p_slots)
        valid = (len(p_slots) == n_items) and (not has_err) and (not has_cached) and (not rw_incomplete)
        vals = [_slot_latency_seconds(s) for s in p_slots] if valid else []
        latency_by_path[p] = {
            "n_samples": len(vals),
            "latency_valid": valid,
            "median_s": median_latency(vals) if valid else None,
            "p95_nearest_rank_s": nearest_rank_p95(vals) if valid else None,
            "invalid_reason": (
                "generation_error" if has_err
                else ("cache_hit" if has_cached else ("rewrite_incomplete" if rw_incomplete else None))
            ),
        }

    costs = {
        "A": _summarize_path_ledger_costs(inspection, "A"),
        "C": _summarize_path_ledger_costs(inspection, "C"),
        "total": _summarize_path_ledger_costs(inspection, None),
    }

    group_breakdowns = {}
    if item_meta_by_id:
        group_breakdowns = {
            "lang": _safe_subgroup_counts(item_meta_by_id, item_ids_ordered, "lang", min_group_size=min_group_size),
            "type": _safe_subgroup_counts(item_meta_by_id, item_ids_ordered, "type", min_group_size=min_group_size),
        }

    comp_rec = inspection.completion_record or {}
    wall_s = comp_rec.get("wall_clock_seconds")
    total_active_wall_s = comp_rec.get("total_active_wall_seconds")
    resumed_flag = bool(comp_rec.get("resumed", False))
    sessions_count = int(comp_rec.get("sessions_count", 1))

    # 7) 负责人本地明细（含逐题对照）
    owner_detail = {
        "format": "formal_owner_revealed_detail_v2",
        "revealed_at_utc": _now_utc_iso(),
        "authorization_id": inspection.manifest["auth"]["authorization_id"],
        "commit": inspection.manifest["commit"],
        "dataset_sha256": inspection.manifest["dataset_sha256"],
        "n_items": n_items,
        "initial_scores_sha256": final_doc["initial_scores_sha256"],
        "final_scores_sha256": final_doc["final_scores_sha256"],
        "mapping_sha256": mapping_doc["mapping_sha256"],
        "audit_summary": audit_info,
        "n_revisions": final_doc["n_revisions"],
        "n_label_changes": final_doc["n_label_changes"],
        "any_broken_blind": final_doc["any_broken_blind"],
        "paths": {"A": summary_a, "C": summary_c},
        "paired_2x2": paired_2x2,
        "regression_categories": dict(regression_categories),
        "latency": latency_by_path,
        "resumed": resumed_flag,
        "sessions_count": sessions_count,
        "wall_clock_seconds": wall_s,
        "total_active_wall_seconds": total_active_wall_s,
        "cost": costs,
        "items": owner_items,
    }

    # 8) 可交 Codex 复算的脱敏汇总（严禁出现任何逐题信息、题号、盲评编号、原文或理由）
    sanitized_summary = {
        "format": "formal_codex_sanitized_summary_v2",
        "revealed_at_utc": owner_detail["revealed_at_utc"],
        "authorization_id": inspection.manifest["auth"]["authorization_id"],
        "commit": inspection.manifest["commit"],
        "dataset_sha256": inspection.manifest["dataset_sha256"],
        "index_digest_v2": inspection.manifest["pre_index_digest"],
        "index_unchanged": True,
        "n_items": n_items,
        "n_slots": 2 * n_items,
        "reviewer_disclosure": "single_owner_author_and_grader_with_blind_self_audit",
        "digests": {
            "pack_sha256": blind_idx["pack_sha256"],
            "initial_scores_sha256": final_doc["initial_scores_sha256"],
            "final_scores_sha256": final_doc["final_scores_sha256"],
            "mapping_sha256": mapping_doc["mapping_sha256"],
            "audit_sample_sha256": audit_info["audit_sample_sha256"],
            "audit_scores_sha256": audit_info["audit_scores_sha256"],
            "completion_seal_sha256": comp_rec.get("completion_seal_sha256"),
        },
        "audit_summary": {
            "audit_completed": True,
            "initial_judgments_hidden": True,
            "n_sampled": audit_info["n_sampled"],
            "n_audit_completed": audit_info["n_audit_completed"],
            "n_audit_disagreements": audit_info["n_audit_disagreements"],
            "n_disagreements_resolved": audit_info["n_disagreements_resolved"],
            "n_revisions": final_doc["n_revisions"],
            "n_label_changes": final_doc["n_label_changes"],
            "any_broken_blind": final_doc["any_broken_blind"],
        },
        "paths": {"A": summary_a, "C": summary_c},
        "paired_2x2": paired_2x2,
        "regression_categories": dict(regression_categories),
        "group_breakdowns": group_breakdowns,
        "latency": latency_by_path,
        "resumed": resumed_flag,
        "sessions_count": sessions_count,
        "wall_clock_seconds": wall_s,
        "total_active_wall_seconds": total_active_wall_s,
        "cost": costs,
    }

    md_lines = [
        "# 正式单轮配对评测脱敏汇总（供 Codex 复算）",
        "",
        f"- 授权标识：`{sanitized_summary['authorization_id']}`｜代码提交：`{sanitized_summary['commit'][:12]}`｜公开题数 `N = {n_items}`（`2N = {2 * n_items}`）",
        f"- 索引 v2 摘要：`{sanitized_summary['index_digest_v2'][:16]}…`（前后一致）｜初评锁分：`{final_doc['initial_scores_sha256'][:12]}`｜终评锁分：`{final_doc['final_scores_sha256'][:12]}`",
        f"- 盲态复核：无放回抽查 `{audit_info['n_sampled']}` 份，完成 `{audit_info['n_audit_completed']}` 份，分歧 `{audit_info['n_audit_disagreements']}` 份（已裁决 `{audit_info['n_disagreements_resolved']}` 份），修订 `{final_doc['n_revisions']}` 条",
        "",
        "## 按路径七项统计（同分母 N）",
        "",
        "| 路径 | 严格 | 部分 | 错答 | 误拒 | 漏拒 | 失败 | 未执行 | 合计 | 正确拒答 | 错答+漏拒 | 中位延迟(s) | 最近秩 P95(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p, ps in (("A", summary_a), ("C", summary_c)):
        lp = latency_by_path[p]
        med = "—" if lp["median_s"] is None else f"{lp['median_s']:.3f}"
        p95 = "—" if lp["p95_nearest_rank_s"] is None else f"{lp['p95_nearest_rank_s']:.3f}"
        md_lines.append(
            f"| {p} | {ps['strict']} | {ps['partial']} | {ps['wrong']} | {ps['false_refusal']} | "
            f"{ps['miss_refusal']} | {ps['failed']} | {ps['not_run']} | {ps['total']} | "
            f"{ps['correct_refusal']} | {ps['wrong_plus_miss_refusal']} | {med} | {p95} |"
        )
    md_lines += [
        "",
        "## 配对严格性四格",
        "",
        f"- 双方严格：{both_strict}｜仅 A 严格：{only_a_strict}｜仅 C 严格：{only_c_strict}｜双方均未严格：{neither_strict}｜C 净增：{paired_2x2['c_net_gain']:+d}",
        "",
        "## 精确费用与请求分类统计（未舍入流水，账单实付未核）",
        "",
        "| 路径 | 总请求 | 改写 | 首答 | 格式重试 | 补检再答 | 定向重写 | 已知费用(元) | 未知预留(元) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label_p, cp in (("A", costs["A"]), ("C", costs["C"]), ("合计", costs["total"])):
        cb = cp["call_breakdown"]
        md_lines.append(
            f"| {label_p} | {cp['calls']} | {cb['query_rewrite']} | {cb['answer_initial']} | "
            f"{cb['format_retry']} | {cb['supplement_answer']} | {cb['targeted_rewrite']} | "
            f"{cp['known_cost_rmb']} | {cp['unknown_reserved_rmb']} |"
        )
    sanitized_md_text = "\n".join(md_lines) + "\n"
    sanitized_json_text = json.dumps(sanitized_summary, ensure_ascii=False, indent=2) + "\n"

    # 9) 严格核验脱敏 JSON 与 Markdown 均不含任何逐题标识或逐题材料
    exact_tokens = set(item_ids_ordered) | set(entries.keys()) | {m["slot_id"] for m in entries.values()}
    long_texts: set[str] = set()
    for bdoc in items_by_bid.values():
        long_texts.add(str(bdoc.get("question") or ""))
        long_texts.add(str(bdoc.get("answer") or ""))
        rub = bdoc.get("rubric") or {}
        for pt in rub.get("answer_points") or []:
            if isinstance(pt, str):
                long_texts.add(pt)
        for grp in rub.get("evidence") or []:
            for evi in grp or []:
                if isinstance(evi, dict) and isinstance(evi.get("quote"), str):
                    long_texts.add(evi["quote"])
    for sr in score_rows:
        long_texts.add(str(sr.get("reason") or ""))
    _verify_sanitized_no_per_item_leak(
        sanitized_json_text,
        sanitized_md_text,
        forbidden_exact_tokens=exact_tokens,
        forbidden_long_texts=long_texts,
    )

    _write_json(owner_dir / "owner_detail.json", owner_detail)
    codex_dir.mkdir(parents=True, exist_ok=True)
    (codex_dir / "sanitized_summary.json").write_text(sanitized_json_text, encoding="utf-8")
    (codex_dir / "sanitized_summary.md").write_text(sanitized_md_text, encoding="utf-8")
    return {
        "owner_detail_path": str(owner_dir / "owner_detail.json"),
        "sanitized_summary_path": str(codex_dir / "sanitized_summary.json"),
        "sanitized_summary": sanitized_summary,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="T16 正式单轮评测盲评导出、人工录入、锁分抽查、复核与揭晓工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="使用独立随机源导出单份盲评视图与封存映射")
    p_exp.add_argument("--run-dir", required=True, type=Path)
    p_exp.add_argument("--blind-dir", required=True, type=Path)
    p_exp.add_argument("--items", type=Path, default=None, help="冻结标准文件（须与 manifest.dataset_sha256 一致）")
    p_exp.add_argument("--blind-seed", type=int, default=None)
    p_exp.add_argument("--allow-partial", action="store_true")

    p_gr = sub.add_parser("grade", help="录入单条盲评判定")
    p_gr.add_argument("--blind-dir", required=True, type=Path)
    p_gr.add_argument("--blind-id", required=True)
    p_gr.add_argument("--label", required=True, choices=VALID_LABELS)
    p_gr.add_argument("--reason", required=True)
    p_gr.add_argument("--doc-location", default="")
    p_gr.add_argument("--correct-refusal", action="store_true")
    p_gr.add_argument("--overwrite-draft", action="store_true")

    p_imp = sub.add_parser("import-scores", help="从填写完成的 JSONL 批量导入初评评分")
    p_imp.add_argument("--blind-dir", required=True, type=Path)
    p_imp.add_argument("--file", required=True, type=Path)

    p_val = sub.add_parser("validate", help="校验草稿评分完整性与盲评包防篡改")
    p_val.add_argument("--blind-dir", required=True, type=Path)

    p_lk = sub.add_parser("lock", help="锁定不可变初评评分")
    p_lk.add_argument("--blind-dir", required=True, type=Path)

    p_sa = sub.add_parser("sample-audit", help="从已锁初评中无放回抽查 min(10, 2N) 份（隐藏初判）")
    p_sa.add_argument("--blind-dir", required=True, type=Path)
    p_sa.add_argument("--audit-seed", type=int, default=None)

    p_ga = sub.add_parser("grade-audit", help="录入单条独立盲态复核结论")
    p_ga.add_argument("--blind-dir", required=True, type=Path)
    p_ga.add_argument("--blind-id", required=True)
    p_ga.add_argument("--label", required=True, choices=VALID_LABELS)
    p_ga.add_argument("--reason", required=True)
    p_ga.add_argument("--doc-location", default="")
    p_ga.add_argument("--correct-refusal", action="store_true")
    p_ga.add_argument("--overwrite", action="store_true")

    p_ia = sub.add_parser("import-audit", help="批量导入已填写的抽查复核表（如 audit_pack/audit_sheet.jsonl）")
    p_ia.add_argument("--blind-dir", required=True, type=Path)
    p_ia.add_argument("--file", required=True, type=Path)

    p_rev = sub.add_parser("record-revision", help="记录复核分歧裁决或修订（保留初评原件不变）")
    p_rev.add_argument("--blind-dir", required=True, type=Path)
    p_rev.add_argument("--blind-id", required=True)
    p_rev.add_argument("--revised-label", required=True, choices=VALID_LABELS)
    p_rev.add_argument("--reason", required=True)
    p_rev.add_argument("--doc-location", default="")
    cr_grp = p_rev.add_mutually_exclusive_group()
    cr_grp.add_argument("--correct-refusal", dest="correct_refusal", action="store_true", default=None)
    cr_grp.add_argument("--no-correct-refusal", dest="correct_refusal", action="store_false")
    p_rev.add_argument("--broken-blind", action="store_true")

    p_lf = sub.add_parser("lock-final", help="负责人确认并锁定最终评分（须先完成全部抽查复核与分歧处置）")
    p_lf.add_argument("--blind-dir", required=True, type=Path)
    p_lf.add_argument("--owner-confirm", action="store_true")

    p_rv = sub.add_parser("reveal", help="负责人确认后解封映射并生成本地明细与脱敏汇总（禁止二次覆盖）")
    p_rv.add_argument("--run-dir", required=True, type=Path)
    p_rv.add_argument("--blind-dir", required=True, type=Path)
    p_rv.add_argument("--items", type=Path, default=None)
    p_rv.add_argument("--min-group-size", type=int, default=MIN_DISCLOSURE_GROUP_SIZE)
    p_rv.add_argument("--owner-confirm", action="store_true")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "export":
            out = export_blind_pack(
                run_dir=args.run_dir, blind_dir=args.blind_dir,
                items_path=args.items, blind_seed=args.blind_seed, allow_partial=args.allow_partial,
            )
        elif args.cmd == "grade":
            out = record_score(
                blind_dir=args.blind_dir, blind_id=args.blind_id, label=args.label,
                reason=args.reason, doc_location=args.doc_location,
                is_correct_refusal=args.correct_refusal, overwrite_draft=args.overwrite_draft,
            )
        elif args.cmd == "import-scores":
            out = import_scores(args.blind_dir, args.file)
        elif args.cmd == "validate":
            out = validate_draft_scores(args.blind_dir)
            out = {"valid": out["valid"], "n_scored": out["n_scored"]}
        elif args.cmd == "lock":
            out = lock_initial_scores(args.blind_dir)
        elif args.cmd == "sample-audit":
            out = sample_audit_items(args.blind_dir, audit_seed=args.audit_seed)
        elif args.cmd == "grade-audit":
            out = record_audit_score(
                blind_dir=args.blind_dir, blind_id=args.blind_id, label=args.label,
                reason=args.reason, doc_location=args.doc_location,
                is_correct_refusal=args.correct_refusal, overwrite=args.overwrite,
            )
        elif args.cmd == "import-audit":
            out = import_audit_scores(args.blind_dir, args.file)
        elif args.cmd == "record-revision":
            out = record_revision(
                blind_dir=args.blind_dir, blind_id=args.blind_id,
                revised_label=args.revised_label, revision_reason=args.reason,
                doc_location=args.doc_location, is_correct_refusal=args.correct_refusal,
                broken_blind=args.broken_blind,
            )
        elif args.cmd == "lock-final":
            out = lock_final_scores(args.blind_dir, owner_confirm=args.owner_confirm)
        elif args.cmd == "reveal":
            out = reveal_and_summarize(
                run_dir=args.run_dir, blind_dir=args.blind_dir,
                owner_confirm=args.owner_confirm, items_path=args.items,
                min_group_size=args.min_group_size,
            )
        else:
            raise BlindEvalError(f"未知子命令：{args.cmd}")
        print(json.dumps(out, ensure_ascii=False, indent=2))
    except (BlindEvalError, FormalRecoveryError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
