"""版本专项开发测试（docs/version-chain.md 第 10 节）：固定一组"问题 + as_of → 各版本的状态、应该用哪一版"，
检查版本判断和检索结果的排序。不调大模型（不用查询改写），不花 API 费用。

只用开发集这边的文档族（Fact Sheet、交换课程手册、防疫规定、安全须知），不碰测试集候选池：
用测试集文档调版本规则，等于在测试集上调系统。脚本开头会检查这一点。

每个用例查三件事：
1. 状态：lookup_versions 给出的各版本状态和 status 一致，适用版本和 applicable 一致；
2. 检索排序（版本规则开着，前 6 条）：同族里 as_of 那天还用不了的（没发布、没生效）不排在能用的前面；
   同族结果里排第一的是适用版本（族里没有适用版本时不查这一条）；
3. 对照：同样的检索不开版本规则时，同族排第一的是不是适用版本（看规则改变了多少）。

  uv run python -m evals.version_dev             # 公开用例，公开索引
  uv run python -m evals.version_dev --private   # 加上 evals/private/version-dev.jsonl，全量索引
"""
import argparse
import json
import sys
from datetime import date

from app.config import settings
from app.db import connect
from app.retrieval.bm25 import build_index
from app.retrieval.embed import get_embedder
from app.retrieval.pipeline import retrieve
from app.retrieval.rewrite import Rewrite
from app.retrieval.versioning import load_meta, lookup_versions, status_of, target_year
from app.version_status import NOT_AVAILABLE
from evals.check import dev_used_docs, doc_sections, overlap_pairs, pool
from evals.common import EVALS_DIR, load

K = 6


def load_cases(private: bool) -> list[dict]:
    paths = [EVALS_DIR / "version-dev.jsonl"] + ([EVALS_DIR / "private" / "version-dev.jsonl"] if private else [])
    cases = [json.loads(x) for p in paths if p.exists() for x in p.open(encoding="utf-8") if x.strip()]
    return [c for c in cases if not (private and c.get("public_only"))]


def run_case(conn, idx, c: dict, private: bool) -> tuple[list[str], dict]:
    as_of = date.fromisoformat(c["as_of"])
    tgt = target_year(c["question"])
    errs = []
    r = lookup_versions(conn, family_id=c["family"], as_of=as_of, academic_year=tgt, include_private=private)
    got = {v["doc_id"]: v["status"] for v in r.get("versions", [])}
    if got != c["status"]:
        errs.append(f"状态 {got}，应为 {c['status']}")
    if sorted(r.get("applicable", [])) != sorted(c["applicable"]):
        errs.append(f"适用版本 {r.get('applicable')}，应为 {c['applicable']}")
    meta = load_meta(conn, private)
    for d, want in c.get("also", {}).items():
        s = status_of(meta[d], meta, as_of, tgt)
        if s.code != want or (want == "unknown" and s.note):
            errs.append(f"{d} 状态 {s.code}（说明「{s.note}」），应为 {want}、不加说明")

    emb = lambda: get_embedder(settings.embedding_model)
    first = {}
    for on in (False, True):
        hits = retrieve(conn, idx, emb, settings.embedding_model, c["question"], K, "hybrid", False, private, True,
                        rw=Rewrite(c["question"]), versions=on, as_of=as_of).hits
        fam = [h for h in hits if h.doc_id in meta and meta[h.doc_id].family_id == c["family"]]
        first[on] = fam[0].doc_id if fam else None
        if on:
            codes = [h.version_code for h in fam]
            if any(a in NOT_AVAILABLE and b not in NOT_AVAILABLE for i, a in enumerate(codes) for b in codes[i + 1:]):
                errs.append(f"检索：还用不了的版本排在能用的前面 {[(h.doc_id, h.version_code) for h in fam]}")
            if c["applicable"] and fam and fam[0].doc_id not in c["applicable"]:
                errs.append(f"检索：同族排第一的是 {fam[0].doc_id}（{fam[0].version_code}），应为 {c['applicable']}")
    ok = lambda d: d is None or not c["applicable"] or d in c["applicable"]
    return errs, {"off": ok(first[False]), "on": ok(first[True]), "first_off": first[False], "first_on": first[True]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    cases = load_cases(args.private)
    with connect() as conn:
        docs = doc_sections(conn)
        p = pool(docs, dev_used_docs(load("dev", private=True), docs, overlap_pairs(conn)))
        meta = load_meta(conn, True)
        test_pool = set(p["public"]) | set(p["private"])
        for c in cases:
            fam_docs = {d for d, m in meta.items() if m.family_id == c["family"]} | set(c.get("also", {}))
            if fam_docs & test_pool:
                sys.exit(f"{c['id']}：文档族 {c['family']} 里有测试集候选池的文档 {sorted(fam_docs & test_pool)}，不能用")
        idx = build_index(conn, args.private)
        n_err, rule = 0, {"off": 0, "on": 0}
        for c in cases:
            errs, f = run_case(conn, idx, c, args.private)
            rule["off"] += f["off"]
            rule["on"] += f["on"]
            n_err += bool(errs)
            mark = "✓" if not errs else "✗"
            print(f"{mark} {c['id']} as_of {c['as_of']}  同族第一：不开规则 {f['first_off']} → 开规则 {f['first_on']}")
            for e in errs:
                print("    ", e)
    print(f"{len(cases)} 个用例，{len(cases) - n_err} 个通过；同族排第一的是适用版本：不开规则 {rule['off']}/{len(cases)}，"
          f"开规则 {rule['on']}/{len(cases)}")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
