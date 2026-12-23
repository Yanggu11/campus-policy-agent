"""公开开发集对照。默认只检索，生成须显式指定 --live 和已核对的输入摘要。"""
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import psycopg

from app.agent.graph import disable_langsmith
from app.agent.run import AskOptions, Prepared, answer_prepared, prepare_question
from app.answer import generate
from app.config import settings
from app import llm
from app.retrieval.bm25 import build_index
from app.retrieval.embed import get_embedder
from evals.common import EVAL_AS_OF, group_ranks, load
from evals.cost import unit_price

disable_langsmith()
from langchain_core.runnables import RunnableLambda  # noqa: E402

IDS = tuple(f"dev-{i:03}" for i in (1, 2, 5, 12, 13, 15, 19, 21, 24, 28, 46, 48))
MODEL = "qwen3.7-flash"
URL = "https://maas.qianwenaiapi.com/compatible-mode/v1"
OPTS = AskOptions(k=6, include_private=False, has_vectors=True, use_rewrite=False, as_of=EVAL_AS_OF)


def basic_chain(retrieve):
    """检索器可注入，配对实验使用同一首轮快照。"""
    disable_langsmith()

    def answer(p: Prepared):
        if any(h.access != "public" for h in p.hits):
            raise ValueError("仅允许公开资料")
        return generate(p.question, p.hits)

    return RunnableLambda(retrieve) | RunnableLambda(answer)


def write_row(stream, **row):
    print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)


class Budget:
    # 一个计费单位为 0.0000002 元。全部输入按未命中算，每次预留 32000 输入和 3000 输出。
    def __init__(self, post, stream):
        self.post, self.stream = post, stream
        self.calls = self.spent = 0

    def __call__(self, url, **kw):
        b = kw["json"]
        if (url != URL + "/chat/completions" or b["model"] != MODEL
                or b.get("enable_thinking") is not False or b["max_tokens"] > 3000
                or len(json.dumps(b, ensure_ascii=False).encode()) > 29000):
            raise RuntimeError("请求配置或长度超出预案")
        if self.calls >= 48 or self.spent + 44000 > 500000:
            raise RuntimeError("请求或费用预算不足")
        self.calls += 1
        write_row(self.stream, sent=self.calls)
        try:
            response = self.post(url, **kw)
            response.raise_for_status()
            data = response.json()
            a, o = data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"]
        except Exception as exc:
            raise RuntimeError("请求失败或用量未知，停止") from exc
        if type(a) is not int or type(o) is not int or a <= 0 or o < 0:
            raise RuntimeError("用量未知")
        self.spent += a + 4 * o
        write_row(self.stream, billed=self.calls, model=data.get("model"), prompt=a, completion=o,
                  total_yuan=self.spent / 5000000)
        if a > 32000 or o > 3000 or data.get("model") != MODEL or data["choices"][0]["finish_reason"] != "stop":
            raise RuntimeError("模型、用量或结束状态异常")
        return response


def run_pairs(snapshots, deps, stream):
    budget = Budget(llm.httpx.post, stream)
    chain = basic_chain(lambda key: copy.deepcopy(snapshots[key]))
    with patch.object(llm.httpx, "post", budget):
        for i, key in enumerate(IDS):
            for arm in (("basic", "graph") if i % 2 == 0 else ("graph", "basic")):
                start_cost, start_calls = budget.spent, budget.calls
                write_row(stream, start=key, arm=arm)
                t = time.perf_counter()
                if arm == "basic":
                    ans = chain.invoke(key)
                else:
                    ans = answer_prepared(*deps, copy.deepcopy(snapshots[key]), OPTS).answer
                seconds = time.perf_counter() - t
                if ans.error or budget.calls == start_calls or any(s.get("access") != "public" for s in ans.sources):
                    raise RuntimeError("回答或来源异常")
                verify = ans.verify or {}
                write_row(stream, id=key, arm=arm, answer=ans.text, found=ans.found, sources=ans.sources,
                          calls=budget.calls-start_calls, yuan=(budget.spent-start_cost)/5000000,
                          seconds=seconds, retry=verify.get("retrieval_retry", False),
                          trace=verify.get("trace", []))
                print(key, arm, budget.calls, budget.spent/5000000, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", metavar="SHA256")
    parser.add_argument("--output", type=Path, default=Path("out/t15"))
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    items = {it["id"]: it for it in load("dev") if it["reviewed"] and not it["private"]}
    with psycopg.connect(settings.database_url, options="-c default_transaction_read_only=on") as conn:
        if conn.execute("show transaction_read_only").fetchone()[0] != "on":
            raise RuntimeError("需要只读连接")
        model = settings.embedding_model
        emb = get_embedder(model)
        emb.encode(["campus"])
        deps = (conn, build_index(conn, False), lambda: emb, model)
        snapshots, inputs = {}, []
        for key in IDS:
            item = items[key]
            p = prepare_question(*deps, item["question"], OPTS)
            if len(p.hits) != OPTS.k or any(h.access != "public" for h in p.hits) or p.rw_calls:
                raise RuntimeError(f"{key} 首轮资料或改写状态异常")
            snapshots[key] = p
            inputs.append(dict(id=key, question=p.question, hits=[vars(h) for h in p.hits],
                               ranks=group_ranks(item["evidence"], p.hits)))
            print(key, inputs[-1]["ranks"], round(p.timing_retrieve, 3), flush=True)
        frozen = json.dumps(inputs, ensure_ascii=False, sort_keys=True, default=str).encode()
        digest = hashlib.sha256(frozen).hexdigest()
        print("SHA256", digest, flush=True)
        path = args.output / "inputs.json"
        if not args.live:
            with path.open("xb") as out:
                out.write(frozen)
            return
        if digest != args.live or path.read_bytes() != frozen:
            raise RuntimeError("首轮输入与预检不一致")
        settings.answer_provider, settings.answer_model = "qwen", MODEL
        settings.answer_thinking, settings.answer_max_tokens = "off", 3000
        llm.PROVIDERS["qwen"]["private_ok"] = False
        cfg = llm.role_config("answer")
        if (not cfg.api_key or cfg.base_url != URL or llm._cache is not None or
                unit_price("qwen", MODEL, 32000, False) != dict(max_prompt=32000, miss=0.2, output=0.8, hit=0.04)):
            raise RuntimeError("请核对模型、缓存和价格")
        with (args.output / "pairs.jsonl").open("x") as stream:
            run_pairs(snapshots, deps, stream)


if __name__ == "__main__":
    main()
