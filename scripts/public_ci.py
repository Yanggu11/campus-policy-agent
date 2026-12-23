"""在干净检出和一次性 PostgreSQL 服务上执行。跳过核心测试视为失败。"""
import os
from pathlib import Path
import re
import sys

import pytest


class PublicRun:
    def __init__(self):
        self.unexpected = set()

    def pytest_runtest_logreport(self, report):
        if report.skipped and report.nodeid != (
            "tests/test_s5_eval.py::test_compare_agent_smoke_on_saved_quick_results_flags_incomparable"
        ):
            self.unexpected.add(report.nodeid)

    def pytest_collectreport(self, report):
        if report.skipped:
            self.unexpected.add(report.nodeid)


def main():
    if any(Path(p).exists() for p in (".env", "evals/private", "raw", "data")):
        sys.exit("请使用干净公开副本")
    if os.getenv("DEEPSEEK_API_KEY") or os.getenv("QWEN_API_KEY") or os.getenv("INCLUDE_PRIVATE") != "false":
        sys.exit("请移除模型密钥并关闭私有数据")
    if not re.fullmatch(r"postgresql://postgres:ci@127\.0\.0\.1:[0-9]+/postgres", os.getenv("DATABASE_URL", "")):
        sys.exit("请使用临时 CI 数据库")
    # HTTP 传输由 tests/conftest.py 阻断。额外拦截测试收集和其他 Python 客户端的网络连接。
    def offline(event, args):
        if event == "socket.connect" and isinstance(args[1], tuple):
            raise RuntimeError("离线测试禁止套接字外发")

    sys.addaudithook(offline)
    run = PublicRun()
    code = pytest.main(["-q", "-rs"], plugins=[run])
    if run.unexpected:
        sys.exit("核心测试被跳过：" + "、".join(sorted(run.unexpected)))
    return code


if __name__ == "__main__":
    sys.exit(main())
