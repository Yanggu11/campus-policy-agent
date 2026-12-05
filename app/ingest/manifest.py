"""读文档收集文件夹里的 manifest.csv，挑出可以入库的文档。"""
import csv
from dataclasses import dataclass
from pathlib import Path

USABLE = {"done": "public", "private_local": "private"}  # status → access；其他状态不入库


@dataclass
class DocRecord:
    doc_id: str
    title: str
    type: str          # pdf / html / pptx
    lang: str          # fr / en / fr+en
    access: str        # public / private
    path: Path         # 原文件的绝对路径
    url: str
    version: str
    validity: str


def load_manifest(docs_dir: Path, include_private: bool) -> list[DocRecord]:
    """include_private=False 时只返回公开文档（手册 B-9 第 5 条）。"""
    records = []
    with (docs_dir / "manifest.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            access = USABLE.get(row["status"])
            if access is None or (access == "private" and not include_private):
                continue
            records.append(DocRecord(
                doc_id=row["doc_id"], title=row["title"], type=row["type"],
                lang=row["lang"], access=access, path=docs_dir / row["local_path"],
                url=row["url"], version=row["version"], validity=row.get("validity", ""),
            ))
    return records
