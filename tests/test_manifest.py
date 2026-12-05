"""最重要的安全测试：默认情况下，非公开文档绝不会被加载。"""
from app.ingest.manifest import load_manifest

HEADER = "doc_id,title,url,type,lang,status,local_path,version,validity\n"


def write_manifest(tmp_path):
    (tmp_path / "manifest.csv").write_text(
        HEADER
        + "cl-1,Public,https://x,html,fr,done,raw/public/html/cl-1.html,,active\n"
        + "cl-2,Private,ENT,pdf,fr,private_local,raw/private/cl-2.pdf,,unknown\n"
        + "cl-3,Dup,ENT,pdf,fr,duplicate,raw/excluded/cl-3.pdf,,\n",
        encoding="utf-8",
    )


def test_private_docs_excluded_by_default(tmp_path):
    write_manifest(tmp_path)
    assert [r.doc_id for r in load_manifest(tmp_path, include_private=False)] == ["cl-1"]


def test_private_docs_only_when_asked(tmp_path):
    write_manifest(tmp_path)
    recs = load_manifest(tmp_path, include_private=True)
    assert [(r.doc_id, r.access) for r in recs] == [("cl-1", "public"), ("cl-2", "private")]


def test_excluded_statuses_never_loaded(tmp_path):
    write_manifest(tmp_path)
    assert "cl-3" not in {r.doc_id for r in load_manifest(tmp_path, include_private=True)}
