-- 版本链（docs/version-chain.md 第 4 节）：加学年、文件日期两列；取代关系改成单独一张表，可以一对多。
-- 旧库用 uv run python -m app.versions migrate --write 执行（先备份）；新库直接由 db/init.sql 建好。

ALTER TABLE document_version ADD COLUMN IF NOT EXISTS academic_year TEXT
    CHECK (academic_year ~ '^\d{4}-\d{2}$');
ALTER TABLE document_version ADD COLUMN IF NOT EXISTS issued_on TEXT
    CHECK (issued_on ~ '^\d{4}(-\d{2}(-\d{2})?)?$');
ALTER TABLE document_version DROP CONSTRAINT IF EXISTS effective_range;
ALTER TABLE document_version ADD CONSTRAINT effective_range
    CHECK (effective_from IS NULL OR effective_to IS NULL OR effective_from <= effective_to);

CREATE TABLE IF NOT EXISTS version_supersedes (
    doc_id      TEXT NOT NULL REFERENCES document_version ON DELETE CASCADE,   -- 新版本
    supersedes  TEXT NOT NULL REFERENCES document_version ON DELETE CASCADE,   -- 被它取代的旧版本
    PRIMARY KEY (doc_id, supersedes),
    CHECK (doc_id <> supersedes)
);
CREATE INDEX IF NOT EXISTS version_supersedes_old ON version_supersedes (supersedes);

ALTER TABLE document_version DROP COLUMN IF EXISTS supersedes;
