-- 建表脚本：和 docs/schema.md 第 2 节一一对应。
-- PostgreSQL 容器第一次启动（数据卷为空）时自动执行；改了表结构要重建数据卷：
--   docker compose down -v && docker compose up -d

CREATE EXTENSION IF NOT EXISTS vector;

-- 同一份文档的所有版本（例：ECL 学业规章的 v0.1、v0.2）
CREATE TABLE document_family (
    family_id   TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    publisher   TEXT,
    doc_kind    TEXT NOT NULL
        CHECK (doc_kind IN ('regulation','guide','webpage','handbook','calendar','slides','other'))
);

-- 一个具体文件，对应 manifest.csv 的一行
CREATE TABLE document_version (
    doc_id          TEXT PRIMARY KEY,                       -- cl-NNN
    family_id       TEXT NOT NULL REFERENCES document_family,
    lang            TEXT NOT NULL CHECK (lang IN ('fr','en','fr+en')),
    translation_of  TEXT REFERENCES document_version,       -- 另一种语言版本
    version_label   TEXT,
    effective_from  DATE,
    effective_to    DATE,
    validity        TEXT NOT NULL DEFAULT 'unknown'
        CHECK (validity IN ('active','archived','unknown')),
    supersedes      TEXT REFERENCES document_version,       -- 被它取代的旧版本
    access          TEXT NOT NULL CHECK (access IN ('public','private')),
    source_url      TEXT,                                    -- 内网文件填 'ENT'
    local_path      TEXT NOT NULL,
    sha256          TEXT NOT NULL,
    fetched_at      DATE
);

-- 章节树：编 / 条 / 小标题 / 附件 / 网页面板 / 表格 / 图示
CREATE TABLE section (
    section_id  TEXT PRIMARY KEY,                            -- 例：cl-112#t3/rattrapages
    doc_id      TEXT NOT NULL REFERENCES document_version ON DELETE CASCADE,
    parent_id   TEXT REFERENCES section ON DELETE CASCADE,
    level       INT  NOT NULL,
    kind        TEXT NOT NULL
        CHECK (kind IN ('root','titre','article','heading','annex','page','table','figure','faq_item')),
    number      TEXT,                                        -- 'Titre 3'、'Article 2'、'2.4'；没有就空
    heading     TEXT,
    path        TEXT[] NOT NULL,                             -- 从根到这里的标题
    page_start  INT,
    page_end    INT
);

-- 检索单元：引用落到这一层
CREATE TABLE chunk (
    chunk_id      TEXT PRIMARY KEY,                          -- {section_id}:{序号}
    section_id    TEXT NOT NULL REFERENCES section ON DELETE CASCADE,
    seq           INT  NOT NULL,
    text          TEXT NOT NULL,                             -- 已去掉页眉页脚，开头带章节路径
    lang          TEXT NOT NULL CHECK (lang IN ('fr','en')),
    char_count    INT  NOT NULL,
    scope         JSONB NOT NULL DEFAULT '{}',               -- 适用范围：学院、年级、项目类型……
    content_hash  TEXT NOT NULL
);

-- 向量单独一张表：换模型就整表重建；以后迁到专门的向量库也只动这一张
-- 1024 维对应 BGE-M3；换模型时改这里
CREATE TABLE embedding (
    chunk_id  TEXT NOT NULL REFERENCES chunk ON DELETE CASCADE,
    model     TEXT NOT NULL,
    vector    vector(1024) NOT NULL,
    PRIMARY KEY (chunk_id, model)
);

CREATE INDEX ON section (doc_id);
CREATE INDEX ON chunk (section_id);
CREATE INDEX ON document_version (family_id);
CREATE INDEX ON embedding USING hnsw (vector vector_cosine_ops);
