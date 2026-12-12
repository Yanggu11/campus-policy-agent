-- 版本信息的可追溯性（docs/version-chain.md 第 4 节）：确认状态、可信度、核对日、依据进库；
-- 取代关系也记确认状态（依据写在新版那一行的 basis 里）。未经本人确认（proposed）的取代关系只做软处理，不触发硬过滤。

ALTER TABLE document_version ADD COLUMN IF NOT EXISTS version_status TEXT NOT NULL DEFAULT 'manifest'
    CHECK (version_status IN ('manifest','proposed','confirmed'));
ALTER TABLE document_version ADD COLUMN IF NOT EXISTS confidence TEXT
    CHECK (confidence IN ('high','medium','low'));
ALTER TABLE document_version ADD COLUMN IF NOT EXISTS checked_at DATE;
ALTER TABLE document_version ADD COLUMN IF NOT EXISTS basis TEXT;

ALTER TABLE version_supersedes ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'proposed'
    CHECK (status IN ('manifest','proposed','confirmed'));
