-- 仅在明确指定的记录库中手工执行，应用启动时不建表。
CREATE TABLE qa_record (
    scope text NOT NULL CHECK (scope IN ('public', 'private')),
    token_hash text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    question text NOT NULL,
    answer text NOT NULL,
    found boolean NOT NULL,
    engine text NOT NULL,
    citations jsonb NOT NULL,
    tools jsonb NOT NULL,
    timing_ms jsonb NOT NULL,
    model_calls jsonb NOT NULL,
    vote smallint CHECK (vote IN (-1, 1)),
    correction text CHECK (length(correction) BETWEEN 1 AND 1000),
    updated_at timestamptz,
    PRIMARY KEY (scope, token_hash)
);
CREATE INDEX qa_record_expiry ON qa_record(scope, created_at);
