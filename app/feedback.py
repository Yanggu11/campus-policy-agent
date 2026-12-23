"""每条问答使用独立随机凭据。服务端按实例选库和范围，不允许客户端指定。"""
import hashlib
import re
from uuid import UUID, uuid4

import psycopg
from fastapi import APIRouter, HTTPException
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import settings

router = APIRouter()
_PII = re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]+\b|(?:\+?\d[ -]?){10,18}|"
                  r"(?:sk-|bearer\s+|(?:token|password|api_key)\s*[:=]\s*)\S+")


def _clean(text: str) -> str:
    return _PII.sub("[已隐藏]", text.replace("\x00", ""))


def _target():
    if settings.include_private:
        return "private", settings.feedback_private_url
    return "public", settings.feedback_public_url


def _key(token: UUID) -> str:
    return hashlib.sha256(token.bytes).hexdigest()


def _fields(rows, fields):
    return Jsonb([{k: _clean(v) if isinstance(v, str) else v for k, v in row.items() if k in fields}
                  for row in rows])


def record(payload: dict, calls: list[dict]) -> dict:
    """仅持久化最终答复或正常拒答。记录库失效时保留问答结果。"""
    scope, url = _target()
    if not url or payload.get("error") or "found" not in payload:
        return payload
    sources = payload.get("sources") or []
    if scope == "public" and any(s.get("access") != "public" for s in sources):
        return payload
    token = uuid4()
    trace = payload.get("verify") or {}
    try:
        with psycopg.connect(url, connect_timeout=3) as conn:
            conn.execute(
                """INSERT INTO qa_record
                   (scope, token_hash, question, answer, found, engine, citations, tools, timing_ms, model_calls)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (scope, _key(token), _clean(payload.get("query") or payload.get("message") or ""),
                 _clean(payload.get("answer") or ""), payload["found"], payload["engine"],
                 _fields(sources, {"n", "doc_id", "section_id", "chunk_ids", "citation"}),
                 _fields(trace.get("tool_calls") or [], {"round", "tool", "status", "accepted", "added", "ms"}),
                 Jsonb(payload["timing_ms"]),
                 _fields(calls, {"role", "provider", "model", "prompt", "completion", "reasoning",
                                 "cache_hit", "cached", "seconds", "peak"})),
            )
    except psycopg.Error:
        return payload | {"feedback_unavailable": True}
    return payload | {"feedback_token": str(token)}


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    feedback_token: UUID


class Feedback(Receipt):
    vote: int | None = Field(default=None, strict=True)
    correction: str | None = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_change(self):
        if self.vote not in (None, -1, 1) or (self.vote is None and not self.correction):
            raise ValueError("请选择点赞、点踩或填写纠错")
        if self.correction and "\x00" in self.correction:
            raise ValueError("纠错包含无效字符")
        return self


def _change(body: Receipt, *, delete: bool):
    scope, url = _target()
    missing = HTTPException(404, "未找到记录")
    if not url:
        raise missing
    params = (scope, _key(body.feedback_token))
    if delete:
        sql = "DELETE FROM qa_record WHERE scope=%s AND token_hash=%s"
    else:
        sql = """UPDATE qa_record SET vote=coalesce(%s,vote), correction=coalesce(%s,correction),
                 updated_at=now() WHERE scope=%s AND token_hash=%s"""
        params = (body.vote, _clean(body.correction) if body.correction else None, *params)
    try:
        with psycopg.connect(url, connect_timeout=3) as conn:
            if not conn.execute(sql, params).rowcount:
                raise missing
    except psycopg.Error:
        raise HTTPException(503, "记录库暂不可用") from None
    return {"ok": True}


@router.post("/feedback")
def submit(body: Feedback):
    return _change(body, delete=False)


@router.delete("/feedback")
def erase(body: Receipt):
    return _change(body, delete=True)
