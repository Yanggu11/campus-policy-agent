# 问答记录与反馈

默认关闭。试用前先向参与者说明保存内容和保留期限，提醒不要输入个人信息。公开实例也可能收到敏感问题，所有问答记录和反馈都应限制访问，禁止提交到仓库。

## 临时库验证

在没有 `.env`、原文和私有样本的公开副本中，先安装锁定依赖，再运行下列命令。临时 PostgreSQL 只监听本机，退出时销毁。此流程需要本机已有 pgvector 镜像。

```sh
uv sync --locked --python 3.12 --extra mcp
(
  set -eu
  container=$(docker run --rm --pull=never -d -p 127.0.0.1::5432 -e POSTGRES_PASSWORD=ci pgvector/pgvector:pg16)
  trap 'docker stop "$container" >/dev/null' EXIT
  until docker exec "$container" pg_isready -h 127.0.0.1 -U postgres >/dev/null; do sleep 1; done
  address=$(docker port "$container" 5432/tcp)
  export DATABASE_URL="postgresql://postgres:ci@$address/postgres"
  export INCLUDE_PRIVATE=false DEEPSEEK_API_KEY='' QWEN_API_KEY='' HF_HUB_OFFLINE=1 LANGSMITH_TRACING=false
  .venv/bin/python -m scripts.public_ci
)
```

GitHub Actions 在干净检出中运行同一入口。每项数据库测试都单独建库并清理。仅允许缺少私有快速集历史结果的对照测试跳过，原因由 pytest 列出。数据库不可用、MCP 依赖缺失或其他跳过均使任务失败。

## 独立启用

验证后如需试用，由负责人指定独立 PostgreSQL 记录库，使用建表账号在空库执行一次 `db/feedback.sql`，仅授予应用账号对 `qa_record` 的查询、写入、修改和删除权限。公开和私有实例分别使用不同的数据库及账号，服务进程分别设置 `FEEDBACK_PUBLIC_URL` 或 `FEEDBACK_PRIVATE_URL`。服务端根据 `INCLUDE_PRIVATE` 选择对应连接串，缺失时关闭记录。用 Compose 时还需要显式向容器传入对应变量。应用不会自动建表或迁移主库。回退时移除对应变量后重启，已存数据另行清理。

- 同步问答、流式最终结果和多轮已完成回答可记录，包含正常拒答，排除追问和调用错误。保留问题、回答、引用定位、工具名与执行状态、分阶段毫秒耗时、逐次模型用量及缓存标记。缺失用量按未知处理。会话令牌、原始工具参数、证据正文及异常详情不持久化。邮箱、长号码和部分常见凭据按规则遮盖，仍需人工审核。
- 记录成功后页面显示点赞、点踩、纠错和删除按钮。客户端仅在当前页面内存中保存每答独立的 `feedback_token`。持有者可用此凭据修改或删除对应记录，请勿转发或缓存响应。服务端只保存凭据摘要。记录库异常时保留原问答结果。
- `POST /feedback` 的 JSON 请求体包含 `feedback_token`，另传 `vote`（1 或 -1）或 `correction`（1 至 1000 字）。重复提交更新同一回答，未传字段保持原值。`DELETE /feedback` 请求体只传凭据，删除整条记录及反馈。清空聊天会话仅清理会话状态。
- 管理员按已告知的保留期限清理过期记录。例如公开实例保留 7 天时，先用同一条件查询并确认范围，再在对应记录库执行 `DELETE FROM qa_record WHERE scope='public' AND created_at < now() - interval '7 days'`。私有实例单独处理。纠错建议仅供审核，通过后人工构造开发回归样本，禁止写入冻结测试集。
