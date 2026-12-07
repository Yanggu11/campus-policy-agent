# Campus Policy Agent

面向国际学生的多语种（中 / 英 / 法）校园制度问答 Agent：用中文提问，检索学校的法语或英语原文条款，用提问的语言回答并附原文出处；没有依据时拒答，依据过期时提醒。

> 状态：v0.1 开发中。已完成：文档解析与按条款切分、入库 PostgreSQL、查询改写（术语表 + 大模型）、BM25 + 多语种向量（本地 BGE-M3）混合检索、结果去重、带引用。下一步：评测集与回答生成。个人项目。

## 文档

- [需求文档](docs/prd.md)
- [条款 schema](docs/schema.md)
- [设计决策记录](docs/decisions/)

## 本地运行

```bash
cp .env.example .env        # 改密码和 DOCS_HOST_DIR
docker compose up -d --build
curl http://localhost:8001/health
```

入库（在本机跑，数据库地址读 `.env` 的 `DATABASE_URL`）：

```bash
uv run python -m app.ingest --docs-dir /path/to/文档文件夹 --db --embed   # --embed 第一次会下载 BGE-M3（约 2.3GB）
curl -X POST http://localhost:8001/index/reload
```

检索：浏览器打开 http://localhost:8001/docs ，在 `/search` 里输入问题；或者

```bash
curl -G http://localhost:8001/search --data-urlencode "q=考试缺席了怎么办" --data-urlencode "mode=hybrid"   # mode: hybrid / bm25 / vector；rewrite=false 关闭查询改写
```

查询改写：问题命中术语表时只用术语表扩展；没命中才调大模型，需要在 `.env` 里填 `DEEPSEEK_API_KEY`（只发送用户问题和术语表，不发送文档原文），不填则只用原句。

## 测试

```bash
uv sync
uv run pytest
```

## 数据说明

原始文档不在本仓库里。仓库只包含代码和设计文档；评测和演示只使用学校官网公开的资料。非公开文档默认不加载（`INCLUDE_PRIVATE=false`）。
