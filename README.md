# Campus Policy Agent

面向国际学生的多语种（中 / 英 / 法）校园制度问答 Agent：用中文提问，检索学校的法语或英语原文条款，用提问的语言回答并附原文出处；没有依据时拒答，依据过期时提醒。

> 状态：v0.1 开发中（骨架阶段）。个人项目。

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

## 测试

```bash
uv sync
uv run pytest
```

## 数据说明

原始文档不在本仓库里。仓库只包含代码和设计文档；评测和演示只使用学校官网公开的资料。
