# Campus Policy Agent · 多语种校园制度 Agent

[![公开环境离线测试](https://github.com/Yanggu11/campus-policy-agent/actions/workflows/public.yml/badge.svg)](https://github.com/Yanggu11/campus-policy-agent/actions/workflows/public.yml)
![Python](https://img.shields.io/badge/Python-FastAPI-3776AB)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![MCP](https://img.shields.io/badge/MCP-只读-555555)

国际学生用中文问“春季交换项目哪天截止”，资料却分散在英法文手册、表格和不同学年的通知里。这个项目检索 Centrale Lille 的公开制度，用中、英、法三种语言回答，并把结论链接到原文，方便学生核对学年、项目和适用条件。

**重点解决的问题：** 数字和引用都在，却套错了学院、年级或学年。这类回答看起来正确，自动评判也可能给满分。

- **跨语言问答**　中文提问，检索英法文制度，回答附原文出处，资料不足时说明缺什么。
- **多轮与主动追问**　LangGraph 工作流记住学院、学期和校区，条件不清时先问再答。
- **工具与协议**　实现并验证标准工具调用协议与本地只读 MCP，工具只能读取公开资料。
- **用评测做取舍**　故障注入、真实错答回放和 186 份回答盲评，不利结果同样公开。

<img src="docs/assets/public-answer.png" width="680" alt="开发题历史回放。中文询问 CVEC 金额，回答标出 2025/26 学年的 105 欧元，并显示对应的英文原文。">

[公开开发题 dev-001 的历史回答](evals/results/answer-dev.json)，在页面离线回放。金额仅对应图示学年。

## 一次问答怎样完成

```mermaid
flowchart LR
    Q[中英法提问] --> M{问答方式}
    M -->|"单轮 A"| VA[BGE-M3 检索<br/>取前 6 条] --> GA[直接生成<br/>并标引用] --> ANS[带出处回答<br/>或说明缺失]
    M -->|"多轮 / 单轮 C"| R[补全条件<br/>改写问题] --> H[BM25 + BGE-M3<br/>融合去重] --> G[判断资料<br/>不足则补查一次] --> V[核对数值与引用<br/>必要时重写] --> ANS
    H -->|"多轮中条件不明"| ASK[主动追问<br/>学院、学期或校区]
    ASK -.->|"用户补充"| R
```

两条路径共用一个 PostgreSQL + pgvector 索引，资料来自公开 PDF 与网页，入库时解析正文和表格，并标注学年与校区。

单轮目标方案是 A，C 保留作对照，多轮固定使用 LangGraph。**网页单轮默认目前仍是 C（graph）**，A 可在下拉框手动选择，验收后再切换。选型依据见[决策 014](docs/decisions/014-single-turn.md)。

## 复杂流程值得吗

同一份公开索引、同一个模型，对 62 道公开开发题的 186 份回答做盲评。严格答对要求要点、引用和适用条件都正确。

| 单轮方案 | 严格答对 | 错答或漏拒 | 误拒 | 中位耗时 | P95 耗时 |
|---|---:|---:|---:|---:|---:|
| **A** 纯向量直接生成 | 40/62 | 9 | 2 | **2.36 秒** | **4.61 秒** |
| **B** 混合检索直接生成 | 39/62 | 9 | 4 | 3.69 秒 | 7.07 秒 |
| **C** LangGraph 工作流 | 41/62 | 7 | 4 | 4.77 秒 | 17.26 秒 |

C 对 A 为 8 胜 7 负，不能说明 C 更优，延迟差距则很明显。按实验前写定的规则，单轮选 A。这个结论只适用于当前规模的公开资料和单轮问答，未测多轮。

- **版本问题仍是短板。** 62 题中的 7 道版本题，三组都只严格答对 2 题。[补测版本规则](docs/version-switch-results.md)后仅净增 1 题，未达到预定的 2 题，保持关闭。
- **较早的小样本方向相近。** [12 题对照](docs/basic-rag.md)中，基础链严格答对 7/11，主流程 5/11，主流程多 9 次请求。[旧开发集消融](evals/results/ablation-dev-answer.md)中，两者前 6 条证据完整命中均为 41/45。
- **正式成绩待公布。** 独立测试集尚未冻结。届时 A 和 C 的结果都会公开。

以上均为开发集结果，单人盲评，各实验口径不同。完整得失见[逐题报告](docs/pre-freeze-results.md)与[实验方案](docs/pre-freeze-comparison.md)。

## 三个技术难点

1. **数字对，项目却错了。** 一道 S8 提名题中，正确证据排在第 2 位，主流程却引用了 S9 的日期。用[故障注入和真实错答回放](#条件核验的局限)分别测量规则能发现什么。
2. **同一句话出现在多个学年的文件中。** 通过[版本链](docs/decisions/007-version-chain.md)区分发布日期、适用学年和替代关系。检索时的版本规则默认关闭。[宿主机与容器核对方法](docs/release-signoff.md#四全局版本开关核对)。
3. **资料只能回答一半。** [回答核验流程](docs/decisions/006-verifier.md)先列出缺失事项，再补查一次。评测分别统计整体误拒、捏造缺失内容和遗漏说明。

## 快速运行

本地需要 Docker、uv、公开原件和 BGE-M3 权重。在独立资料目录准备 [manifest.csv](metadata/public-manifest.csv) 和 [versions.csv](metadata/public-versions.csv)，将公开原件放到清单指定的相对路径。没有模型密钥时可查看检索原文。仅在受控本机环境使用，暂不提供公网服务。

```bash
test -e .env || cp .env.example .env
# 设置 DOCS_HOST_DIR，确保 POSTGRES_PASSWORD 与 DATABASE_URL 中的密码一致
docker compose up -d --build
curl http://localhost:8001/health
```

问答网页：浏览器打开 http://localhost:8001/ ，输入问题即可。回答里的编号可以点开看对应原文；"检索细节"里能看到实际拿去检索的几种说法和耗时；`/?q=问题` 可以直接打开一个问题，方便分享和录演示。顶部会显示当前是否加载了非公开文档，加载了就会出现红色提示——对外演示前确认 `INCLUDE_PRIVATE=false`。服务启动后会在后台预热（加载向量模型、建索引，约 20 秒），预热完成前提问会多等一会儿。

入库（在本机跑，数据库地址读 `.env` 的 `DATABASE_URL`）：

```bash
uv run python -m app.ingest --docs-dir /path/to/文档文件夹 --db --embed   # --embed 第一次会下载 BGE-M3（约 2.3GB）
curl -X POST http://localhost:8001/index/reload
```

检索：浏览器打开 http://localhost:8001/docs ，在 `/search` 里输入问题；或者

```bash
curl -G http://localhost:8001/search --data-urlencode "q=考试缺席了怎么办" --data-urlencode "mode=hybrid"   # mode: hybrid / bm25 / vector；rewrite=false 关闭查询改写
```

问答：在 `/ask` 里输入问题，返回带 [1] [2] 编号的回答和对应出处；或者

```bash
curl -G http://localhost:8001/ask --data-urlencode "q=考试缺席了怎么办"
```

返回里 `found=false` 表示资料里没有依据（拒答）；`warnings` 提示没标出处、引用了不存在的编号、依据可能过期等情况。

大模型：在 `.env` 里填 `DEEPSEEK_API_KEY`（正式评测和 `/ask` 默认用它）；日常开发可以再填 `QWEN_API_KEY` 并设 `LLM_PRESET=dev`，三个环节都换成更便宜的千问（[决策 008](docs/decisions/008-llm-cost.md)）。`LLM_PRESET` 只影响宿主机上的评测脚本；容器里的 `/ask` 用 `API_LLM_PRESET`，默认 DeepSeek。
- 查询改写：每个问题调一次大模型，问了几件事就拆成几条查询，术语表当提示（只发送问题和术语条目）。
- 回答生成：会把检索到的原文片段发给大模型（见[决策 005](docs/decisions/005-cited-answer.md)）。
- 不填 key 或大模型失败时：查询改写只用原句和术语表关键词，`/ask` 只返回检索到的原文。

## 本地只读 MCP

已有公开资料库时，在仓库根目录运行以下联调命令。它会启动独立客户端和服务进程，依次检查工具发现、检索、扩读、版本核对和非法请求拒绝，随后退出。无需模型密钥。

```bash
uv run --locked --extra mcp python -m evals.mcp_smoke
```

连接其他支持 stdio 的客户端时，将工作目录设为仓库根目录，命令设为 `uv`，参数如下。

```json
["run", "--locked", "--extra", "mcp", "python", "-m", "app.mcp_server"]
```

客户端按需启动服务，无需开放端口。配置沿用项目的 `DATABASE_URL`。每个进程只能读取公开资料，即使问答应用允许加载非公开文档。

| 工具 | 用法 |
|---|---|
| `search_more` | 传入 `query`，用原文语言关键词搜索，最多返回 4 条带出处和临时 `source` 的片段 |
| `read_section` | 使用本会话返回的 `source` 扩读同节内容。若没有新增片段则返回 `no_new` |
| `lookup_versions` | 使用 `source` 和可选的 `academic_year`（如 `2025-26`）核对版本，说明保存在 `version_note` |

本地服务采用 BM25，跨语言检索能力有限。每个进程保留最近 32 个来源标识，最多处理 64 次工具请求，拒绝的请求也计数。进程退出后来源标识失效。网页单轮默认与多轮对话目前均为 graph。详见[设计与验证](docs/decisions/013-mcp.md)。

## 条件核验的局限

锁版 `d75f5ea` 在 E36（多轮开发案例回放）的 9 条真实错答中仅新增检出 1 条，3 条错答仍显示为支持，5 条无法判断。该版在故障注入保留组的漏检为 0/22，样本只来自一份校历的四页。普通开发集 43 题中有 39 题无法判断。

小修后在同一批已用于开发的错答中检出 3/9，另有 1 条部分核实、5 条无法判断，仍漏掉 6 条。部分核实只说明有些事实能对上证据。若学院未出现在表格里，且用户只写了全小写名称，程序仍可能把其他学院的日期判为支持。小修版未重跑保留组，功能默认关闭。

## 已知局限

在 21 对证据已损坏的合成样本中，回答与错误证据一致，规则和千问均漏检 21/21。核对时需要回看原始版面。

英文交换项目介绍第 3 页用图形标出选修课、法语和研究项目的学分。当前 PDF 解析器会打乱标签和数字的对应关系。即使总学分正确，也不能据此确认各项分值。请按原图核对分配。v1.0 保留此限制，详见[解析器对照](docs/decisions/012-docling.md)。

## 评测

下列命令用于开发诊断，启用密钥后可能产生费用。正式方案另见[定版清单](docs/release-signoff.md)。设计见 [docs/eval-design.md](docs/eval-design.md)。仓库里的题只用公开文档出；用非公开文档出的题和结果放在 `evals/private/`，不进仓库。用"文档 + 原文片段"判断检索是否命中。

```bash
uv run python -m evals.check dev            # 校验题目格式，确认证据片段确实在文档里
uv run python -m evals.run_retrieval dev    # 检索指标 Hit@k / Recall@6 / MRR，按题型拆开
uv run python -m evals.run_answer dev       # 回答指标：拒答 / 误拒、引用正确率、要点覆盖、延迟（大模型评判）
uv run python -m evals.ablation dev          # 消融：从纯向量 RAG 起每次加一个模块，再从当前系统每次去掉一个；--answer 同时跑回答指标
# 以上评测命令加 --private：用全部文档建索引、合并 evals/private/ 里的题，结果写到 evals/private/（不进仓库）

# 日常回归（千问、15 题快速回归集、复用没变的生成和评判结果；运行前给预计费用，结束报实际费用）
uv run python -m evals.run_answer dev --llm dev --quick
# 开发集计时示例（DeepSeek，含自动评判，不用于冻结前盲评）
uv run python -m evals.run_answer dev --llm formal --timing
```

公开开发题 55 道，另有公开版本专项 7 道。开发数据仅供诊断。独立测试题数以负责人冻结时的记录为准。

## 测试

```bash
uv sync
uv run pytest
```

## 数据说明

原始文档不在本仓库里。仓库只包含代码和设计文档；评测和演示只使用学校官网公开的资料。非公开文档默认不加载（`INCLUDE_PRIVATE=false`）。

## 文档

- [需求文档](docs/prd.md)
- [基础 RAG 与主流程的 12 题对照](docs/basic-rag.md)
- [冻结前三组对照逐题报告](docs/pre-freeze-results.md)与[版本规则补测](docs/version-switch-results.md)
- [单轮与多轮入口方案](docs/decisions/014-single-turn.md)
- [离线 CI、问答记录与反馈](docs/feedback.md)（记录默认关闭）
- [条款 schema](docs/schema.md)
- [设计决策记录](docs/decisions/)
- [Verifier 设计](docs/verifier-design.md)
- [决策 011（院校适配与跨学校迁移验证）](docs/decisions/011-school-adaptation.md)
