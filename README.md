# Campus Policy Agent

国际学生用中文问“春季交换项目哪天截止”，资料却分散在英法文手册、表格和不同学年的通知里。这个项目检索 Centrale Lille 的公开制度，用中、英、法三种语言回答，并把每条结论链接到原文，方便学生核对学年、项目和适用条件。

<img src="docs/assets/public-answer.png" width="680" alt="开发题历史回放。中文询问 CVEC 金额，回答标出 2025/26 学年的 105 欧元，并显示对应的英文原文。">

[公开开发题 dev-001 的历史回答](evals/results/answer-dev.json)，在当前页面离线回放。金额仅对应图示学年。

## 一次问答怎样完成

```mermaid
flowchart LR
    D[公开 PDF 与网页] --> P[解析正文与表格] --> I[(PostgreSQL · pgvector)]
    Q[中英法提问] --> R[查询改写] --> H[BM25 + BGE-M3]
    I --> H
    H --> F[排名融合与去重] --> G{资料够吗}
    G -->|不足| T[补检索一次]
    T --> V[核对数值与引用]
    G -->|足够| V
    V --> A[带出处回答或说明缺失]
```

图示为当前 LangGraph 主流程。另实现并验证了[标准工具调用协议](docs/fc-retest.md)与[本地只读 MCP](docs/decisions/013-mcp.md)。

## 对照结果

| 范围与指标 | 基线 | 对照方案 | 结果 |
|---|---|---|---|
| 正式公开测试，严格答对题数 | A 纯向量直接生成 | 签字定版方案 | |
| [E48（冻结前盲评）](docs/pre-freeze-results.md)，公开开发 55 题＋版本 7 题 | A 纯向量 40/62 | B 混合检索 39/62，C 主流程 41/62 | C 对 A 为 8 胜 7 负，仅净多 1 道正确拒答，误拒多 2 题 |
| 同一批题的中位耗时和版本表现 | A 2.36 秒，版本 2/7 | B 3.69 秒、C 4.77 秒，版本均 2/7 | C 版本错答 3 题，A 为 1 题 |
| [E16（旧开发集）](evals/results/ablation-dev-answer.md)，前 6 条覆盖全部必要证据组 | 纯向量 41/45 | 完整检索 41/45 | 持平，误拒从 1 题增至 2 题 |
| [E47（公开开发小样本）](docs/basic-rag.md)，必答点和引用都完整 | 基础链 7/11 | 主流程 5/11 | 少答对 2 题，另有 1 道拒答题两边都正确 |
| 同一批 12 题的模型请求与生成阶段中位耗时 | 12 次，2.14 秒 | 21 次，3.61 秒 | 多 9 次请求，慢 1.47 秒 |

正式结果待独立测试集冻结后填写。各次开发实验使用不同数据和口径。E48（冻结前盲评）使用 DeepSeek，严格答对含正确拒答，三组均关闭版本规则。仅凭这批单轮题无法判定 C 更优，也无法评价多轮或主动追问。E47（基础链对照）两边共用混合检索结果。详见[冻结前的三组对照方案](docs/pre-freeze-comparison.md)。

## 三个技术难点

1. **数字对，项目却错了。** 一道 S8 提名题中，正确证据排在第 2 位，主流程却引用了 S9 的日期。用[故障注入和真实错答回放](#条件核验的局限)分别测量规则能发现什么。
2. **同一句话出现在多个学年的文件中。** 通过[版本链](docs/decisions/007-version-chain.md)区分发布日期、适用学年和替代关系。检索时的版本规则默认关闭。[宿主机与容器核对方法](docs/release-signoff.md#四版本开关核对)。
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

本地服务采用 BM25，跨语言检索能力有限。每个进程保留最近 32 个来源标识，最多处理 64 次工具请求，拒绝的请求也计数。进程退出后来源标识失效。默认问答流程仍为 graph。详见[设计与验证](docs/decisions/013-mcp.md)。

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
- [离线 CI、问答记录与反馈](docs/feedback.md)（记录默认关闭）
- [条款 schema](docs/schema.md)
- [设计决策记录](docs/decisions/)
- [Verifier 设计](docs/verifier-design.md)
- [决策 011（院校适配与跨学校迁移验证）](docs/decisions/011-school-adaptation.md)
