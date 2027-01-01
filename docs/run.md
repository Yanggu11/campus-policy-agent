# Campus Policy Agent 运行指南

[返回项目首页](../README.md) · [首次准备](#首次准备) · [启动与入库](#启动与入库) · [接口](#单轮与多轮入口) · [MCP](#本地只读-mcp) · [开发评测](#开发评测) · [测试](#测试)

下列命令在仓库根目录执行。只在受控本机上运行，暂不提供公网服务。公开演示使用独立公开库，确认 `INCLUDE_PRIVATE=false`。不要对已有业务库或冻结索引执行入库、重载或测试。

## 首次准备

准备 Docker Compose、uv、Python 3.12 和学校公开原件。仓库包含[公开清单](../metadata/public-manifest.csv)与[版本表](../metadata/public-versions.csv)，不附原件。选择仓库外的新资料目录，按程序要求去掉两个文件名的 `public-` 前缀。下例避免覆盖已有文件。

```bash
export DOCS_HOST_DIR="$HOME/campus-public-docs"
mkdir -p "$DOCS_HOST_DIR/raw/public/pdf" "$DOCS_HOST_DIR/raw/public/html"
cp -n metadata/public-manifest.csv "$DOCS_HOST_DIR/manifest.csv"
cp -n metadata/public-versions.csv "$DOCS_HOST_DIR/versions.csv"
test -e .env || cp .env.example .env
```

1. 按 `manifest.csv` 中的 `url` 和 `local_path` 准备文件，例如 `raw/public/pdf/cl-001.pdf`。核对 `sha256`，网页或 PDF 更新可能导致内容不同。即使只选少量文档入库，也要准备好清单内全部公开 HTML，程序会用同站页面识别公共模板。
2. 编辑 `.env`，将 `DOCS_HOST_DIR` 设为上述目录的实际绝对路径。宿主机入库读 `DATABASE_URL`，默认地址为 `localhost:5433`。替换示例密码，确保连接串与 `POSTGRES_PASSWORD`、用户和库名一致。API 容器通过 `db:5432` 连接同一 Compose 数据库。
3. 完整向量检索需要 BGE-M3。宿主机首次执行 `--embed` 时会在缺少缓存的情况下下载权重（约 2.3 GB）。API 容器离线运行，只读挂载宿主机的 `~/.cache/huggingface`。若模型缓存另有位置，设置 `HF_CACHE_HOST_DIR` 指向实际 Hugging Face 缓存根目录。
4. 可先留空模型密钥。需要生成回答时按[模型配置](#模型配置)填写。修改容器环境后重新创建 API 容器使其生效，勿删除数据卷。

## 启动与入库

首次运行先启动数据库。等 `docker compose ps` 显示数据库健康后，再在宿主机解析原件、写入 PostgreSQL 并生成向量。`--db` 会重写选中文档并从 `versions.csv` 同步版本信息。

```bash
docker compose up -d db
docker compose ps
```

```bash
uv run python -m app.ingest --docs-dir "$DOCS_HOST_DIR" --db --embed
docker compose up -d --build
curl http://localhost:8001/health
```

已有资料库时只需后两条。API 启动后会在后台加载向量模型并建立 BM25 索引，首次预热约 20 秒，过早提问会多等一会儿。`/health` 即使数据库断开也可能返回 HTTP 200 和 `status=ok`。检查以下字段：

| 字段 | 如何判断 |
|---|---|
| `db` | `ok` 表示已连接并找到 pgvector。`down` 表示连接失败，`no-pgvector` 表示缺少扩展 |
| `docs_dir_exists` | 应为 `true`，只表示挂载目录存在 |
| `include_private` | 公开演示必须为 `false`，页面若出现非公开资料红色提示则暂停演示 |
| `llm`、`llm_roles` | 查看改写和回答密钥是否齐备，以及各环节配置的模型。未验证服务可用性 |
| `agent_engine` | 服务端全局引擎。单轮实际路径看问答响应的 `engine` |

健康检查不保证已入库或已有可用向量。若 API 已在运行，重新入库后执行以下命令刷新 BM25，检查 `chunks` 是否符合预期。重载会使等待用户补充信息的旧追问失效。

```bash
curl -X POST http://localhost:8001/index/reload
```

## 单轮与多轮入口

打开[问答页](http://localhost:8001/)，点击回答编号查看对应原文，展开“检索细节”查看查询变体和耗时。单轮页面访问 `/?q=问题` 会直接发起问答，可用于本地演示。配置密钥后这可能产生费用。页面优先使用 `/ask/stream`，在浏览器不支持流式读取或流式接口不可用且未执行时回退到 `/ask`。

| 入口 | 实际行为 |
|---|---|
| 默认单轮，不传 `engine` | 沿用 `AGENT_ENGINE`，初始为 `graph`。默认配置走常规问答路径，未指定日期时按当天处理，未强制绕过本地改写及生成缓存 |
| 显式 `engine=direct`（A） | 原问编码一次，纯向量检索，取 36 个候选，按权限及校区过滤后最多取 6 条，直接生成。不改写、不补检。`k` 固定为 6，缺向量时报不可用，不自动换路径 |
| 显式 `engine=graph`（C） | 混合检索、判断充分性、必要时补查和重写。绕过本地改写与生成缓存，关闭版本规则、条件核验与标准工具调用 |
| `POST /chat` | 多轮固定走 LangGraph，支持澄清、恢复、追问和纠正，单轮选择不传入会话 |

显式 A、C 均优先使用 `as_of`，省略时用 `2026-12-11`。显式选路本身不能证明模型、索引和参数与正式评测一致。见[单轮接入](single-turn-checks.md)、[版本开关核对](release-signoff.md#四全局版本开关核对)及[配置决策](decisions/014-single-turn.md)。

在[接口文档](http://localhost:8001/docs)试用 `/search`、`/ask`，或用以下命令。只想先检查检索结果时可加 `--data-urlencode "rewrite=false"` 关闭查询改写。检索支持 `hybrid`、`bm25`、`vector`，默认混合检索。`/search` 的向量模式与单轮 A 并不等价。

```bash
curl -G http://localhost:8001/search --data-urlencode "q=考试缺席了怎么办" --data-urlencode "mode=hybrid"
curl -G http://localhost:8001/ask --data-urlencode "q=考试缺席了怎么办"
```

先看 HTTP 状态和 `error`，再解释 `found`。无命中、模型拒答、没有密钥、模型调用失败或输出不合格都可能返回 `found=false`。若 `error` 非空，检查错误信息与 `sources` 中保留的原文。正常回答用 `[1]`、`[2]` 对应 `sources` 中的编号，`warnings` 提示漏引、无效编号或版本风险。评测仍要核对回答正文和证据。

## 模型配置

- 在 `.env` 设置 `DEEPSEEK_API_KEY`。默认 `formal` 预设使用 DeepSeek。日常开发可设置 `QWEN_API_KEY`，并将 `LLM_PRESET=dev` 用于宿主机评测的改写、生成和评判。容器独立使用 `API_LLM_PRESET`，默认 `formal`。详见[用量与模型配置](decisions/008-llm-cost.md)。
- 启用查询改写且需现场调用时，只发送问题和匹配的术语条目，多事项可拆成多条查询。若改写不可用则使用原问和可匹配的术语关键词。显式 A 跳过改写，普通路径可能复用缓存。
- [回答生成](decisions/005-cited-answer.md)会把检索到的原文片段发给模型。缺少回答密钥或调用失败时，有命中则保留原文并报告错误。检索命中不能代替生成结果。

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

本地服务采用 BM25，跨语言检索能力有限。每个进程保留最近 32 个来源标识，最多处理 64 次工具请求，拒绝的请求也计数。进程退出后来源标识失效。资料更新后须重启 MCP 进程。详见[设计与验证](decisions/013-mcp.md)。

内部 Function Calling 工具由服务端 `ToolCtx.include_private` 限定资料范围。独立 MCP 服务固定只读公开资料。协议验证与模型能否自主选对工具分开评估，见[工具实验](../TASKS.md#t13标准工具调用与只读-mcp)。

## 开发评测

以下命令仅供开发诊断。先确认连接的是开发库。配置模型密钥后，缓存缺失、现场改写、生成和评判都可能产生费用。先看预估和缓存覆盖，结束后核对用量、失败和重试。采用[文档与原文片段匹配](eval-design.md)判断证据是否命中。

```bash
uv run python -m evals.check dev
uv run python -m evals.run_retrieval dev
uv run python -m evals.run_answer dev
uv run python -m evals.ablation dev
```

- `check` 校验题目格式和证据能否在原文定位。`run_retrieval` 按题型报告 Hit@k、Recall@6 和 MRR。`run_answer` 统计拒答、误拒、引用、要点覆盖和耗时，包含模型评判。`ablation` 从纯向量检索逐项添加模块，也从完整系统逐项移除模块，加 `--answer` 可同时测回答。
- 默认只用公开资料和公开题。上述开发命令加 `--private` 可在已获准的全量环境合并私有资料和题目，私有结果与缓存留在 `evals/private/`，不提交。`check dev --private` 可能更新补充证据，先备份。正式评测只用冻结公开题，按[定版清单](release-signoff.md)另行执行。
- 快速回归集在公开环境为 [13 题](../evals/quick-dev.txt)，含私有补充时共 15 题。第一条命令用千问，复用未变化的缓存。第二条用 DeepSeek 现场计时，含自动评判，仅作开发测量。

```bash
uv run python -m evals.run_answer dev --llm dev --quick
uv run python -m evals.run_answer dev --llm formal --timing
```

[早期 12 题对照](basic-rag.md)中，11 道有答案题里基础链严格答对 7 题，主流程 5 题，主流程多发 9 次请求。[旧开发集消融](../evals/results/ablation-dev-answer.md)中，纯向量与完整检索在 45 道有依据的题里均有 41 道在前 6 条内命中全部证据组。两次实验的模型、输入和指标与[冻结前对照](pre-freeze-results.md)不同。

## 如何解读条件核验结果

[锁版 `d75f5ea` 的复核](../TASKS.md#2026-12-21-返修版验收)中，同一份校历四页构成的保留组漏检从 20/22 降至 0/22。普通开发题有 39/43 无法判断。9 条真实错答中仅新增检出 1/9，另有 3 条被判支持、5 条无法判断。针对性小修后同批检出 3/9，另有 1 条部分核实、5 条无法判断，仍漏掉 6 条。部分核实只说明部分事实与证据一致。若学院未出现在表格里，用户又只写了全小写名称，程序仍可能把其他学院的日期判为支持。小修版未重跑保留组，功能默认关闭。

[英文交换项目介绍第 3 页](decisions/012-docling.md)用图形标注选修课、法语和研究项目的学分。当前 PDF 解析可能打乱标签与数字的对应关系，即使总分正确也要按原图核对分配。

## 测试

在独立开发环境运行基础测试。数据库相关用例使用临时库。完整的公开离线 CI 还需 MCP 依赖和临时 pgvector 实例，见[操作步骤](feedback.md#临时库验证)。问答记录和反馈默认关闭。

```bash
uv sync
uv run pytest
```
