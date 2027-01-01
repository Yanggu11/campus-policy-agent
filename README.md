# Campus Policy Agent · 多语种校园制度 Agent

[![公开环境离线测试](https://github.com/Yanggu11/campus-policy-agent/actions/workflows/public.yml/badge.svg)](https://github.com/Yanggu11/campus-policy-agent/actions/workflows/public.yml)
![Python](https://img.shields.io/badge/Python-FastAPI-3776AB)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![MCP](https://img.shields.io/badge/MCP-只读-555555)

## 问题与核心成果

**数字对，条件错。** 学生问 S8 交换项目的提名何时截止，系统却引用了 S9 的日期。即使数字能在原文中找到，也要核对它属于哪个项目、学年和学院。这个项目让学生用中、英、法三种语言查询 Centrale Lille 的制度，逐条回看依据。

**单轮选纯向量直答，多轮保留 LangGraph。** 在[开发集单轮对照](docs/pre-freeze-results.md)的 62 道题中，纯向量直答严格答对 40 题，Agent 工作流答对 41 题，中位耗时分别为 2.36 秒和 4.77 秒。按[预先写定的规则](docs/pre-freeze-comparison.md#计时与选择规则)，两者成绩接近，耗时决定了单轮选型。多轮需要管理上下文和追问，不在本次对照范围内。

## 演示

<img src="docs/assets/public-answer.png" width="680" alt="开发题历史回放。中文询问 CVEC 金额，回答标出 2025/26 学年的 105 欧元，并显示对应的英文原文。">

截图展示[公开开发题 dev-001 的历史回答](evals/results/answer-dev.json)。中文提问，英文原文给出 2025/26 学年的金额，不能直接沿用到其他学年。

## 架构

```mermaid
flowchart LR
    Q[中英法提问] --> M{问答方式}
    M -->|"单轮 A"| VA[BGE-M3 检索<br/>取前 6 条] --> GA[直接生成<br/>并标引用] --> ANS[带出处回答<br/>或说明缺失]
    M -->|"多轮 / 单轮 C"| R[补全条件<br/>改写问题] --> H[BM25 + BGE-M3<br/>融合去重] --> G[判断资料<br/>不足则补查一次] --> V[核对数值与引用<br/>必要时重写] --> ANS
    H -->|"多轮中条件不明"| ASK[主动追问<br/>学院、学期或校区]
    ASK -.->|"用户补充"| R
```

两条路径共用 PostgreSQL + pgvector 索引。入库时解析 PDF 和网页中的正文与表格，标注学年和校区。多轮对话会保留学院、学期等条件，必要时先追问。

网页单轮默认沿用服务配置（初始为 `graph`），**尚未切换到 A**。下拉框可手选 A 或 C。默认 `graph` 和显式 C 的日期、缓存策略有区别，见[入口说明](docs/run.md#单轮与多轮入口)。

## 方案取舍

同一公开索引、同一 DeepSeek 模型，55 道开发题加 7 道版本题。严格答对要求要点齐全、引用支持、适用条件正确，也计入正确拒答。

| 单轮方案 | 严格答对 | 错答或漏拒 | 误拒 | 中位耗时 | P95 耗时 |
|---|---:|---:|---:|---:|---:|
| **A** 纯向量直接生成 | 40/62 | 9 | 2 | **2.36 秒** | **4.61 秒** |
| **B** 混合检索直接生成 | 39/62 | 9 | 4 | 3.69 秒 | 7.07 秒 |
| **C** LangGraph 工作流 | 41/62 | 7 | 4 | 4.77 秒 | 17.26 秒 |

逐题比较 A 和 C，8 题仅 C 严格答对，7 题仅 A 严格答对，C 净增 1 题。三组与最高分相差都不超过 2 题，进入耗时比较。只有 A 通过了门槛（中位耗时不超过最快方案的 1.2 倍）。B、C 共用首轮检索，耗时按路径分段合计。详见[逐题得失与计时](docs/pre-freeze-results.md)和[选型记录](docs/decisions/014-single-turn.md)。

Codex 在隐藏系统路径的条件下对照原件为 186 份回答评分，负责人随机抽查 10 份。因负责人提出异议，Codex 在盲态下复核 55 份相关回答，改判 3 份，锁分后揭晓。[正式评测](docs/release-signoff.md)将由负责人本人盲评 A 和 C。

## 典型错误案例

在[早期 12 题对照](docs/basic-rag.md)中，S8 提名截止日是 10 月 15 日，正确证据排在第 2 位。工作流却引用了 S9 的 4 月 15 日。检索找到了正确页面，生成时仍可能选错项目。

[条件核验实验](TASKS.md#2026-12-21-返修版验收)中，锁定版在构造保留组的漏检从 **20/22 降至 0/22**，在真实错答中仅新增检出 **1/9**。针对性小修后同批检出 **3/9**，未重跑保留组，**功能默认关闭**。构造样本仅来自同一份校历的四页，普通开发题另有 39/43 无法判断。报警也不代表答案已纠正。

## 快速运行

首次使用先按[运行指南](docs/run.md#首次准备)准备 Docker、uv 和 Python 3.12，配置 `.env`、准备公开原件并入库。已有资料库和本地 BGE-M3 缓存时，在仓库根目录运行：

```bash
docker compose up -d --build
curl http://localhost:8001/health
```

确认 `db` 为 `ok`、`include_private` 为 `false` 后，打开[本机问答页](http://localhost:8001/)。无模型密钥时可查看检索原文。详见[接口、MCP、开发评测与测试](docs/run.md)。

## 局限与文档导航

- **版本与版面。** 三组在版本题上都只严格答对 2/7，[另一次开关补测](docs/version-switch-results.md)净增 1 题，未达 2 题门槛，版本规则保持关闭。[学分图解析](docs/decisions/012-docling.md)仍可能把标签和数字错配。证据本身损坏且回答与之相符时，[规则与千问均漏检 21/21](TASKS.md#t12表格条件与版本核验)。
- **工具权限。** [本地只读 MCP](docs/run.md#本地只读-mcp)仅访问公开资料，内部工具遵循服务端权限。标准工具调用协议已验证，[自动选工具未达采用标准](TASKS.md#t13标准工具调用与只读-mcp)。
- **评测与数据。** [执行保护](docs/formal-evaluation-checks.md)覆盖预算预留、断点恢复与索引校验。仓库提供代码、文档、公开元数据、开发题、历史结果和截图。学校原件和非公开题不随仓库分发。

[需求](docs/prd.md) · [条款结构](docs/schema.md) · [设计决策](docs/decisions/) · [回答核验](docs/verifier-design.md) · [院校适配](docs/decisions/011-school-adaptation.md) · [评测设计](docs/eval-design.md) · [离线 CI 与反馈](docs/feedback.md)
