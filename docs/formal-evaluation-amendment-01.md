# 正式单轮评测方案修订说明（01）与 21 题执行申请

2027-01-01 · **负责人已于 2027-01-01 批准本修订说明、21 题正式单轮评测单轮执行与一次性公开库恢复。** 本文件作为已批准[正式单轮评测方案原文](formal-evaluation-plan.md)（SHA256 `01cae881134ee54b164a3f61f7e537f8777e0bd6ecf1250e3b7bdfcbc60049ed`）的独立修订与执行授权附件，**不修改已签署的原文**。本次批准仅限单轮公开评测与一次性新建容器/卷，不含自动续跑（续跑须另行批准）、不含网页默认切换、不触碰主库与 E48 原容器。

### 2027-01-01 负责人批准摘要

1. **确认正式方案修订说明 01**：批准下文第 1 节的全部审题方式、评分方式与初评者披露内容。
2. **批准 21 题正式单轮评测执行一轮**：官方 `deepseek-flash`，总请求上限 `84` 次，总金额上限 `0.50` 元，北京时间 `19:00` 至次日 `08:00` 前，核准输入上界 `32768`，只用公开索引；由负责人本人启动，续跑须另行批准。
3. **批准一次性公开库恢复**：使用本机已有 `pgvector/pgvector:pg16` 镜像（`--pull=never`，禁止拉取）从 `out/e48/public.dump` 恢复至全新容器与全新卷；**禁止启动 E48 原容器，禁止触碰主数据库（`5433`）**；评测结束后只清理本次新建的容器和卷。
4. **评测后信息隔离与披露更正**：Codex、Neon、Deep 不查看题目、回答、映射和逐题日志，锁分揭晓后只接收脱敏汇总；因执行代码冻结，程序自动生成的 `reviewer_disclosure` 仍写着负责人单人评分，最终报告必须按本修订说明 01 更正。

---

## 1. 方案修订内容（对应原方案第 3 节）

| 项 | 原已签署方案 | 修订后方案 |
|---|---|---|
| 审题方式 | 负责人独立审核 | **Claude 对照原件核对，负责人裁决** |
| 评分方式 | 负责人单人盲评，锁分后随机复核最多 10 份再揭晓 | **Claude 在隐藏路径的条件下初评，负责人裁决疑问项并随机抽查 10 份，锁分后揭晓** |
| 盲态与利益披露 | 披露由同一人审题与评分 | **披露初评者（Claude）在冻结前看过题目和标准答案，但未参与检索、提示词和参数调整**；初评阶段仅接收脱敏盲评包 `blind_pack/`（隐藏路径、耗时、费用与题目运行顺序），不接触密封映射与运行目录 |

- **流程边界**：初评由 Claude 在盲评视图下逐条完成并标出疑问项；负责人逐项裁决疑问项后执行初评锁分（`lock`），再无放回随机抽取 10 份（`sample-audit`）由负责人隐藏初判独立复核并裁决分歧（`record-revision`），最终由负责人确认锁分（`lock-final --owner-confirm`）后揭晓（`reveal --owner-confirm`）。
- **代码冻结与报告更正说明**：为保持执行代码与 Codex 已验收基线 `e9a0601` 逐字节一致，本次不改动 `evals/blind_eval.py`。程序自动生成的 `audit_sample_meta.json` 与 `sanitized_summary.json` 中 `reviewer_disclosure` 字段仍保留原代码字面量（负责人单人评分），**最终评测报告必须按本修订说明 01 更正并完整披露实际分工与初评者背景**。

---

## 2. 公开测试集冻结登记（2027-01-01）

| 项目 | 登记值 |
|---|---|
| 冻结日期 | `2027-01-01` |
| 公开题数 `N` | `21`（对应 `2N = 42` 个配对题位） |
| `test.jsonl` SHA256 | `fbf7be3823cf1281fafa0a8258d892539272bb0f2d51adacfe554d5dd7816f01` |
| 离线校验结论 | 除 1 题因同一手册两处内容相同而提示命中两节外，全部通过；答案无歧义，作为已知例外保留 |
| 正式读题入口 | 验证通过 |
| 存放与隔离 | 题集保存在仓库外由负责人保管；Codex、Neon、Deep 未打开且不得打开题集、审核记录或审题表，仅使用题数和摘要 |
| 非公开题安排 | 70 道非公开题继续封存，2027 年 2 月再决定是否加测 |

---

## 3. 输入 token 上界离线复核、官方模型名与当前费率

### 3.1 输入 token 上界离线复核（零网络、零模型调用、未触碰题集）

按 `evals/formal_guard.py::estimate_input_upper_bound`（严格纯文本消息 JSON 的 UTF-8 字节数 + `WRAPPER_OVERHEAD_TOKENS = 256` 工程估算余量），对封存 E48 公开语料全量（`out/e48/parsed.jsonl`：1973 节、2106 块，单条资料上限 `MAX_SOURCE_CHARS = 1700` 字）及四份静态提示词做离线最坏情形复算，并对照 E48 270 次真实 `deepseek-flash` 调用流水（`out/e48/{sealed,continuation,continuation2}/ledger`）：

- **E48 公开语料特征**：单条最重 1700 字合节仅 `2015` UTF-8 字节（最大字节/字符比 `1.1839`，语料以法/英语为主），最长出处路径 `432` UTF-8 字节；四份静态提示 UTF-8 字节分别为 `REWRITE_PROMPT = 929 B`（+全 20 条术语表 `1275 B`）、`SYSTEM = 1652 B`、`SYSTEM_V1 = 3019 B`、`SYSTEM_V1_SHORT = 2362 B`。

| 请求阶段 | 离线构造条件（均取 E48 最重合节与超长中文问句） | UTF-8 字节数 | 保守上界（`+256`） |
|---|---|---:|---:|
| C 改写（`query_rewrite`） | 全部 20 条术语表 + 502 字中文问句（1506 B） | `3,762` | `4,018` |
| A 首答（`answer_initial`） | 6 条最重合节 + `SYSTEM` + 302 字中文问句 | `16,758` | `17,014` |
| C 首答（`answer_initial`） | 6 条最重合节 + `SYSTEM_V1` + 302 字中文问句 | `18,141` | `18,397` |
| C 补检再答（`supplement_answer`） | 10 条最重合节 + `SYSTEM_V1_SHORT` + 302 字中文问句 | `26,537` | `26,793` |
| C 定向重写（`targeted_rewrite`） | 10 条最重合节 + `SYSTEM_V1` + 常规草稿（≤1000 B）+ 10 条问题 | `~30,350` | `~30,606` |
| C 极端定向重写（超长草稿压力） | 10 条最重合节 + `SYSTEM_V1` + 3600 B 历史草稿 + 10 条问题 | `32,949` | `33,205` |

- **E48 真实 API 实测对照（270 次调用）**：`prompt_tokens` 最小 `301`、中位 `1,540`、P95 `2,714`、**最大 `4,156`**；`completion_tokens` 最小 `28`、中位 `271`、P95 `1,069`、最大 `3,000`。
- **核定结论**：在字节级 BPE 分词器下，UTF-8 字节数本身即纯文本正文 token 数的严格数学上界（实际法/英/中平均约 `0.25–0.5 token/byte`），已为 `256` 估算封装余量留出数千至上万 token 的保守裕度。核准 **`approved_input_upper_bound = 32768`**（为 E48 实测最大输入 `4,156` 的 `7.88` 倍），可安全覆盖全部正常 A/C 阶段；若极端异常消息导致 `est_input_upper > 32768`，保护器在发前零外发拦截，返回后另以真实 `prompt_tokens <= 32768` 二次校验止损。

### 3.2 官方模型名与当前费率（2027-01-01 核对）

核对 DeepSeek 官方定价文档（`https://api-docs.deepseek.com/zh-cn/quick_start/pricing`）：

- **官方调用模型名**：`deepseek-flash`（官方文档显示底层模型已更新为 `DeepSeek-V4.1-Flash-1214`，API 调用参数名保持 `deepseek-flash`；返回名仍为 `deepseek-flash`，具体构建号未返回时按方案记为未知；E48 于 2026-12-25 运行时该版本已上线）。
- **官方人民币费率（元 / 百万 token）**：
  - **空闲时段**（北京时间非高峰时段、周末及中国法定节假日全天）：输入缓存命中 **`0.02`**、输入缓存未命中 **`1.00`**、输出 **`4.00`**（与仓库 `evals/pricing.json` 及原方案一致）。
  - **高峰时段**（北京时间周一至周五 9:00–12:00、14:00–18:00，不含法定节假日）：缓存命中 `0.04`、未命中 `2.00`、输出 `8.00`。
- **窗口保护**：`FormalRequestGuard` 硬性限定仅在北京时间 **`19:00` 至次日 `08:00` 前**发送，全部请求均落在空闲时段。

---

## 4. 21 题重新报价（上限 ≤ 84 次、≤ 0.60 元）

按 `N = 21`、空闲时段费率（`miss=1.0`、`hit=0.02`、`output=4.0` 元/百万 token）与 `approved_input_upper_bound = 32768` 精确复算：

- **单次发前预留额**：改写（`max_tokens=600`）`0.035168` 元；首答/补检/重写（`3000`）`0.044768` 元；截断重试（`4500`）`0.050768` 元。

| 估算口径 | 请求次数 | 费用（元） | 说明 |
|---|---:|---:|---|
| 预计费用（按 E48 62 题含缓存命中线性折算） | 约 `71` 次（A `21.3` / C `49.5`） | **`0.181`** | 精确 `0.181000` 元；预计有效路径总耗时约 `191` 秒（约 `3.2` 分钟） |
| 预计费用（按 E48 62 题同量零命中线性折算） | 约 `71` 次 | **`0.210`** | 精确 `0.210104` 元（不含缓存折扣） |
| 满额压力情景（84 次，E48 实测零命中单次均值） | `84` 次 | **`0.251`** | `0.00298224 × 84 = 0.250508` 元 |
| 满额压力情景（84 次：21 改写 + 63 生成，`pricing.json` 均值零命中） | `84` 次 | **`0.345`** | 精确 `0.345324` 元 |
| 理论无上限极端（84 次全部打满 E48 最大输入 `4156` + 最大输出 `600`/`3000`，零命中） | `84` 次 | `1.156` | `1.155504` 元；**不会实际发生**，会被程序金额上限提前熔断 |
| **硬保护下的最坏可发生费用（受 `max_cost_rmb` 逐次预留封顶）** | **≤ `84` 次** | **≤ `0.50`** | 每次发送前强制 `已结算 + 未结预留 + 本次预留 <= 0.50`，含未知用量断连预留 |

- **已获批限额（2027-01-01 负责人批准，仅限本轮）**：
  - **总请求上限**：**`84` 次**（`4 × 21`，A/C 共用，含全部改写、首答、补检、重写与格式重试）。
  - **总金额上限**：**`0.50` 元**（低于原规划上限 `0.60` 元；即使保留末次 `4500` token 截断重试预留 `0.050768` 元，仍可容纳 `0.449232` 元已结算费用，相对 84 次压力情景 `0.345324` 元留有 `0.1039` 元缓冲，避免尾题误触发预留停机）。
  - **续跑约束**：遇到异常、超窗或超限即停止，不自动重试整轮、不清空目录、不自动续跑；如需续跑须另行批准。

---

## 5. 执行前五项核对与盲评视图确认

### 5.1 五项前置条件核对（2027-01-01）

| 核对项 | 当前状态 | 核验值 / 要求 |
|---|---|---|
| 1. 执行提交 | **代码已就绪（负责人提交本次批准文档后锁定 40 位 SHA）** | 当前基线 `0435031c1a3e5ccfb6ea51fe084c0f7e87e44c42` 与已验收基线 `e9a060137bb948dfd904cd5bb9913a1b4e2d5931` 之间 `app/`、`evals/`、`metadata/`、`pyproject.toml` **零差异**；`code_tree_sha256 = 1b9105a23cf56cbb0d5bd4ac96535eda6b9bb9afe250c73184468114f763c90f`；四份静态提示 SHA256 与方案原文一致。负责人提交本次全部批准记录后，**从该核准提交检出干净副本**并强制加载干净副本代码（不因复用虚拟环境而加载主仓库代码） |
| 2. 索引 v2 摘要 | **已核验就绪** | `single_turn_index_v2`（`BAAI/bge-m3`，`include_private=false`）：`4604aade2d016f94b0e277772b4cede5f30175baf61e2b39e95565aa509d02cb`；封存快照 `out/e48/public.dump` SHA256 `a4b36203b8a3e9cef7f9befef223c3559a5b3f0dd0b4a98cd866fa85ffa673e1` 复核未变；仅恢复至一次性新容器与新卷，不启动 E48 原容器、不碰主库 |
| 3. BGE-M3 权重 | **已核验就绪（零下载）** | 本机缓存主引用 `5617a9f61b028005a4858fdac845db406aefb181` 的 `pytorch_model.bin`（`2,271,145,830` B）SHA256 为 `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`，与 `out/e48/weights.sha` 一致 |
| 4. 运行目录 | **提交后由准备脚本在仓库外创建** | 须为负责人本机仓库外隔离空目录（禁止位于 `evals/results/` 或可提交目录），且与授权 `run_dir` 绝对路径一致；本机注册目录 `out/.formal_auth_registry/` 当前无记录 |
| 5. 授权文件 | **提交后由准备脚本在仓库外自动生成** | 按 2027-01-01 已批准参数与核准提交 40 位 SHA 自动生成于仓库外目录；绝不包含 API 密钥 |

### 5.2 盲评视图隐藏项确认

已复核 `evals/blind_eval.py` 源码并在离线合成运行目录实测导出 `blind_pack/`，确认**盲评视图完全不显示路径、耗时、费用和题目运行顺序**：

- `blind_pack/` 目录严格白名单，仅含 `blind_index.json`、`blind_items/B-XXX.json`、`review_sheet.jsonl`。
- 单份作答仅保留 `blind_id`、`question`、`as_of`、`found`、`answer`、`sources`（白名单字段：`n`、`citation`、`doc_id`、`source_url`、`validity`、`version`、`version_note`、`text`）与 `rubric`。
- 明确剔除并经 `scan_blind_pack_for_leaks` 自动扫描禁止的字段包含：`path`、`slot_id`、`engine`、`retrieval_mode`、`timing`、`latency`、`cost`、`cost_rmb`、`usage*`、`order_index`、`schedule`、`execution_seed`、`blind_seed`。
- 编号 `B-001..B-042` 使用独立于执行顺序的随机种子（强制 `blind_seed != execution_seed`）全量打乱生成，不保留题目运行顺序或 A/C 先后顺序。
- **操作提醒**：交付 Claude 初评时，负责人**只提供 `blind_dir/blind_pack/`**，绝不提供 `blind_dir/sealed/mapping.json` 或 `run_dir/`。

---

## 6. 授权文件模板与负责人逐步执行清单

### 6.1 授权 JSON 模板（获批后由负责人保存在仓库外，如 `~/cpa-formal-202701/auth.json`）

```json
{
  "authorization_id": "FORMAL-PUBLIC-202701-01",
  "approved_by": "project-owner",
  "approved_at": "待填-例如-2027-01-01T23:30:00+08:00",
  "scope": "formal_single_turn_public_only",
  "include_private": false,
  "expected_commit": "待填-核准提交的完整40位SHA",
  "dataset_sha256": "fbf7be3823cf1281fafa0a8258d892539272bb0f2d51adacfe554d5dd7816f01",
  "expected_n_items": 21,
  "index_digest_v2": "4604aade2d016f94b0e277772b4cede5f30175baf61e2b39e95565aa509d02cb",
  "embedding_model": "BAAI/bge-m3",
  "provider": "deepseek",
  "host": "api.deepseek.com",
  "model": "deepseek-flash",
  "thinking": "default",
  "prompt_sha256": {
    "SYSTEM": "86c3b5950c5691e6eaa7561ecb3b6c6e8aaf1c9883a46c70d04d3a0cc38b2b49",
    "SYSTEM_V1": "41494af14b9b04f8f92f68d31b809aaa9114e7160ec85d34fde7e6475a5284b2",
    "SYSTEM_V1_SHORT": "6a0c0d0164da5a24395ddb25ee0147d4492c0dd32c00ad6afc13675a9f135b94",
    "REWRITE_PROMPT": "0fccef2611a7cb449e99ee74c3dd852a989c7ffbd89d2a59b079c1f69724e980"
  },
  "pricing_per_million": { "miss": "1.0", "hit": "0.02", "output": "4.0" },
  "approved_input_upper_bound": 32768,
  "time_window_beijing": { "start_hour": 19, "end_hour": 8 },
  "max_calls": 84,
  "max_cost_rmb": "0.50",
  "execution_seed": 20270101,
  "run_dir": "待填-负责人本机仓库外空目录绝对路径"
}
```

### 6.2 负责人逐步执行清单（提交后由仓库外两段本地脚本封装，步骤 6 由负责人本人启动）

1. **提交全部批准文档**：负责人一次性提交本次更新的 `TASKS.md`、`docs/release-signoff.md` 与 `docs/formal-evaluation-amendment-01.md`，锁定核准提交的完整 40 位 SHA（`APPROVED_COMMIT`）。
2. **检出干净执行副本（脚本一）**：在仓库外从 `APPROVED_COMMIT` 建立干净副本，确保副本内无未提交改动、无 `evals/test.jsonl`、无私有配置；执行时强制校验实际加载的 `app/`、`evals/` 模块文件路径位于该干净副本目录内，不因复用虚拟环境而加载主仓库代码。
3. **恢复一次性临时公开库（脚本一，不动主库与 E48 原容器）**：使用本机已有 `pgvector/pgvector:pg16` 镜像（`--pull=never`，禁止拉取）创建全新命名容器与全新卷（仅绑定 `127.0.0.1` 随机空闲端口，避开 `5433`），从 `out/e48/public.dump` 副本恢复至空库；**严禁启动 E48 原容器 `campus-e48-3bf274a`、挂载原卷或触碰主数据库**；随后以只读会话运行 `PGOPTIONS="-c default_transaction_read_only=on" INCLUDE_PRIVATE=false python -m app.agent.single_turn digest --model BAAI/bge-m3` 核对完整 64 位摘要为 `4604aade2d016f94b0e277772b4cede5f30175baf61e2b39e95565aa509d02cb`。
4. **核对摘要并生成授权文件（脚本一）**：核对仓库外冻结题集 `test.jsonl` 字节 SHA256 为 `fbf7be3823cf1281fafa0a8258d892539272bb0f2d51adacfe554d5dd7816f01`（不打印题目内容），创建空运行目录并按 6.1 自动生成仓库外 `auth.json`（无需手工填写，不含 API 密钥）。
5. **零外发预检（脚本一）**：在不注入任何模型 API 密钥、`INCLUDE_PRIVATE=false`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`LANGSMITH_TRACING=false`、`LANGCHAIN_TRACING_V2=false` 下执行 `evals.formal_eval preflight`，确认 `llm_requests_sent: 0`、`n_items: 21`、`n_slots: 42`、`verified_index_digest` 全 64 位一致。
6. **受保护正式执行（脚本二，由负责人本人于北京时间 19:00 至次日 08:00 前启动）**：仅在内存中从现有 `.env` 读取 `DEEPSEEK_API_KEY`（不打印、不写入日志/脚本/授权文件，并置空 `QWEN_API_KEY`），复核配置与代码加载路径后执行 `evals.formal_eval run --execute`。遇到异常、超出时间或费用即停止，不自动重试整轮、不清空目录、不自动续跑；续跑须另行批准。
7. **自动导出盲评包与隔离盲评（脚本二完成后 + 人工流程）**：运行完整完成后自动执行 `evals.blind_eval export` 并将 `blind_pack/` 单独复制到交付文件夹（仅终端汇报数量、费用与是否异常，不输出逐题内容）。**仅将 `blind_pack/` 交给 Claude 在隐藏路径条件下初评**；负责人裁决疑问项后导入评分并执行 `validate` 与 `lock`；执行 `sample-audit` 随机抽取 10 份，由负责人隐藏初判独立复核（`grade-audit` / `import-audit`）并对分歧登记 `record-revision`；全部完成后执行 `lock-final --owner-confirm`。
8. **揭晓、对账与清理本次临时资源**：负责人执行 `reveal --run-dir ... --blind-dir ... --items ... --owner-confirm`；核对供应商后台账单并补记实付；仅将脱敏汇总 `codex_summary/sanitized_summary.{json,md}` 交 Codex 复算，并在最终报告中按本修订说明 01 更正程序自动生成的披露字段；最后**只清理本次新建的临时数据库容器与临时卷**（保留 E48 封存资产与主库不动，不切换网页默认配置）。
