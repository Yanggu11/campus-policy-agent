# T16 单轮接入离线验收说明（含首审与二审返修、离线联调）

基线提交：`4bec826`（首版实现 `7e44fe4`，二审基线 `3cc1245` / 首审返修提交 `4bec826`，本轮在工作区增量完成二审返修与发布前离线联调；未修改 `TASKS.md`、决策文档、正式签署清单、定价、提示词或历史实验报告，未修改 `out/t16-review/` 审查证据）。
本次全部验证均为**离线、无真实密钥、零真实模型外发、费用 0 元**，仅使用合成题、确定性模拟向量、模拟 HTTP 响应、一次性临时 PostgreSQL 16 + pgvector 容器与本机已安装的 Google Chrome 159（启用本地回环代理隔离，禁止外发）。

> **真实环境未验证声明**：本报告中的所有摘要、调用次数、浏览器交互与一致性均在合成公开库与模拟替身（模拟向量 + 模拟 HTTP 响应）上测得，**不代表已验证真实 E48 独立公开索引、真实 BGE-M3 权重或真实 DeepSeek 官方接口**。正式发布前的真实索引摘要、模型返回版本、费用硬上限方案、正式预算与网页默认切换仍待负责人单独确认。

## 一、实现与边界摘要

| 模块 | 关键文件 | 实现要点 |
|---|---|---|
| 共用单轮配置与执行 | [single_turn.py](../app/agent/single_turn.py)、[run.py](../app/agent/run.py)、[config.py](../app/config.py)、[llm.py](../app/llm.py)、[rewrite.py](../app/retrieval/rewrite.py) | 定义 `SingleTurnConfig`、`direct_single_turn_config`、`graph_single_turn_config`、`validate_formal_profile(..., require_index_digest=..., check_keys=...)`、`has_direct_vectors`、`compute_index_digest`（`single_turn_index_v2`，覆盖 `document_family`、`document_version`、`version_supersedes`、`section`、`chunk`、`embedding` 六张表）、`verify_index_digest`、`answer_direct`、只读 CLI `python -m app.agent.single_turn digest`，以及线程安全上下文管理器 `llm.bypass_cache()` 与 `rewrite.bypass_rewrite_cache()`。A（`engine=direct`）原问只编码一次，`vector_search(36)` → `fetch_hits`（公开权限与校区过滤）→ 原序取前 6 → `generate(SYSTEM, sufficiency=False, max_format_retries=1)`，旁路 `pipeline.retrieve`、BM25、表格分支、RRF、去重与 graph。 |
| 同步、流式与多轮接口 | [main.py](../app/main.py)、[docker-compose.yml](../docker-compose.yml) | `/ask` 与 `/ask/stream` 共用 `_resolve_single_turn_branch` 和 `_execute_single_turn`，在 `get_index()` 之前分流 `direct`。`SINGLE_TURN_STRICT_PROFILE=true` 时对 `direct` 与显式 `graph` 均强制校验正式模型与非空公开索引摘要，不符返回 HTTP 400；缺公开向量、向量模型不符或索引摘要不符在 `/ask` 返回 HTTP 503、在 `/ask/stream` 推送脱敏 `DirectUnavailableError` 事件，不回退 BM25 或 `graph`。显式 `engine=graph` 通过 `bypass_rewrite_cache()` 绕过进程改写缓存（不清空全局缓存），与正式评测 C 一致。`/chat` 固定 `engine="graph"` 与原有设置，响应带 `Cache-Control: no-store`，与单轮完全隔离。`docker-compose.yml` 最小透传 `SINGLE_TURN_INDEX_DIGEST`（默认 `""`）与 `SINGLE_TURN_STRICT_PROFILE`（默认 `false`）。 |
| 三语网页与流式安全 | [index.html](../app/static/index.html) | 单轮下拉新增 `A · 纯向量直答 (direct)`，**暂保持现有初始默认（`""` -> 后端 `graph`）不变**；预留单行常量 `SINGLE_TURN_DEFAULT_ENGINE` 供批准后最小切换。三语（中/EN/FR）更新下拉标签、缺省基准日提示、实际路径与生效日期展示；`direct` 仅展示检索与直接生成 2 步轨迹；旧记录缺 `engine` 时标「历史默认」，不冒充 A。流式回退仅在 HTTP 404/405/501（确认未执行）或发请求前确认浏览器不支持流式时回退 `/ask`；HTTP 200 空流、断流、取消、`event:error`、400/503、网络错误均阻止自动重复提交。 |
| 正式评测、复核与记账 | [run_answer.py](../evals/run_answer.py)、[runopts.py](../evals/runopts.py)、[cost.py](../evals/cost.py) | `--single-turn {A,C}` 自动强制正式配置、非空公开索引摘要与可用密钥校验，记录 `verified_index_digest` 与 `index_digest_format="single_turn_index_v2"`。未传 `--single-turn` 的默认引擎、显式旧引擎（`graph`/`legacy`/`agent`）及 `--judge-only` 附带 `--strict-profile` 或 `--index-digest` 时，在读题、读缓存和发请求前明确拒绝并提示正确入口，普通开发命令保持兼容。`runopts.applied(args)` 在 `finally` 恢复 `settings.llm_preset` 与 `common.REWRITE_PROFILE`。批次内任一题目生成失败时 `latency_valid=False`、`latency_mode="generation_incomplete"` 并清空全部批次延迟分位数（保留逐题原始耗时/错误/调用/用量）；正常无证据拒答与格式重试成功不计失败。`cost.audit_usage_entries` 与 `cost.format_audit` 对真实调用逐条核查返回模型不一致、返回名缺失与用量未知，输出逐题与批次待核状态（`audit_status="needs_review" | "ok"`），不擅自判答案错误或认可别名。 |

## 二、首审与二审反例修复前后对照

### 2.1 首审五组问题（均已复验通过）

| 组别 | 首版问题 | 修复方案 | 验证结果 |
|---|---|---|---|
| **首审 1（P0）正式模型与索引校验** | `--single-turn A/C` 配合 `--llm dev` 或继承 `LLM_PRESET=dev` 会构造千问请求；`--strict-profile` 缺索引摘要仍继续生成 | `--single-turn A/C` 自动强制 `strict_profile=True` 且 `require_index_digest=True`；Web 严格模式同步校验 | Codex 独立用例 `test_codex_v2.py` 13/13 与 `test_review_group1_*` 全部拦截，0 次模型调用 |
| **首审 2（P0）索引摘要与 Compose 透传** | 摘要漏掉页码、标题、路径、版本、正文与取代关系；`docker-compose.yml` 未透传两项环境变量 | 升级为 `single_turn_index_v2` 完整覆盖六张表（`document_family`、`document_version`、`version_supersedes`、`section`、`chunk`、`embedding`）；提供只读 `digest` CLI 与 Compose 最小透传 | 临时 PostgreSQL 上 10 项字段变异 + Codex 12 项变异均改变公开摘要、私有修改不影响公开摘要；Compose 配置解析透传通过 |
| **首审 3（P0）正式 C 静默降级与改写虚报** | 缺公开向量退化 BM25；仅有私有向量误判可用；无密钥 0 次改写仍写 `live_rewrite_used=true` | 统一 `has_direct_vectors` 按权限过滤；正式 C 与严格 Web 路径改写前校验公开向量、向量模型与摘要；按真实结果记录 `live_rewrite_used`/`live_rewrite_status` | `test_review_group3_*` 与 Codex `test_no_vectors_C`、`test_no_live_rewrite_no_success_label` 通过，0 降级、0 虚报 |
| **首审 4（P0）热改写缓存入口一致** | 同进程预热 `_LLM_VARIANTS_CACHE` 后，显式 `engine=graph` 的 `/ask`、`/ask/stream` 使用旧改写 | 新增线程安全 `bypass_rewrite_cache()`，显式 `engine=graph` 绕过本地改写缓存且不清空全局缓存 | `test_review_group4_*` 与 Codex `test_codex_sequence.py` 3/3 通过，连续同问不清缓存三入口请求 SHA256 一致 |
| **首审 5（P1）全局配置恢复** | 参数冲突或异常退出后 `settings.llm_preset` 永久漂移 | `runopts.applied(args)` 在 `finally` 恢复 `settings.llm_preset` 与 `common.REWRITE_PROFILE` | `test_review_group5_*` 与 Codex `test_no_global_drift`、`test_restore` 全部通过 |

### 2.2 二审五项失败反例修复前后对照

独立反例位于只读参考目录 `out/t16-review/second.8Uqh3SKo/`（未修改原件），在新隔离副本（禁外发、`DEEPSEEK_API_KEY=""`、`QWEN_API_KEY=""`）复跑全部 35 项用例（`test_codex_v2.py` 13 项 + `test_codex_sequence.py` 3 项 + `test_codex_next.py` 19 项）：

| 反例编号 | 修复前现象（30/35 通过，5 项失败） | 修复方案 | 修复后结果（35/35 通过，0 失败） |
|---|---|---|---|
| `test_old_flags[flags0]` (`--engine graph --no-judge --llm dev --strict-profile`) | 静默忽略 `--strict-profile`，仍发出 2 次千问请求 | 在 `_run_main` 读题、读缓存与发请求前拒绝非 `--single-turn`/非 `direct` 及 `--judge-only` 携带 `--strict-profile`/`--index-digest`，并提示正确入口 | 立即 `SystemExit`，0 次读题/读缓存/模型请求，全局 `llm_preset` 恢复（`test_r2_group2_*`） |
| `test_old_flags[flags1]` (`--engine graph --no-judge --llm dev --index-digest bogus`) | 静默忽略 `--index-digest bogus`，仍发出 2 次千问请求 | 同上；并覆盖默认引擎、显式 `graph`/`legacy`/`agent` 与 `--judge-only` | 立即 `SystemExit`，0 次请求；普通开发命令（不带严格参数）仍保持原兼容行为 |
| `test_bad_result[A-nokey]`（正式 A 缺密钥） | 0 次请求、生成报错 1，却写入 `latency_valid=true`、`latency_p50=0.0` | 正式 `strict_profile=True` 在生成前通过 `validate_formal_profile(..., check_keys=True)` 明确拒绝缺密钥；同时 `summarize_generation_only` 对任何 `n_generation_errors > 0` 标 `latency_valid=False`、`latency_mode="generation_incomplete"` 并清空全部批次延迟统计 | 正式 A/C 缺密钥在生成前即停（0 请求、不落盘）；非严格缺密钥落盘时 `latency_valid=False` 且 4 项延迟统计均为 `None` |
| `test_bad_result[A-timeout]`（正式 A 生成超时） | 1 次超时、`n_generation_errors=1`，却写入 `latency_valid=true`、`latency_p50=0.0` | `summarize_generation_only` 与 `judge_and_score` 遇任何生成失败（全败或混批部分失败）均置 `latency_valid=False`、`latency_mode="generation_incomplete"`，4 项延迟指标置 `None`，保留逐题 `rows.*.latency`/`error`/`llm_calls`/`usage_*` | `latency_valid=False`、`latency_p50/p95/mean/no_rewrite_p95` 全为 `None`；`audit_status="needs_review"`，终端与 JSON 一致 |
| `test_bad_result[C-timeout]`（正式 C 改写成功、生成超时） | 2 次请求、`n_generation_errors=1`，却写入 `latency_valid=true`、`latency_p50=0.001` | 同上；同时区分改写回退（`rewrite_incomplete`）、正常无证据拒答（有效延迟）、格式重试成功（有效延迟）与格式重试最终失败（`generation_incomplete`） | `latency_valid=False`、4 项延迟统计均为 `None`，逐题 `rewrite`/`retrieve`/`generate` 耗时与两笔用量完整保留 |

## 三、模型返回核查、费用复算与合成预算停止演练

### 3.1 机械核查规则（`evals/cost.py::audit_usage_entries`）

- 仅核查真实发出请求（跳过本地缓存命中），**不擅自将回答判错，也不擅自认可别名**：
  - `model_mismatch`：接口返回 `model` 非空且与 `request_model` 不完全一致（包括 `unexpected-model` 与同族别名 `deepseek-v4-flash`）。
  - `missing_served_model`：接口未返回 `model`（`None` 或空串，如超时、断连或非标准返回）。
  - `unknown_usage`：缺少可用于计费的明确 `prompt`/`completion` 用量或供应商不在定价表中（与显式返回 `prompt=0, completion=0` 的 `zero_usage_calls` 严格区分）。
- 逐题写入 `rows.<id>.audit`，批次写入 `summary.audit_status`（`ok` / `needs_review`）与 `summary.model_usage_audit`，终端打印 `cost.format_audit(...)` 与结果文件一致。

### 3.2 独立费用复算与覆盖场景（`test_r2_group3_model_return_audit_and_independent_cost_recalculation`）

- 覆盖全部调用链路：改写、首答、V1 补检再答、格式重试（坏 JSON 返回用量后重试成功）、超时、中途 `ConnectError`、异名模型、同族别名、缺失返回名、缺失 `usage`、显式零用量。
- 按 `evals/pricing.json`（DeepSeek Flash offpeak：未命中输入 1.0、缓存命中输入 0.02、输出 4.0 元/百万 token）逐条独立复算：
  - 模拟 C 流水（改写 2 次已知 + 生成 3 次已知 + 生成 1 次 `ConnectError` 未知）：独立复算 `rewrite=0.0008`、`answer=0.0057`、`total=0.0065` 元，与 `cost.report` 在 `calls=6`、`known_usage_calls=5`、`unknown_usage_calls=1`、`failed=2`、`known_cost=0.0065`、`cost_complete=False` 上完全一致；`model_usage_audit` 同步检出 `c_supp` 的 1 次异名模型与 `c_err` 的 1 次返回名缺失 + 用量未知。

### 3.3 合成预算停止演练与生产能力差距（`test_r2_group3_synthetic_budget_stop_drill_and_completed_preservation`）

> **测试演练与正式生产能力的明确边界**：下方预算守卫 `run_drill` 仅存在于测试文件 [test_single_turn.py](../tests/test_single_turn.py) 内，用于在模拟 HTTP 发送边界演练停发与记录保留逻辑；**正式生产评测脚本 [run_answer.py](../evals/run_answer.py) 尚未实施运行期硬上限、未知用量熔断或增量断点续跑**。

- **测试内按请求演练（每次实际模拟发送前检查）**：守卫位于模拟 `llm.httpx.post` 发送边界，独立统计实际发出的模拟请求数（`actual_sent`），覆盖跨题序列、**同题格式重试**与 **C 改写后生成**全部调用：
  1. **同题格式重试三项反例（Codex 三审）**：首次返回坏 JSON 触发同题重试时，分别在 `max_calls=1`（请求数上限）、`max_cost=0.0015 / reserve=0.0015`（金额预留上限，首调实花 `0.0014`）与首调缺 `usage`（`stop_on_unknown=True`）下，均在发出第 2 次重试前阻断（`sent == actual_sent == 1`），未完成题 `b1` 不记入 `completed` 或增量 JSONL，其已发请求与 `stop_reason` 保留在 `stopped_item`。
  2. **额度充足正例与前序保留**：`max_calls=3 / max_cost=0.0045` 时，`b1` 坏 JSON 后允许按原策略完成第 2 次格式重试并落盘；`b2` 首调坏 JSON 后重试触及 `3/3` 被阻断，`b1` 已完成记录完整保留、`b2` 不计入完成。
  3. **C 跨阶段演练（改写 → 生成）**：分别验证 `max_calls=1`、`max_cost=0.0015 / reserve=0.0015` 与改写缺 `usage` 均在改写完成后阻断生成调用（`sent == actual_sent == 1`、`b1` 不计入完成）；额度充足（`max_calls=3 / max_cost=0.0050`）时 `b1` 改写 + 生成完成落盘，`b2` 改写后生成被阻断且 `b1` 保留。
  4. **跨题基础演练**：`max_calls=2`、`max_cost=0.0030 / reserve=0.0015` 及 `b2` 正常作答但缺 `usage` 均完成前 2 题并落盘，随后停发、`b3`/`b4` 零外发。
- **现有正式评测 `evals/run_answer.py` 差距分析**：
  1. `--budget` 仅是运行前的历史均值估价提示，且 `--yes` 会直接绕过，**不构成运行期硬上限**。
  2. 现有脚本仅在整批结束后通过 `reserved.write_text` 一次性写盘，**中途异常或硬停止会丢失已完成题目的结果**。
  3. 当前没有调用级未知用量计数熔断与显式断点续跑账本。
- **正式评测最小实施方案（待负责人另签，本轮未改动生产代码与调度）**：
  1. 在 `evals/` 评测层增加独立账本守卫（每次实际 HTTP 发送前检查 `calls_used + 1 <= max_calls`、`known_cost + unknown_reserved + single_call_reserve <= max_cost` 及未知用量熔断，触发即抛停止异常，不发下一次请求）。
  2. 每题完成后追加写入增量 JSONL 账本（含题号、原始响应、用量与 SHA256），未完成题单记中断记录与停止原因，汇总阶段由账本生成最终报告。
  3. 仅在负责人确认续跑时通过显式 `--resume-ledger <path>` 跳过已完成题号，不自动后台续跑。

## 四、临时 PostgreSQL 联调、并发隔离与 Compose 示例

### 4.1 三入口一致性与并发隔离（一次性 PostgreSQL 16 + pgvector）

测试环境：一次性容器 `pgvector/pgvector:pg16`（绑定 `127.0.0.1:55434`，独立临时库，未接触主库 `5433`），11 份合成公开文档（含表格、Lens/Lille 校区与 2025-26/2026-27 两版同族）+ 1 份余弦相似度 `1.0` 的非公开陷阱文档 `priv-99`（含金丝雀标记 `PRIVATE_CANARY_T16_DO_NOT_LEAK`）。

- **错库零请求矩阵**（`test_r2_group4_temp_db_wrong_index_source_model_visibility_zero_calls`）：固定基线 `single_turn_index_v2` 摘要后，分别变异 chunk 正文、embedding 向量、`document_version.source_url`、`document_family.title`、向量模型名（`sentence-transformers/wrong-model`）、开启 `include_private=True` 与删除全部公开向量仅留 `priv-99` 向量，验证严格模式下 `/ask`、`/ask/stream` 与正式 CLI `--single-turn A/C` 均在首次模型请求前拒绝，**模拟外发请求 = 0**。
- **连续热缓存与交叉矩阵**（`test_r2_group4_temp_db_continuous_warm_cache_cross_matrix_and_concurrency`）：预热 `_LLM_VARIANTS_CACHE` 为旧改写 `stale cached rewrite`，不清理缓存连续执行 A/C 三入口（交叉显式日期 `2025-10-01` vs 缺省 `2026-12-11`、Lens 校区过滤与公开权限过滤），三入口改写与首答请求体 SHA256 逐字节一致、有序证据与引用一致、零私有泄露，且旧改写缓存保持原样。
- **多连接并发隔离**：使用每次独立连接（`psycopg.connect`）+ `ThreadPoolExecutor` 并发执行 5 类请求（`/ask?engine=direct`、`/ask/stream?engine=graph&as_of=2025-10-01`、Lens 校区 `direct`、未传 `engine` 旧客户端、多轮 `POST /chat`），确认 `ContextVar`（`collect`/`bypass_cache`/`bypass_rewrite_cache`）与全局 `settings` 零串扰：显式 `graph` 使用现场新改写，旧客户端仍复用进程改写缓存，`/chat` 返回 `Cache-Control: no-store` 且固定 `graph`。

### 4.2 离线 Compose 配置解析示例（未启动项目栈、未连主库）

```bash
# 1) 默认配置（保持原行为不变，仅只读解析）
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$HOME" POSTGRES_PASSWORD=ci DOCS_HOST_DIR=/tmp/fake-docs \
  docker compose --env-file /dev/null config --format json

# 2) 直接通过标准输入（-f -）覆盖 api.environment.DATABASE_URL 指向独立公开库并开启严格单轮校验（不依赖仓库外 override 文件）
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$HOME" POSTGRES_PASSWORD=ci DOCS_HOST_DIR=/tmp/fake-docs \
  SINGLE_TURN_INDEX_DIGEST=abcdef123456 SINGLE_TURN_STRICT_PROFILE=true \
  docker compose --env-file /dev/null -f docker-compose.yml -f - config --format json <<'YAML'
services:
  api:
    environment:
      DATABASE_URL: postgresql://postgres:ci@public-e48-db:5432/public_e48
YAML
```

实测输出已记录于 `out/t16-r3-evidence/compose-config-r4.log`（及二审记录 `compose-config.log`）：
- 默认：`INCLUDE_PRIVATE='false'`、`VERSION_RULES='false'`、`AGENT_ENGINE='graph'`、`SINGLE_TURN_INDEX_DIGEST=''`、`SINGLE_TURN_STRICT_PROFILE='false'`、`DATABASE_URL='postgresql://campus:ci@db:5432/campus'`。
- 标准输入覆盖：`SINGLE_TURN_INDEX_DIGEST='abcdef123456'`、`SINGLE_TURN_STRICT_PROFILE='true'`、`DATABASE_URL='postgresql://postgres:ci@public-e48-db:5432/public_e48'`，其余默认不变。

## 五、真实浏览器离线交互验收（Google Chrome 159）

环境：本机已安装的 **Google Chrome 159.0.8154.113**（`--headless=new`，`--proxy-server=http://127.0.0.1:1 --proxy-bypass-list=127.0.0.1;localhost` 阻断一切非回环外发），通过 Node v26 原生 CDP WebSocket（零新依赖安装）访问仅监听 `127.0.0.1:18765` 的离线合成 FastAPI 服务（后端连接临时公开库 `campus_browser_r3` + 模拟向量 + 模拟 HTTP 响应 + `sys.addaudithook` 禁止非回环连接）。脱敏截图、完整操作记录与服务端请求计数位于 Git 忽略目录 `out/t16-r3-evidence/`。

| 验收项 | 真实浏览器实测结果 | 证据文件 |
|---|---|---|
| 初始默认与中/EN/FR 三语切换 | 初始引擎保持 `""`（`默认 (graph)`）；ZH/EN/FR 实时切换标题、`html[lang]`、下拉标签（`A · 纯向量直答` / `A · Direct Vector` / `A · Vecteur direct`）与状态胶囊均正常 | `01-desktop-zh-default.png`、`browser-evidence.json` |
| 手选 A（`direct`）、URL、2 步轨迹、引用与版本抽屉 | 法语界面手选 `direct` 提交：URL 保留 `?q=...&engine=direct`，显示 `Date effective : 2026-12-11`，轨迹仅 2 步，出处卡片与版本抽屉成功展开，零私有泄露，服务端 `/ask/stream=1`、`/ask=0`、`llm_calls=1` | `02-desktop-fr-direct-a.png` |
| 手选 C（`graph`）、显式日期与反馈落库 | 中文界面手选 `graph` + `as_of=2025-10-01`：显示 `生效基准日：2025-10-01`，点击 `👍` 与 `纠错` 后临时库 `qa_record` 准确持久化 `engine="direct"` 与 `engine="graph"`（`vote=1`、脱敏纠错文本） | `03-desktop-zh-graph-c-feedback.png` |
| 旧历史回放与「历史默认」标签 | 点击历史胶囊切回 `direct` 恢复原参数与 `2026-12-11`；渲染缺 `engine` 的历史记录显示「历史默认」，绝不冒充 A/纯向量 | `browser-evidence.json` |
| 503 错误后手动重试 | 首次 `/ask/stream` 返回 503 时不自动回退 `/ask`（`ask_calls=0`）；点击「重试」按钮原样保留 `engine=direct` 与 `as_of=2025-11-15` 重新请求 `/ask/stream` 并成功 | `browser-evidence.json` |
| 多轮 `/chat` 追问、点击选项恢复与清空隔离 | 切至多轮提交未指定学院的春季开学问句：真实触发规则 T 暂停追问（`0 次模型生成`），`POST /chat` 请求体仅含 `["enable_clarify","message"]`（不带单轮 `engine=direct` 或 `2026-12-11`）；点击 `ENSCL` 恢复并答出 `1 February 2027`；点击清空触发 `DELETE /chat` | `04-desktop-chat-clarify.png`、`05-desktop-chat-resumed.png` |
| 移动端视口（390×844） | `innerWidth=390`、`scrollWidth=390`、`overflow=0px`，无横向溢出 | `06-mobile-direct-a.png` |

### 5.1 真实浏览器 SSE 回退与防重复请求计数矩阵（服务端实测）

| 故障场景 | `/ask/stream` 次数 | `/ask` 次数 | 模拟 LLM 调用次数 | 是否回退 `/ask` | 预期判定 |
|---|---:|---:|---:|---|---|
| HTTP `404`（流式入口不存在） | 1 | 1 | 1 | 是（保留 `engine`/`as_of`） | 通过 |
| HTTP `405`（方法不允许） | 1 | 1 | 1 | 是（保留 `engine`/`as_of`） | 通过 |
| HTTP `501`（未实现） | 1 | 1 | 1 | 是（保留 `engine`/`as_of`） | 通过 |
| HTTP `200` 空流 | 1 | **0** | 0 | **否**（提示流不完整） | 通过 |
| HTTP `200` 半途断流（收到 stage 后断开） | 1 | **0** | 0 | **否**（提示流不完整） | 通过 |
| 用户点击「取消」（`AbortController`） | 1 | **0** | 0 | **否**（提示已取消） | 通过 |
| 浏览器网络断开（CDP `ConnectionReset`） | 0 | **0** | 0 | **否**（提示请求失败） | 通过 |

## 六、离线回归与公开 CI 汇总

| 验证项 | 命令 / 环境 | 结果 | 日志位置（Git 忽略） |
|---|---|---|---|
| Codex 二审独立反例（修复前基线） | 新隔离副本 `/tmp/cpa-r3-before` 运行 `offline.py test_codex_v2.py test_codex_sequence.py test_codex_next.py` | 30 passed, 5 failed | `out/t16-r3-evidence/codex-before.log` |
| Codex 二审独立反例（修复后复跑） | 新隔离副本 `/tmp/cpa-r3-after` 运行同组 35 项 | **35 passed, 0 failed**（0.97s） | `out/t16-r3-evidence/codex-after.log` |
| Codex 三审独立反例（含 `test_codex_third.py` 共 41 项） | 新隔离副本运行 `offline.py test_codex_third.py test_codex_v2.py test_codex_sequence.py test_codex_next.py` | **41 passed, 0 failed**（1.04s；原 3/6 失败反例全部 `sent=1` 通过） | `out/t16-r3-evidence/codex-third-after.log` |
| 单轮全量专项（三审收尾复跑，含按请求预算演练与 C 跨阶段用例） | 临时 PostgreSQL `127.0.0.1:55435` 运行 `pytest tests/test_single_turn.py -v` | **24 passed, 0 failed, 0 skipped**（6.71s） | `out/t16-r3-evidence/tempdb-r4.log` |
| 真实 Google Chrome 159 离线交互验收 | 离线本地服务 `127.0.0.1:18765` + 临时库 `campus_browser_r3` + Chrome CDP（三审未改前后端代码，复用二审已验收结果） | **8/8 项全通过**（含 7 项 SSE 矩阵与 6 张截图） | `out/t16-r3-evidence/browser-run.log`、`browser-evidence.json` |
| 干净公开副本离线 CI | 排除 `.env`/`evals/private`/`raw`/`data`/`out` 的副本 + 临时 PostgreSQL 运行 `python -m scripts.public_ci`（二审基线，三审仅改测试与文档） | **695 passed, 1 skipped, 0 failed**（27.46s） | `out/t16-r3-evidence/public-ci.log` |
| Compose 只读配置解析（默认 + `-f -` 标准输入覆盖） | `docker compose --env-file /dev/null -f docker-compose.yml -f - config --format json` | 默认不变，`-f -` 覆盖解析通过 | `out/t16-r3-evidence/compose-config-r4.log` |

> 公开 CI 唯一跳过项为允许项：`tests/test_s5_eval.py::test_compare_agent_smoke_on_saved_quick_results_flags_incomparable`（本地未保存快速集对照文件）。本轮自建临时容器 `cpa-t16-r4-pg` 与临时副本 `/tmp/cpa-r4-third` 均已清理。

## 七、获取预期索引摘要、最小切换与回滚方案（待负责人批准后执行）

> **严禁现场对未核验的目标库运行摘要命令再拿结果填给自己（自证无效），也严禁将正式公开演示直接连接到主库（端口 `5433`）。**

1. **从已核准的 E48 独立公开索引取得预期摘要**（单独口径 `single_turn_index_v2`，不要与 `docs/release-signoff.md` 中 E48 单独记录的块摘要 `0dd2803b1df9`、向量摘要 `9381d74a2a10` 或快照摘要 `a4b36203b8a3` 混用）：
   ```bash
   DATABASE_URL="postgresql://<独立公开库连接串>" INCLUDE_PRIVATE=false \
     .venv/bin/python -m app.agent.single_turn digest
   ```
   将核对确认后的 `sha256`（至少前 12 位或完整 64 位）与 `format: single_turn_index_v2` 登记到正式签署记录。
2. **正式评测使用该已登记摘要**：
   ```bash
   DATABASE_URL="postgresql://<独立公开库连接串>" INCLUDE_PRIVATE=false \
     .venv/bin/python -m evals.run_answer <split> --single-turn A --index-digest <已登记v2摘要>
   ```
   （C 路径改传 `--single-turn C`；两者自动开启正式模型、提示词、公开向量与密钥强制核验。）
3. **切换网页单轮默认到 A**：仅需将 [index.html](../app/static/index.html) 中 `SINGLE_TURN_DEFAULT_ENGINE` 从 `""` 改为 `"direct"`，在指向独立公开库的 API 环境中设置已登记的 `SINGLE_TURN_INDEX_DIGEST=<v2摘要>` 与 `SINGLE_TURN_STRICT_PROFILE=true`，保持全局 `AGENT_ENGINE=graph`、`VERSION_RULES=false`、`INCLUDE_PRIVATE=false`、`VERIFY_CONDITION_ALIGN=false`、`AGENT_FUNCTION_CALLING=false`。
4. **回滚**：临时止损在网页下拉手动选回 `C · G1 状态图 (graph)`；正式回滚将 `SINGLE_TURN_DEFAULT_ENGINE` 改回 `""` 并移除 `SINGLE_TURN_INDEX_DIGEST` / `SINGLE_TURN_STRICT_PROFILE` 环境变量与独立库 override 后重建 API 容器，不迁库、不刷新向量、不删除历史结果或记录库数据。

## 八、剩余风险与未验证事项

1. **真实环境未验证**：尚未连接真实 E48 独立公开索引计算其真实 `single_turn_index_v2` 摘要，未加载真实 BGE-M3 权重，未向真实 DeepSeek 官方接口发起请求；全部结果基于离线合成公开库与模拟 HTTP/向量替身。
2. **正式评测运行期硬上限与断点续跑待签**：现有 `--budget` 为运行前估价确认且可被 `--yes` 绕过；运行期硬上限、未知用量熔断与增量 JSONL 续跑仅在测试内完成合成演练并提交最小实施方案，待负责人签署后再决定是否合入正式执行脚本。
3. **非严格开发路径下的普通 `/ask?engine=graph`**：在 `SINGLE_TURN_STRICT_PROFILE=false` 且未设置 `SINGLE_TURN_INDEX_DIGEST` 的普通开发模式下，保留了原有 S6 测试依赖的 BM25 回退兼容性；启用正式公开演示时必须同时开启 `SINGLE_TURN_STRICT_PROFILE=true` 并提供 `SINGLE_TURN_INDEX_DIGEST`。
