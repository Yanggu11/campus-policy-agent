# T16 单轮接入离线验收说明

基线提交：`f29fb1f`（保留工作区已有未提交改动，未改动 `TASKS.md`、决策文档、正式签署清单及历史实验报告）。  
本次全部验证均为**离线、无真实密钥、零真实模型外发、费用 0 元**，仅使用合成题、确定性模拟向量、模拟 HTTP 响应与一次性临时 PostgreSQL 16 + pgvector 容器。

> **真实环境未验证声明**：本报告中的所有摘要、调用次数与一致性均在合成公开库与模拟替身（模拟向量 + 模拟 HTTP 响应）上测得，**不代表已验证真实 E48 独立公开索引、真实 BGE-M3 权重、真实 DeepSeek 官方接口或真实浏览器渲染交互**。正式发布前的真实索引摘要、模型返回版本、费用预算与网页默认切换仍待负责人单独确认。

## 一、实现与边界摘要

| 模块 | 关键文件 | 实现要点 |
|---|---|---|
| 共用单轮配置与执行 | [single_turn.py](../app/agent/single_turn.py)、[run.py](../app/agent/run.py)、[config.py](../app/config.py)、[llm.py](../app/llm.py) | 新增 `SingleTurnConfig`、`direct_single_turn_config`、`graph_single_turn_config`、`validate_formal_profile`、`has_direct_vectors`、`compute_index_digest`、`verify_index_digest`、`answer_direct` 与线程安全 `llm.bypass_cache()`。A（`engine=direct`）原问只编码一次，`vector_search(36)` → `fetch_hits`（权限与校区过滤）→ 原序取前 6 → `generate(SYSTEM, sufficiency=False, max_format_retries=1)`，不经 `pipeline.retrieve`、BM25、表格分支、RRF、去重或 graph。 |
| 同步、流式与多轮接口 | [main.py](../app/main.py) | `/ask` 与 `/ask/stream` 共用 `_resolve_single_turn_branch` 和 `_execute_single_turn`，在 `get_index()` 之前分流 `direct`；`k != 6` 或配置冲突直接返回 HTTP 400；缺向量或索引摘要不符在 `/ask` 返回 HTTP 503、在 `/ask/stream` 推送脱敏 `DirectUnavailableError` 事件，不回退 BM25 或 `graph`；响应统一带实际 `engine`、`as_of`（单轮 A/C 缺省 `2026-12-11`）及 `Cache-Control: no-store`。`/chat` 固定 `engine="graph"` 与原有设置，完全隔离。 |
| 三语网页与流式安全 | [index.html](../app/static/index.html) | 单轮下拉新增 `A · 纯向量直答 (direct)`，**暂保持现有初始默认（`""` -> 后端 `graph`）不变**；预留单行常量 `SINGLE_TURN_DEFAULT_ENGINE` 供批准后最小切换。三语（中/EN/FR）更新下拉标签、缺省基准日提示、实际路径与生效日期展示；`direct` 仅展示真实执行过的检索与直接生成阶段；旧记录缺 `engine` 时标「历史默认」，不冒充 A。修复流式回退：仅确认 404/405/501（未执行）或发请求前确认浏览器不支持流式时回退 `/ask`，HTTP 200 空流/断流/错误/取消/400/503/网络错误均阻止自动重复提交。 |
| 正式评测与记账 | [run_answer.py](../evals/run_answer.py)、[runopts.py](../evals/runopts.py)、[cost.py](../evals/cost.py) | 新增 `--single-turn {A,C}`、`--no-judge`、`--engine direct`、`--index-digest`、`--strict-profile`。A 在加载改写缓存、改写估价和构建 BM25 索引前分流，按 1.0 次/题估价；正式 C 通过 `rewrite_uncached` 执行现场改写并直接用于检索，绕过磁盘与进程改写缓存及本地 `CallCache`。仅生成模式（盲评用）设 `judged=false`、`n_judge_failed=0`，未评判指标全部为 `null`（不记 0 分）。不修改全局 `settings.agent_engine`，保留防覆盖另存与 `--judge-only` 兼容。 |

## 二、三入口一致性对照（合成公开库 + 模拟模型）

测试环境：一次性临时 PostgreSQL 16 + pgvector（11 份合成公开文档含表格、Lens/Lille 校区与 2025-26/2026-27 两版同族，另含 1 份相似度刻意设为 1.0 的非公开陷阱文档 `priv-99`），合成公开索引摘要前缀 `7c8f484e7e31086c`，`SYSTEM` 提示词 SHA256 前缀 `86c3b5950c56`（与 `docs/release-signoff.md` 一致）。请求体在 `app/llm.py` 调用 `httpx.post` 发送前截获，按规范化 JSON 计算 SHA256。

测试问题：`What is the CVEC fee?`（缺省日期 -> `2026-12-11`；另在专项测试中覆盖显式 `as_of=2025-10-01`）。

| 路径 | 入口 | 模拟调用数 | 权限与开关（`priv`/`ver`/`cond`/`fc`） | 生效日期 | 改写请求体 SHA256（前 16 位） | 首答请求体 SHA256（前 16 位） | 首轮有序块（前 6） | 最终引用 |
|---|---|---:|---|---|---|---|---|---|
| **A（direct）** | 同步 `/ask?engine=direct` | 1 | `False / False / False / False` | `2026-12-11` | 无（0 次调用） | `6ba1f4799ff508fa` | `pub-01, pub-03, pub-02, pub-06, pub-07, pub-08` | `["pub-01"]` |
| **A（direct）** | 流式 `/ask/stream?engine=direct` | 1 | `False / False / False / False` | `2026-12-11` | 无（0 次调用） | `6ba1f4799ff508fa` | 同上 | `["pub-01"]` |
| **A（direct）** | 评测 `--single-turn A --strict-profile` | 1 | `False / False / False / False` | `2026-12-11` | 无（0 次调用） | `6ba1f4799ff508fa` | 同上 | `["pub-01"]` |
| **C（graph）** | 同步 `/ask?engine=graph` | 2 | `False / False / False / False` | `2026-12-11` | `e908dbb6bf75d04c` | `adb7acf1ec46c2df` | `pub-01, pub-02, pub-03, pub-06, pub-07, pub-08` | `["pub-01"]` |
| **C（graph）** | 流式 `/ask/stream?engine=graph` | 2 | `False / False / False / False` | `2026-12-11` | `e908dbb6bf75d04c` | `adb7acf1ec46c2df` | 同上 | `["pub-01"]` |
| **C（graph）** | 评测 `--single-turn C --strict-profile` | 2 | `False / False / False / False` | `2026-12-11` | `e908dbb6bf75d04c` | `adb7acf1ec46c2df` | 同上 | `["pub-01"]` |

补充核对：
- 即使全局 `settings.version_rules=True`、`verify_condition_align=True`、`agent_function_calling=True`，A 与 C 三入口实际开关均为关闭且请求体摘要仍完全一致，调用后全局 `settings` 保持原值。
- `priv-99`（含 `PRIVATE_CANARY_T16_DO_NOT_LEAK`）与合成评测元数据（题号、参考要点、缺失点、标签、预期文档）在所有构造请求体和响应中出现次数均为 0。

## 三、反例与故障回归矩阵（[test_single_turn.py](../tests/test_single_turn.py)）

| 类别 | 验证用例 | 实测结果 |
|---|---|---|
| 配置与正式配置核验 | `k != 6`（4/8）、`candidates != 36`、`mode=hybrid/bm25`、`use_rewrite/dedupe/v1/v23/condition_align/function_calling/local_answer_cache=True`；`validate_formal_profile` 逐项破坏公开范围、向量模型、供应商、模型名、思考模式、`max_tokens`、`SYSTEM` 摘要 | 全部显式抛出 `DirectConfigError`（接口返回 HTTP 400，评测退出，0 次模型调用） |
| 禁用分支零调用与区别于 `pipeline vector` | 监控 `get_index`/`build_index`/`pipeline.retrieve`/`vector_search_tables`/`weighted_rrf`/`diversify`/`rewrite`/`answer_graph`/`answer_verified`/`verify.check`/`apply_versions`；并单独证明 `pipeline.retrieve(mode="vector")` 仍会调用 `vector_search_tables` 与 `weighted_rrf` | A 原问仅编码 1 次，所有禁用分支调用数为 0；`pipeline vector` 与 A 明确区分 |
| 缺向量、模型不符与索引摘要不符 | 删除公开向量（仅留非公开向量）、错误 `embedder.name`、错误 `single_turn_index_digest` | `/ask` 返回 503，`/ask/stream` 推送脱敏 `DirectUnavailableError`，评测退出；绝不回退 BM25 或 C，0 次模型调用 |
| 校区隔离、空命中与受控版本后处理 | 问 Lens 校区排除 Lille 专属块；空命中返回原 `NOT_FOUND` 且 0 次模型调用；A 关侧同问异日（`2025-10-01` vs `2026-12-11`）请求体 SHA256 相同，受控开侧仅对前 6 条执行 `apply_versions`、不拉取第 7 名 | 全部通过 |
| 缓存防污染与正式 C 现场改写实用于检索 | 预先毒化磁盘改写缓存、内存 `_LLM_VARIANTS_CACHE` 与外层 `CallCache`；运行 A 与正式 C | A 绕过所有缓存发起新请求；正式 C 现场改写变体实际进入编码与检索，毒化旧缓存零命中 |
| 格式重试、未知用量、无密钥、脱敏与反馈 | 截断触发 3000 -> 4500、温度 0 -> 0.2 重试并记录 2 次用量；超时 `ReadTimeout(含敏感标记)` 计入 `unknown_usage_calls=1`、`cost_complete=False` 且不泄露标记；无密钥返回原文 0 调用；临时反馈库记录 `engine="direct"`、`tools=[]` 与点赞/删除 | 全部通过 |
| 评测 CLI 冲突、防覆盖与重评兼容 | 7 组冲突参数拦截；两次运行 `--single-turn A` 自动另存 `-run2` 且原文件逐字节不变；仅生成文件通过 `--judge-only --source` 兼容复评 | 全部通过 |
| 多轮 `/chat` 隔离 | 即使模拟将 `settings.agent_engine` 设为 `"direct"`，`/chat` 首轮仍锁定 `engine="graph"`、沿用当天日期（不继承 `2026-12-11`）、保留 `Cache-Control: no-store` 与删除接口 | 全部通过 |

## 四、网页三语与交互脚本验证（Node VM 实测）

在 Node v26.5.0 中提取并真实执行 [app/static/index.html](../app/static/index.html) 的完整 `<script>`（无修改业务脚本，仅注入轻量 DOM 与 `fetch` 替身），覆盖：
- 现行初始默认保持 `""`；隔离测试 `SINGLE_TURN_DEFAULT_ENGINE = "direct"` 时默认选中 `direct`，`/health` 返回 `agent_engine: "graph"` **不覆盖**已选 `direct`。
- 中 / EN / FR 三语切换下 `direct` 下拉标签、缺省基准日 `2026-12-11` 提示、结果路径徽章及仅 2 步直答轨迹均正确更新。
- 历史记录缺少 `engine` 字段时标「历史默认」，绝不冒充 A。
- 流式回退安全：
  - `/ask/stream` 返回 HTTP 404 时回退 `/ask` 并原样保留 `q`、`as_of`、`engine`（共 2 次请求）；
  - 浏览器缺少 `ReadableStream` 时发送前直接走 `/ask`（共 1 次请求）；
  - HTTP 200 空流、HTTP 200 半途断流、读取抛异常、SSE `event: error`、HTTP 400、HTTP 503、网络错误与取消（`AbortError`）共 8 种情形均**严格保持 1 次请求，零自动重复提交**。
- URL 非法参数 `?engine=bogus` 被忽略；单轮切到多轮模式不会将单轮问题、`engine=direct` 或 `2026-12-11` 缺省日透传给 `POST /chat`。

> **未验证项**：上述前端交互使用 Node VM + DOM 替身验证脚本逻辑，**尚未在真实 Chromium / Safari 浏览器中做视觉排版与手工点按验收**。

## 五、离线测试与公开 CI 结果

| 命令 | 环境 | 结果 | 跳过项 |
|---|---|---|---|
| `.venv/bin/python -m pytest tests/test_single_turn.py -v` | 一次性临时 PostgreSQL 16 + pgvector（`127.0.0.1:55432`），无密钥、`INCLUDE_PRIVATE=false` | **12 passed, 0 failed**（2.96s） | 0 |
| `.venv/bin/python -m scripts.public_ci` | 干净公开副本 `/tmp/cpa-public-ci-t16`（无 `.env`/`evals/private`/`raw`/`data`/`out`），一次性临时 PostgreSQL 16 + pgvector，无密钥、`INCLUDE_PRIVATE=false`、`HF_HUB_OFFLINE=1`、套接字外发审计钩子开启 | **683 passed, 1 skipped, 0 failed**（17.39s） | 仅允许跳过的 `tests/test_s5_eval.py::test_compare_agent_smoke_on_saved_quick_results_flags_incomparable`（本地未保存快速集对照文件） |

临时容器 `cpa-t16-tmp-pg` 与临时公开副本目录均已在测试后停止并清理；主库、旧数据卷、旧缓存及 E48/E49 资产均未触碰。

## 六、最小切换与回滚方案（待负责人批准后执行）

### 切换网页单轮默认为 A（`direct`）

当前仓库保持原有默认（网页初始 `""`、全局 `AGENT_ENGINE=graph`）。获批切换时只需两步（无需重建索引、无需修改全局 `AGENT_ENGINE`、不影响 `/chat`）：

1. 在 [app/static/index.html](../app/static/index.html) 将单行常量改为：
   ```js
   const SINGLE_TURN_DEFAULT_ENGINE = "direct";
   ```
2. 启动/重建公开演示 API 前，将已核对的 E48 独立公开索引摘要通过环境变量写入 `SINGLE_TURN_INDEX_DIGEST=<已核对摘要前缀>`（可选开启 `SINGLE_TURN_STRICT_PROFILE=true`），确认 `INCLUDE_PRIVATE=false`、`VERSION_RULES=false`、`VERIFY_CONDITION_ALIGN=false`、`AGENT_FUNCTION_CALLING=false`、`LLM_PRESET=formal`。
3. 切换后只读核验 `/health`、手动测试单轮 A（同步与流式）、手动切 C（`engine=graph`）与 `/chat` 多轮（确认仍为 `graph`）。

### 回滚方案

1. **临时止损（零改代码）**：网页单轮下拉手动选回 `C · G1 状态图 (graph)`，或停止公开演示容器。
2. **正式回滚**：将 [app/static/index.html](../app/static/index.html) 的 `SINGLE_TURN_DEFAULT_ENGINE` 改回 `""`（或撤销单轮直答提交），移除 `SINGLE_TURN_INDEX_DIGEST` / `SINGLE_TURN_STRICT_PROFILE` 环境变量并重建 API 容器。
3. 回滚不迁库、不刷新向量、不删除任何实验结果与记录库历史数据；回滚后复跑 `python -m scripts.public_ci` 及 `/ask`、`/ask/stream`、`/chat` 回归。
