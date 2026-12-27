# T16 单轮接入离线验收说明（含首审返修）

基线提交：`3cc1245`（首版实现 `7e44fe4`，本次返修在工作区直接增量修正；未修改 `TASKS.md`、决策文档、正式签署清单、定价、提示词或历史实验报告，未修改 `out/t16-review/` 首版审查证据）。  
本次全部验证均为**离线、无真实密钥、零真实模型外发、费用 0 元**，仅使用合成题、确定性模拟向量、模拟 HTTP 响应与一次性临时 PostgreSQL 16 + pgvector 容器。

> **真实环境未验证声明**：本报告中的所有摘要、调用次数与一致性均在合成公开库与模拟替身（模拟向量 + 模拟 HTTP 响应）上测得，**不代表已验证真实 E48 独立公开索引、真实 BGE-M3 权重、真实 DeepSeek 官方接口或真实浏览器渲染交互**。正式发布前的真实索引摘要、模型返回版本、费用预算与网页默认切换仍待负责人单独确认。

## 一、实现与边界摘要

| 模块 | 关键文件 | 实现要点 |
|---|---|---|
| 共用单轮配置与执行 | [single_turn.py](../app/agent/single_turn.py)、[run.py](../app/agent/run.py)、[config.py](../app/config.py)、[llm.py](../app/llm.py)、[rewrite.py](../app/retrieval/rewrite.py) | 定义 `SingleTurnConfig`、`direct_single_turn_config`、`graph_single_turn_config`、`validate_formal_profile(..., require_index_digest=...)`、`has_direct_vectors`、`compute_index_digest`（`single_turn_index_v2`）、`verify_index_digest`、`answer_direct`、只读 CLI `python -m app.agent.single_turn digest`，以及线程安全上下文管理器 `llm.bypass_cache()` 与 `rewrite.bypass_rewrite_cache()`。A（`engine=direct`）原问只编码一次，`vector_search(36)` → `fetch_hits`（权限与校区过滤）→ 原序取前 6 → `generate(SYSTEM, sufficiency=False, max_format_retries=1)`，不经 `pipeline.retrieve`、BM25、表格分支、RRF、去重或 graph。 |
| 同步、流式与多轮接口 | [main.py](../app/main.py)、[docker-compose.yml](../docker-compose.yml) | `/ask` 与 `/ask/stream` 共用 `_resolve_single_turn_branch` 和 `_execute_single_turn`，在 `get_index()` 之前分流 `direct`。`SINGLE_TURN_STRICT_PROFILE=true` 时对 `direct` 与显式 `graph` 均强制校验正式模型与非空公开索引摘要，不符返回 HTTP 400；缺公开向量、向量模型名不符或索引摘要不符在 `/ask` 返回 HTTP 503、在 `/ask/stream` 推送脱敏 `DirectUnavailableError` 事件，不回退 BM25 或 `graph`。显式 `engine=graph` 通过 `bypass_rewrite_cache()` 统一绕过进程改写缓存（不清空全局缓存），与正式评测 C 保持一致。`/chat` 固定 `engine="graph"` 与原有设置，完全隔离。`docker-compose.yml` 最小透传 `SINGLE_TURN_INDEX_DIGEST`（默认 `""`）与 `SINGLE_TURN_STRICT_PROFILE`（默认 `false`）。 |
| 三语网页与流式安全 | [index.html](../app/static/index.html) | 单轮下拉新增 `A · 纯向量直答 (direct)`，**暂保持现有初始默认（`""` -> 后端 `graph`）不变**；预留单行常量 `SINGLE_TURN_DEFAULT_ENGINE` 供批准后最小切换。三语（中/EN/FR）更新下拉标签、缺省基准日提示、实际路径与生效日期展示；`direct` 仅展示真实执行过的检索与直接生成阶段；旧记录缺 `engine` 时标「历史默认」，不冒充 A。流式回退仅在 404/405/501（确认未执行）或发请求前确认浏览器不支持流式时回退 `/ask`，HTTP 200 空流/断流/错误/取消/400/503/网络错误均阻止自动重复提交。 |
| 正式评测与记账 | [run_answer.py](../evals/run_answer.py)、[runopts.py](../evals/runopts.py)、[cost.py](../evals/cost.py) | `--single-turn {A,C}` 自动强制正式配置与非空公开索引摘要校验，记录 `verified_index_digest` 与 `index_digest_format="single_turn_index_v2"`；普通开发入口（`--llm dev`、未传 `--single-turn` 的日常命令）保留原行为。`runopts.applied(args)` 在 `finally` 中恢复 `settings.llm_preset` 与 `common.REWRITE_PROFILE`。正式 C 改写前验证公开向量、向量模型名与索引摘要，绝不静默退化为 BM25；逐题与汇总如实记录 `live_rewrite_used`、`live_rewrite_status` 与 `live_rewrite_stats`，未完成现场改写时不虚报 `live_rewrite_used=true` 或有效改写端到端延迟。 |

## 二、首审五组问题修复前后对照

| 组别 | 首版问题 | 返修方案 | 返修后验证 |
|---|---|---|---|
| **1. P0 正式模型与索引强制校验** | `--single-turn A/C` 未默认启用正式校验，搭配 `--llm dev` 或继承 `LLM_PRESET=dev` 会构造千问请求；加 `--strict-profile` 不给索引摘要仍继续生成 | `--single-turn A/C` 自动强制 `strict_profile=True` 且 `require_index_digest=True`；`validate_formal_profile(..., require_index_digest=True)` 与 Web 严格模式同样强制校验；记录 `verified_index_digest` 和 `index_digest_format="single_turn_index_v2"` | `test_review_group1_*` 与 Codex 独立反例 `test_dev_cannot_run_as_formal[A/C]`、`test_default_dev_without_override`、`test_no_index_identity[A/C]` 全部拦截，0 次模型调用 |
| **2. P0 索引摘要完整性与 Compose 透传** | `compute_index_digest` 漏掉 `section.page_start`、`path`、`heading`、`document_family.title`、`version_label`、`effective_from/to`、`source_url`、`chunk.text`、`version_supersedes`；`docker-compose.yml` 未透传 `SINGLE_TURN_INDEX_DIGEST` 与 `SINGLE_TURN_STRICT_PROFILE` | 升级为 `single_turn_index_v2`，完整覆盖 4 张表的文本、引用位置、标题、路径、版本、归属与向量；提供只读 CLI `python -m app.agent.single_turn digest`；在 `docker-compose.yml` 最小透传两项环境变量（保持原默认） | 临时 PostgreSQL 上 10 项字段变异（含 `page_start: 2 -> 999`）全部改变公开摘要，私有块修改不影响公开摘要；`docker compose --env-file /dev/null config --format json` 实测未设与已设均准确透传 |
| **3. P0 正式 C 静默退化与改写虚报** | 正式 C 缺公开向量时静默退化 `bm25` 仍发 2 次请求并落盘标 `hybrid`；仅有私有向量时 `_has_embeddings` 误判可用；无密钥 0 次改写仍写 `live_rewrite_used=true` | `has_embeddings` 与正式 C 统一改用 `has_direct_vectors`（按 `include_private` 过滤）；正式 C（及 Web 严格演示路径）在改写前校验公开向量、向量模型名与索引摘要，不满足直接停止（0 次调用）；按真实改写结果记录 `live_rewrite_used`、`live_rewrite_status`、`live_rewrite_stats` 与 `latency_mode="rewrite_incomplete"` | `test_review_group3_*` 与 Codex `test_no_vectors_C`、`test_no_live_rewrite_no_success_label` 全部通过，0 静默降级、0 虚报 |
| **4. P0 消除 C 入口改写缓存差异** | 同进程预热 `_LLM_VARIANTS_CACHE` 后，显式 `engine=graph` 的 `/ask`、`/ask/stream` 命中旧改写，与正式评测不一致 | 在 `app/retrieval/rewrite.py` 新增线程安全 `bypass_rewrite_cache()`，显式 `engine=graph` 入口包裹 `with bypass_cache(), bypass_rewrite_cache():`；不清空全局 `_LLM_VARIANTS_CACHE`，不影响 `/chat` 与未传 `engine` 旧客户端 | `test_review_group4_*` 与 Codex `test_C_warm[/ask]`、`test_C_warm[/ask/stream]` 全部通过；连续同问不清缓存，三入口改写与首答请求体 SHA256 完全一致且全局缓存保持原样 |
| **5. P1 恢复全局配置** | `run_answer.main()` 调用 `runopts.apply(args)` 后因冲突或异常退出导致 `settings.llm_preset` 永久从 `formal` 漂移为 `dev` | `evals/runopts.py` 新增 `applied(args)` 上下文管理器，`run_answer.main()` 全程在 `with runopts.applied(args):` 中执行，正常结束、参数拒绝与执行异常均在 `finally` 恢复 `settings.llm_preset` 与 `common.REWRITE_PROFILE` | `test_review_group5_*` 与 Codex `test_no_global_drift` 全部通过（覆盖冲突退出、异常退出与正常完成后同进程连续运行） |

## 三、三入口一致性对照（合成公开库 + 模拟模型）

测试环境：一次性临时 PostgreSQL 16 + pgvector（11 份合成公开文档含表格、Lens/Lille 校区与 2025-26/2026-27 两版同族，另含 1 份相似度 1.0 的非公开陷阱文档 `priv-99`），`single_turn_index_v2` 公开摘要前缀 `b2821519f837b003`，`SYSTEM` 提示词 SHA256 前缀 `86c3b5950c56`（与 `docs/release-signoff.md` 一致）。请求体在 `app/llm.py` 调用 `httpx.post` 发送前截获，按规范化 JSON 计算 SHA256。

| 路径 | 入口 | 模拟调用数 | 权限与开关（`priv`/`ver`/`cond`/`fc`） | 生效日期 | 改写请求体 SHA256（前 16 位） | 首答请求体 SHA256（前 16 位） | 首轮有序块（前 6） | 最终引用 |
|---|---|---:|---|---|---|---|---|---|
| **A（direct）** | 同步 `/ask?engine=direct` | 1 | `False / False / False / False` | `2026-12-11` | 无（0 次调用） | `6ba1f4799ff508fa` | `pub-01, pub-03, pub-02, pub-06, pub-07, pub-08` | `["pub-01"]` |
| **A（direct）** | 流式 `/ask/stream?engine=direct` | 1 | `False / False / False / False` | `2026-12-11` | 无（0 次调用） | `6ba1f4799ff508fa` | 同上 | `["pub-01"]` |
| **A（direct）** | 评测 `--single-turn A --index-digest <v2>` | 1 | `False / False / False / False` | `2026-12-11` | 无（0 次调用） | `6ba1f4799ff508fa` | 同上 | `["pub-01"]` |
| **C（graph，含热改写缓存）** | 同步 `/ask?engine=graph` | 2 | `False / False / False / False` | `2026-12-11` | 逐字节一致（`current heading`） | 逐字节一致 | `pub-01, pub-02, pub-03, pub-06, pub-07, pub-08` | `["pub-01"]` |
| **C（graph，含热改写缓存）** | 流式 `/ask/stream?engine=graph` | 2 | `False / False / False / False` | `2026-12-11` | 逐字节一致（`current heading`） | 逐字节一致 | 同上 | `["pub-01"]` |
| **C（graph，含热改写缓存）** | 评测 `--single-turn C --index-digest <v2>` | 2 | `False / False / False / False` | `2026-12-11` | 逐字节一致（`current heading`） | 逐字节一致 | 同上 | `["pub-01"]` |

## 四、离线测试、Compose 模拟与公开 CI 结果

| 验证项 | 命令 / 环境 | 结果 | 说明 |
|---|---|---|---|
| 单轮全量专项（含五组返修回归与 Node VM 网页实测） | `DATABASE_URL=postgresql://postgres:ci@127.0.0.1:55433/postgres ... .venv/bin/python -m pytest tests/test_single_turn.py -v` | **18 passed, 0 failed, 0 skipped**（4.29s） | 含真实临时 PostgreSQL 16 + pgvector 集成测试与 Node v26.5.0 前端脚本实测 |
| Codex 首版独立反例复跑（新隔离副本，未改动 `out/t16-review/`） | 复制当前代码至 `/tmp/cpa-r2-codex-check` 并只读拷贝 `test_codex_review.py` 运行 `pytest` | **12 passed, 1 schema-mismatch**（0.77s） | 除旧版 SQLite 内存桩 `test_changed_page_changes_digest`（缺 `document_family` 表，Codex 已注明待临时 PostgreSQL 复核）外，其余 12/12 全部通过；页码变更与其他 9 项字段已在真实临时 PostgreSQL 的 `test_review_group2_*` 通过 |
| 干净公开副本离线 CI | 排除 `.env`/`evals/private`/`raw`/`data`/`out` 的副本 `/tmp/cpa-r2-public-ci` + 一次性临时 PostgreSQL 执行 `.venv/bin/python -m scripts.public_ci` | **689 passed, 1 skipped, 0 failed**（18.94s） | 唯一跳过为允许项 `tests/test_s5_eval.py::test_compare_agent_smoke_on_saved_quick_results_flags_incomparable` |
| Compose 只读配置解析（未建/未启容器） | `env -i ... docker compose --env-file /dev/null config --format json`（未设 vs 设 `SINGLE_TURN_INDEX_DIGEST=abcdef123456`、`SINGLE_TURN_STRICT_PROFILE=true`） | **透传正常，默认不变** | 未设：`''` / `'false'`；已设：`'abcdef123456'` / `'true'`；`VERSION_RULES='false'`、`AGENT_ENGINE='graph'`、`INCLUDE_PRIVATE='false'` 不变 |
| 索引摘要只读 CLI | `.venv/bin/python -m app.agent.single_turn digest`（指向临时公开库） | **通过** | 输出 `format: single_turn_index_v2`、`has_public_vectors: true` 与 64 位 SHA256 |

临时容器 `cpa-t16-r2-pg` 与临时目录均已停止并清理；主库、旧数据卷、旧缓存及 E48/E49 资产均未触碰。

## 五、获取预期索引摘要、指向独立库与生效验证（操作口径）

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
   （C 路径同上，改传 `--single-turn C`；两者自动开启正式模型、提示词与公开向量强制核验，缺摘要或配置不符将在首次模型请求前退出。）
3. **演示容器指向独立库并验证配置生效**：
   - `docker-compose.yml` 默认 `db` 服务仍指向既有本地卷；上线公开演示时须单独挂载或恢复已核准的 E48 独立公开库数据卷（或通过独立 compose override 指定独立只读数据库），不得直接复用含私有数据的主库。
   - 重建容器前，先离线验证 Compose 解析结果：
     ```bash
     docker compose config --format json | .venv/bin/python -c 'import json,sys; e=json.load(sys.stdin)["services"]["api"]["environment"]; print({k:e.get(k) for k in ("INCLUDE_PRIVATE","VERSION_RULES","AGENT_ENGINE","SINGLE_TURN_INDEX_DIGEST","SINGLE_TURN_STRICT_PROFILE")})'
     ```
   - 容器启动后，只读核验进程内生效配置：
     ```bash
     docker compose exec -T api /app/.venv/bin/python -c 'from app.config import settings; print(settings.include_private, settings.version_rules, settings.agent_engine, settings.single_turn_strict_profile, settings.single_turn_index_digest[:12])'
     ```

## 六、最小切换与回滚方案（待负责人批准后执行）

- **切换网页单轮默认到 A**：仅需将 [index.html](file:///Users/mac/Documents/VsCode_Hub/campus-policy-agent/app/static/index.html) 中 `SINGLE_TURN_DEFAULT_ENGINE` 从 `""` 改为 `"direct"`，在指向独立公开库的 API 环境中设置已登记的 `SINGLE_TURN_INDEX_DIGEST=<v2摘要>` 与 `SINGLE_TURN_STRICT_PROFILE=true`，保持全局 `AGENT_ENGINE=graph`、`VERSION_RULES=false`、`INCLUDE_PRIVATE=false`、`VERIFY_CONDITION_ALIGN=false`、`AGENT_FUNCTION_CALLING=false`。
- **回滚**：临时止损在网页下拉手动选回 `C · G1 状态图 (graph)`；正式回滚将 `SINGLE_TURN_DEFAULT_ENGINE` 改回 `""` 并移除 `SINGLE_TURN_INDEX_DIGEST` / `SINGLE_TURN_STRICT_PROFILE` 环境变量后重建 API 容器，不迁库、不刷新向量、不删除历史结果或记录库数据。

## 七、剩余风险与未验证事项

1. **真实环境未验证**：尚未连接真实 E48 独立公开索引计算其真实 `single_turn_index_v2` 摘要，未加载真实 BGE-M3 权重，未向真实 DeepSeek 官方接口发起请求；所有验证均基于离线合成库与模拟替身。
2. **真实浏览器未验证**：网页脚本逻辑已在 Node v26.5.0 VM + DOM 替身中实测，但未在真实 Chromium / Safari 浏览器中做视觉排版与手工交互验收。
3. **非严格开发路径下的普通 `/ask?engine=graph`**：在 `SINGLE_TURN_STRICT_PROFILE=false` 且未设置 `SINGLE_TURN_INDEX_DIGEST` 的普通开发模式下，保留了原有 S6 测试依赖的 BM25 回退兼容性（如无向量临时库测试）；启用正式演示时必须同时开启 `SINGLE_TURN_STRICT_PROFILE=true` 并提供 `SINGLE_TURN_INDEX_DIGEST`。
