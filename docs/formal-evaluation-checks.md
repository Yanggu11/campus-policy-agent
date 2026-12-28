# T16 正式评测执行保护与盲评离线验收说明

基线提交：`02bdc89`（本轮在工作区完成正式评测受保护配对入口、请求边界保护器、崩溃安全账本、盲评导出/锁分/真实复核/揭晓工具及 Codex 首审六组返修与全链路合成离线验收；未修改 `TASKS.md`、`docs/formal-evaluation-plan.md`、`docs/release-signoff.md`、决策文档、历史实验报告、提示词、定价、默认配置及部署文件）。
本次全部验证均为**离线、无真实密钥、零真实模型外发、费用 0 元**，仅使用仓库自有合成公开样本、确定性模拟向量、模拟 HTTP 响应与一次性临时 PostgreSQL 16 + pgvector 容器。

> **未验证与未授权声明**：本轮仅完成离线开发与合成环境验收，**未读取任何独立测试题、候选题、保留组或非公开资料，未连接主库或 E48 独立库，未加载真实 BGE-M3 权重，未向 DeepSeek 官方接口发起任何请求**。正式方案签署、E48 索引 v2 基准登记、真实预算授权、正式执行与网页默认切换仍须负责人另行确认。

---

## 一、实际改动与架构设计

| 模块 | 文件 | 设计要点与作用范围 |
|---|---|---|
| 请求边界可选挂接 | [llm.py](../app/llm.py) | 新增独立非 `LLMError` 异常 `LLMGuardStop` 与线程/协程隔离上下文管理器 `use_request_guard(guard)`（默认 `None`）。仅在正式评测上下文启用时于 `chat_json` 构造完真实请求体后、`httpx.post` 发出前触发 `before_send`，异常时触发 `on_error`，收到响应后触发 `after_receive`（并绕过本地 LLM 缓存）；`chat_with_tools` 在保护态直接阻断。**未启用时零开销、普通开发/网页/多轮/重评/消融行为完全不变**。 |
| 授权唯一绑定、定点数预留、协议核查与统一核账 | [formal_guard.py](../evals/formal_guard.py) | 定义 `FormalAuthorization`（必填规范化 `run_dir`、完整 40 位 Git 提交 SHA、完整 64 位题集/提示词/索引 v2 摘要，强制限定北京时间窗 19:00–次日 08:00 前不可放宽，拒收占位符、历史 E48/E49 授权、浮点数金额与非公开范围）、`AuthRegistryLock`（同机固定注册目录 `out/.formal_auth_registry/`，不接受运行期环境变量覆盖，注册记录缺失时拒绝续跑且禁止自动补建）、`RunDirLock`（`fcntl.flock`）、`FormalLedger`、`FormalRequestGuard`（按 5 类请求记账，发送前后双重校验北京时间窗、协议、模型、`finish_reason`、上下界与 `total_tokens` 分项一致性）与统一核账 `inspect_run_dir`（启动前/续跑前/导出/揭晓均核对 `run_status_latest.json` 封签、四份核心文件 SHA256、会话进度与停止累计，彻底拦截进度回退与重复发送）。 |
| 正式配对评测入口 | [formal_eval.py](../evals/formal_eval.py) | 提供 `preflight`（默认，零外发）、`run`（需显式 `--execute`）、`status` 与 `resume`（需独立未用过的 `--resume-confirm` 与 `--execute`）。严格校验完整 40 位提交与代码工作区洁净度（及 `code_tree_sha256`）、`split='test'` 与布尔/公开权限字段类型、剥离评分标准；复用 `execute_formal_a_item` / `execute_formal_c_item(strict_formal_stop=True)`；拦截 C 改写失败回退及 A/C 最终生成错误（单列 `slots_failed.jsonl`）；前后复验 64 位 `single_turn_index_v2` 并生成可验证的完成封签 `completion_seal_sha256`；常规输出严格匿名化，详细故障题位隔离至 `owner_diagnostics/`。 |
| 盲评、真实复核与配对汇总 | [blind_eval.py](../evals/blind_eval.py) | 提供 `export`、`grade`、`import-scores`、`validate`、`lock`、`sample-audit`、`grade-audit`、`import-audit`、`record-revision`、`lock-final`、`reveal` 十一个本地 CLI 子命令。正式全量导出与揭晓均强制绑定冻结 `--items`（`dataset_sha256` + `rubric` + 分组来源）；强制每份评分填写原件位置 `doc_location`（无法定位须写明原因）；抽查表绑定 `audit_sample_sha256` 并逐项比对原盲评包材料（`question/as_of/found/answer/sources/rubric`），拒收初评草稿冒充复核；基于不含动态时间戳的稳定语义核心计算 `audit_scores_sha256`（跨秒/跨日稳定），强制分歧裁决绑定已填写的复核结论（早于复核的旧修订不计数）；核对执行状态与标签（已完成题位不得标 `not_run`/`failed`）；`record-revision` 改非 `strict` 时自动清除 `revised_is_correct_refusal`（并支持 `--no-correct-refusal`），保留初评原件不变。 |
| 旧入口防误用与单题复用 | [run_answer.py](../evals/run_answer.py) | 抽取 `execute_formal_a_item` / `execute_formal_c_item` 供共用；`execute_formal_c_item` 仅在 `strict_formal_stop=True` 时拦截改写失败回退（保留合法空变体）；在读题 `load()` 前拦截 `test` 及所有等价路径别名（`./test`、`../evals/test`、`private/test`、`TEST`、`test.jsonl` 等），保留正常 `dev` 与 `--judge-only`。 |
| 离线专项测试 | [test_formal_eval.py](../tests/test_formal_eval.py) | 10 组离线回归测试，覆盖原 8 项交付、Codex 首审全部六组与二审全部四组反例，每项反例先验合法正常对照再单变目标条件，异常后均独立断言新增发送次数为 0。 |

---

## 二、脱敏合成授权结构、入口命令与复核流程

### 2.1 脱敏合成授权文件结构示例（所有值均为合成占位示意，禁止用于真实运行）

```json
{
  "authorization_id": "FORMAL-SYN-20261228-01",
  "approved_by": "project-owner-synthetic",
  "approved_at": "2026-12-28T15:00:00+08:00",
  "scope": "formal_single_turn_public_only",
  "include_private": false,
  "expected_commit": "02bdc89abcdef0123456789abcdef0123456789a",
  "dataset_sha256": "<64-hex-sha256-of-frozen-public-test-jsonl>",
  "expected_n_items": 6,
  "index_digest_v2": "<64-hex-single_turn_index_v2-sha256>",
  "embedding_model": "BAAI/bge-m3",
  "provider": "deepseek",
  "host": "api.deepseek.com",
  "model": "deepseek-flash",
  "thinking": "default",
  "prompt_sha256": {
    "SYSTEM": "<64-hex>",
    "SYSTEM_V1": "<64-hex>",
    "SYSTEM_V1_SHORT": "<64-hex>",
    "REWRITE_PROMPT": "<64-hex>"
  },
  "pricing_per_million": { "miss": "1.0", "hit": "0.02", "output": "4.0" },
  "approved_input_upper_bound": 32768,
  "time_window_beijing": { "start_hour": 19, "end_hour": 8 },
  "max_calls": 30,
  "max_cost_rmb": "2.00",
  "execution_seed": 4242,
  "run_dir": "/abs/path/to/isolated_run_dir",
  "resume_authorization_id": "RESUME-SYN-01"
}
```

> 说明：`run_dir` 为**必填**规范化运行目录绑定字段（禁止指向 `evals/results/`）；`time_window_beijing` 不得放宽于正式草案限定的北京时间 `19:00` 至次日 `08:00` 前；`resume_authorization_id` 仅在获准续跑时添加且每次须换用新的唯一标识；金额与单价一律使用十进制字符串，禁止浮点数。

### 2.2 受保护正式配对评测（`evals.formal_eval`）

```bash
# 1) 默认零外发预检（核对授权、本机绑定、40 位提交与工作区洁净、题集 SHA256、4 份提示词、64 位索引 v2、时间窗与预留额）
.venv/bin/python -m evals.formal_eval preflight \
  --auth <signed_auth.json> --items <frozen_public_test.jsonl> --run-dir <isolated_run_dir>

# 2) 首次受保护执行（必须显式传 --execute；未传时退回零外发预检；终端仅输出匿名进度与支出）
.venv/bin/python -m evals.formal_eval run \
  --auth <signed_auth.json> --items <frozen_public_test.jsonl> --run-dir <isolated_run_dir> --execute

# 3) 只读核查运行目录账本、完成封签与可恢复状态（严格匿名输出，不暴露题号与路径）
.venv/bin/python -m evals.formal_eval status --run-dir <isolated_run_dir> --auth <signed_auth.json>

# 4) 仅当 status 为 clean_resumable 且负责人签署新的唯一 resume_authorization_id 后显式续跑
.venv/bin/python -m evals.formal_eval resume \
  --auth <signed_auth.json> --items <frozen_public_test.jsonl> --run-dir <isolated_run_dir> \
  --resume-confirm <unique_resume_auth_id> --execute
```

**运行与恢复限制（含本地防误用边界声明）**：
- **本地防误用范围**：同机固定授权注册目录（`out/.formal_auth_registry/`，不接受运行期环境变量覆盖，单测仅通过显式注入替身隔离）配合 `fcntl.flock` 与授权内必填 `run_dir`，确保同一 `authorization_id` 无法通过换空目录、复制授权文件、切换环境变量或双进程并发重置预算；注册记录缺失时直接拒绝续跑且禁止自动补建。该机制属于**单机本地防误用保护**，不替代云端账号配额、密钥权限隔离或跨主机分布式锁，不声称防恶意跨机或手工篡改本地文件系统。
- **续跑前完整核账**：任何 `status` / `resume` / `export` / `reveal` 均校验 `run_status_latest.json` 封签、四份核心文件字节 SHA256、`sealed_counts`、`sessions.jsonl` 累计完成数与 `stops.jsonl` 累计调用数；已完成批次禁止续跑，截空或回退流水一律报错且新增外发 0 次。仅 `clean_resumable` 允许经独立 `--resume-confirm` 续跑。
- **256 封装余量说明**：`WRAPPER_OVERHEAD_TOKENS = 256` 仍是工程估算余量而非供应商精确计数，在真实输入上界依据获负责人确认前不得实跑正式题。
- **复核记录边界声明**：专用 `audit_*` 字段、抽样身份绑定与逐项材料核对用于保证抽查记录与原盲评包一致、裁决发生在复核填写之后且摘要跨时间稳定，不声称软件本身能证明人工认知上的绝对独立。
- **跨会话墙钟口径**：单轮一次完成时 `wall_clock_seconds` 记录完整墙钟；发生续跑时 `resumed=true`、`wall_clock_seconds=null`，另记 `sessions_count`、`total_active_wall_seconds` 与 `last_session_wall_seconds`。

### 2.3 盲评、真实复核填写、分歧裁决与揭晓（`evals.blind_eval`）

```bash
# 1) 导出单份盲评视图与独立封存映射（校验 --items 与冻结 dataset_sha256 一致，拒绝复用执行种子）
.venv/bin/python -m evals.blind_eval export \
  --run-dir <isolated_run_dir> --blind-dir <blind_work_dir> --items <frozen_public_test.jsonl>

# 2) 人工逐条录入初评（或编辑 blind_pack/review_sheet.jsonl 后用 import-scores 批量导入），随后校验并锁分
.venv/bin/python -m evals.blind_eval grade \
  --blind-dir <blind_work_dir> --blind-id B-001 --label strict --reason "核对原文要点完整" --doc-location "p.3"
.venv/bin/python -m evals.blind_eval validate --blind-dir <blind_work_dir>
.venv/bin/python -m evals.blind_eval lock --blind-dir <blind_work_dir>

# 3) 无放回抽取 min(10, 2N) 份隐藏初判的复核样本，并逐份独立填写复核结论（两种方式任选其一）
.venv/bin/python -m evals.blind_eval sample-audit --blind-dir <blind_work_dir>
# 方式 A：命令行逐条录入
.venv/bin/python -m evals.blind_eval grade-audit \
  --blind-dir <blind_work_dir> --blind-id B-005 --label strict --reason "独立复核原文确认要点完整" --doc-location "p.2"
# 方式 B：直接编辑 audit_pack/audit_sheet.jsonl 填入 audit_label / audit_reason 后批量导入（或不导入直接供校验）
.venv/bin/python -m evals.blind_eval import-audit \
  --blind-dir <blind_work_dir> --file <blind_work_dir>/audit_pack/audit_sheet.jsonl

# 4) 若复核结论与初评存在分歧，必须在 revisions.jsonl 登记明确裁决（改判或维持原判及理由；初评原件逐字节不变）
.venv/bin/python -m evals.blind_eval record-revision \
  --blind-dir <blind_work_dir> --blind-id B-005 --revised-label strict --reason "复核原件确认出处完整，由 partial 改判 strict"

# 5) 负责人确认锁定终评（自动核验全部抽查已填写且全部分歧已裁决）并揭晓（禁止二次揭晓覆盖）
.venv/bin/python -m evals.blind_eval lock-final --blind-dir <blind_work_dir> --owner-confirm
.venv/bin/python -m evals.blind_eval reveal \
  --run-dir <isolated_run_dir> --blind-dir <blind_work_dir> --items <frozen_public_test.jsonl> --owner-confirm
```

---

## 三、输入上界估算依据、定点数预算与请求分类统计

### 3.1 保守输入上界与 256 封装余量说明

- 在字节级 BPE 分词器下，严格纯文本 UTF-8 字节序列最多产生 `1 token / byte`；`estimate_input_upper_bound` 仅接受纯文本 `{role, content}` 消息列表，遇非文本/未知键直接以 `cannot_bound_*` 零发送拒发。
- `WRAPPER_OVERHEAD_TOKENS = 256` 是覆盖角色头、BOS/EOS 与 `response_format` 系统封装的**工程估算余量**，并非供应商精确 token 计数；因此无法给出可信上界时不允许实跑，且响应返回后仍在 `after_receive` 严格复核 `prompt_tokens <= approved_input_upper_bound` 与 `completion_tokens <= max_tokens`，一旦越界立即保留 `raw_usage` 与未知预留并停发。
- 按草案示例（`approved_input_upper_bound = 32768`，`miss = 1.0`，`output = 4.0`）：改写（`600`）= `0.035168` 元；首答（`3000`）= `0.044768` 元；截断重试（`4500`）= `0.050768` 元。

### 3.2 请求分类统计口径

每笔真实发送请求在 `ledger_pending.jsonl` 与 `ledger_settled.jsonl` 中按实际角色与请求体精确标记 `call_kind`（并在揭晓汇总中按路径 A / C / 合计列出，强制断言分项之和等于总发送次数）：
- `query_rewrite`：C 路径现场查询改写；
- `answer_initial`：A / C 首轮回答生成；
- `format_retry`：因坏 JSON / 截断触发的内置格式重试（`temperature=0.2`）；
- `supplement_answer`：C 路径补检索后的二次回答（`SYSTEM_V1_SHORT`）；
- `targeted_rewrite`：C 路径 V2/V3 核验告警触发的定向重写。

---

## 四、常见故障排查速查

| 现象 / 错误 | 根因与核查位置 | 处置方式 |
|---|---|---|
| `授权标识 ... 已绑定其他运行目录` | 同一 `authorization_id` 曾开启过运行 | 禁止换目录重开；先在原目录运行 `status`，或由负责人另行签署新授权 |
| `代码工作区存在未提交改动` | `app/`、`evals/` 等存在未提交修改 | 确认提交与工作区洁净并与 `expected_commit`（完整 40 位）完全一致 |
| `prompt_tokens_exceeded_upper_bound` / `total_tokens_mismatch` / `unexpected_finish_reason` | 供应商返回异常用量或非 `stop`/`length` 结束原因 | 已自动停止下一次请求；核对 `ledger_settled.jsonl` 中的 `raw_usage` 与供应商账单 |
| `formal_rewrite_failed` / `formal_generation_failed` | C 改写坏 JSON 或 A/C 格式重试后仍失败 | 已单列 `slots_failed.jsonl` 并止损，绝不混入可判 `strict` 的完成记录 |
| `completion_unverified` / `post_index_digest_mismatch` | 缺少 `run_status_latest.json`、末次索引变化或账本/计时被改 | 禁止导出或揭晓；排查索引变动或文件完整性 |
| `抽查项 ... 缺少合法复核标签` / `存在分歧但尚未` | 未完成全部 `min(10, 2N)` 份独立复核，或分歧未登记裁决 | 通过 `grade-audit` / `import-audit` 补齐复核，并对分歧项执行 `record-revision` 后再 `lock-final` |
| `揭晓结果已存在，禁止二次揭晓覆盖原结果` | 目标 `blind_dir` 已生成 `owner_detail.json` / `sanitized_summary.*` | 保留原揭晓文件只读存档，禁止覆盖 |

---

## 五、测试、独立反例复跑与干净公开副本 CI 汇总

| 验证项 | 命令 / 环境 | 结果 | 脱敏日志（Git 忽略） |
|---|---|---|---|
| Codex 首审 + 二审独立反例（新隔离副本全量复跑） | `/tmp/cpa-formal-r2-replay` 运行首审 26 项 + 二审 22 项（原始只读目录未修改） | **48 passed, 0 failed**（1.63s；其中二审 `test_failed_registry_resume` 按替身注入方式测试注册缺失并断言 `sent == 0`） | `out/t16-formal-evidence/codex-r2-replay.log` |
| 正式评测保护 + 单轮全量专项 | 一次性临时 PostgreSQL 运行 `pytest tests/test_formal_eval.py tests/test_single_turn.py -v` | **34 passed, 0 failed, 0 skipped**（11.99s） | `out/t16-formal-evidence/formal-and-single-turn-r2.log` |
| 干净公开副本离线 CI | 排除 `.env`/`evals/private`/`raw`/`data`/`out` 的副本（`/tmp/cpa-formal-r2-ci`）+ 一次性临时 PostgreSQL 运行 `python -m scripts.public_ci` | **705 passed, 1 skipped, 0 failed**（25.54s；仅保留允许跳过的 `tests/test_s5_eval.py:542`，临时库与副本已清理） | `out/t16-formal-evidence/public-ci-r2.log` |

---

## 六、已知限制与未验证事项

1. **真实环境未验证**：尚未连接真实 E48 独立公开索引计算其真实 `single_turn_index_v2` 摘要，未核验本机真实 BGE-M3 权重，未向 DeepSeek 官方 API 发送任何真实请求；全部结果基于离线合成库与模拟 HTTP 响应。
2. **账单实付核对**：本地定点数账本按授权单价与接口返回 `usage` 约束和结算，不能替代供应商官方账单，`provider_bill_rmb` 在揭晓汇总中显式留空待负责人对账。
3. **本机注册锁边界**：`AuthRegistryLock` 为单机本地防误用机制，无法防范跨主机执行或人工删除本地注册目录的行为，仍须配合供应商账号配额与流程审批。
4. **极端进程强杀边界**：进程在 `httpx.post` 发出 TCP 数据后、写 `ledger_settled.jsonl` 前被 `SIGKILL`，必然留下 `unsettled_pending_requests`；系统按设计拒绝自动重放，保留请求序号与预留额交由负责人对照供应商后台确认。
5. **未重跑浏览器矩阵**：本轮未改动 `app/static/index.html`、`app/main.py`、`app/llm.py` 或多轮路径，既有 Chrome 159 实测结论沿用上轮验收记录。
