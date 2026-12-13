# 大模型配置历史

每次实验用的是哪家、哪个模型、什么参数。12-13 以后的结果文件里 `summary.llm` 会自动写明，这里记以前的和几次切换。

## 12-13 以前（E1–E22）

| 环节 | 供应商 | 模型名 | 思考模式 | 其他 |
|---|---|---|---|---|
| 查询改写 | DeepSeek | `deepseek-v4-flash` | 不传参数（默认开） | max_tokens 600，超时 8 秒，温度 0 |
| 回答生成 | DeepSeek | `deepseek-v4-flash` | 不传参数（默认开） | max_tokens 3000，格式错误重试时 ×1.5、温度 0.2，超时 40 秒 |
| 评判 | DeepSeek | `deepseek-v4-flash` | 不传参数（默认开） | max_tokens 8000，截断时 12000，超时 240 秒 |

- 评判的用量没有记录。改写缓存只按问题存，没有记录提示词版本（12-10 改过一次提示词）。
- 12-13 查官方文档：`deepseek-v4-flash` 已下线。旧名字还能调用，但由 DeepSeek-V4.1-Flash-1017 回答，所以**以前的结果没法逐字复现**。
- 以前的改写缓存保留为 `legacy-deepseek-v4-flash`。要和以前的检索数字对比时加 `--rewrite-cache legacy`。

## 12-13 起

- DeepSeek 的默认模型名改成 `deepseek-flash`（官方现在的名字，目前由 V4.1-Flash-1017 回答）。
- 三个环节可以分别配置，见 [决策 008](decisions/008-llm-cost.md)。
  - `LLM_PRESET=formal`：三个环节都用 DeepSeek，正式评测用这个。
  - `LLM_PRESET=dev`：三个环节都用千问 `qwen3.7-flash`，日常开发用这个。
- 结果文件里同时记两样：请求的模型名（`request_model`），和接口实际返回的模型名（`model`）。
- 12-13 首审后：千问白名单只留 `maas.qianwenaiapi.com`（本人授权的千问 AI 平台），去掉了阿里云百炼的地址（本人确认不加回）。
- 容器（`/ask`）的预设改由 `API_LLM_PRESET` 决定，默认 `formal`；`.env` 的 `LLM_PRESET` 只影响宿主机上的评测。容器的 `DEEPSEEK_MODEL` 默认值从 `deepseek-v4-flash` 改成 `deepseek-flash`。
- 补评（`evals.rejudge_failed`）沿用原结果文件记录的评判配置；12-13 以前的文件没有记录，按 `deepseek-v4-flash`（默认思考）补评。
