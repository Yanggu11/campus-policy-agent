"""所有配置从环境变量读（docker compose 里由 .env 注入），代码里不写死任何地址或密钥。"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 事实库：PostgreSQL + pgvector，见 docs/decisions/001
    database_url: str = "postgresql://campus:campus@localhost:5433/campus"

    # 单独配置问答记录库。未设置时关闭记录和反馈。
    feedback_public_url: str = ""
    feedback_private_url: str = ""

    # 原始文档放在仓库外面（manifest.csv 所在的文件夹），只读挂载进容器
    docs_dir: Path = Path("/data/docs")

    # 是否加载非公开文档（manifest 里 status=private_local）。
    # 本地实例可以打开；对外演示的实例必须是 False（手册 B-9 第 5 条）。
    include_private: bool = False

    # 多语种向量模型（本地运行，内网文档不发给外部 API）。维度要和 db/init.sql 里 vector(1024) 一致
    embedding_model: str = "BAAI/bge-m3"

    # 大模型（OpenAI 兼容接口）。查询改写、回答生成、评判三个环节分开配置，见 docs/decisions/008-llm-cost.md。
    # 只允许 app/llm.py 白名单里的供应商（DeepSeek、千问），两家都可以接触非公开文档（12-13 确认），其他一律拒绝。
    # 查询改写只发送用户问题和术语表；回答生成和评判会发送检索到的原文片段（含非公开文档，见 docs/decisions/005）。
    # 没有 key 时：查询改写只用术语表，回答生成只返回检索到的原文
    deepseek_api_key: str = ""
    qwen_api_key: str = ""
    # 12-13 起默认模型名是 deepseek-flash。之前的实验用的是 deepseek-v4-flash：官方已下线，
    # 旧名字现在由 V4.1-Flash-1017 代答，历史结果无法逐字复现（配置记录见 docs/llm-config-history.md）
    deepseek_model: str = "deepseek-flash"
    deepseek_base_url: str = "https://api.deepseek.com"
    qwen_model: str = "qwen3.7-flash"
    qwen_base_url: str = "https://maas.qianwenaiapi.com/compatible-mode/v1"

    # 环节的默认供应商：formal = 三个环节都用 DeepSeek（正式评测；/ask 也默认用它），dev = 都用千问（日常开发）
    llm_preset: str = "formal"
    # 单独改某个环节（空着就跟 llm_preset 走）。provider：deepseek / qwen；model：空着用该供应商的默认模型；
    # thinking：空着跟 llm_preset 走（dev 的改写关思考，其余不传参数）；default（不传参数，两家默认都开思考）/ on / off
    rewrite_provider: str = ""
    answer_provider: str = ""
    judge_provider: str = ""
    rewrite_model: str = ""
    answer_model: str = ""
    judge_model: str = ""
    rewrite_thinking: str = ""
    answer_thinking: str = ""
    judge_thinking: str = ""
    judge_timeout: float = 240.0
    rewrite_timeout: float = 8.0
    answer_timeout: float = 40.0
    answer_max_tokens: int = 3000      # 含模型推理占用的 token，太小时回答会是空的（要看适用范围后推理变长，1500 不够）
    answer_k: int = 6                  # 给大模型看几条检索结果
    verify_v1: bool = True             # Verifier V1：充分性判断 + 不够时补检索一次（docs/verifier-design.md）
    verify_retry: str = "all"          # 补检索策略：all（partial、none 都补）/ none（只在 none 时补）/
                                       # key（none 补；partial 只在缺的是所问的独立事项或关键条件时补）
    verify_short_retry: bool = True    # 补检索后第二次生成用短提示（12-12 采用：质量持平，第二次生成快 1.4 秒，见 decisions/006）
    version_rules: bool = False        # 版本感知检索（app/retrieval/versioning.py）：按 as_of 和问题里的学年标注、补同族版本
    verify_v23: bool = True            # Verifier V2+V3：精确值 / 旧版提醒规则检查，有问题定向重写一次
    verify_condition_align: bool = False  # T12 通用表格条件与版本对齐检查（默认关闭，盲测后由负责人决定是否启用）
    agent_engine: str = "graph"        # 编排引擎：graph（默认，S2 G1 LangGraph 基线图）/ legacy（独立原流程回滚开关）/ agent（S4 G2 可选实验引擎）/ direct（T16 单轮纯向量直答）
    agent_function_calling: bool = False  # T13：在 agent 路径按需启用标准 Function Calling（默认关闭，保留现有结构化路径）
    # T16 单轮纯向量直答（direct）可选索引校验：非空时在执行前比对当前库公开索引摘要，不符直接报错
    single_turn_index_digest: str = ""
    single_turn_strict_profile: bool = False


settings = Settings()
