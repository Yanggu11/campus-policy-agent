"""所有配置从环境变量读（docker compose 里由 .env 注入），代码里不写死任何地址或密钥。"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 事实库：PostgreSQL + pgvector，见 docs/decisions/001
    database_url: str = "postgresql://campus:campus@localhost:5433/campus"

    # 原始文档放在仓库外面（manifest.csv 所在的文件夹），只读挂载进容器
    docs_dir: Path = Path("/data/docs")

    # 是否加载非公开文档（manifest 里 status=private_local）。
    # 本地实例可以打开；对外演示的实例必须是 False（手册 B-9 第 5 条）。
    include_private: bool = False

    # 多语种向量模型（本地运行，内网文档不发给外部 API）。维度要和 db/init.sql 里 vector(1024) 一致
    embedding_model: str = "BAAI/bge-m3"

    # 大模型（OpenAI 兼容接口），查询改写和回答生成共用。
    # 查询改写只发送用户问题和术语表；回答生成会发送检索到的原文片段（含非公开文档，见 docs/decisions/005）。
    # 没有 key 时：查询改写只用术语表，回答生成只返回检索到的原文
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-v4-flash"
    deepseek_base_url: str = "https://api.deepseek.com"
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


settings = Settings()
