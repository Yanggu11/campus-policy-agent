"""向量模型：把文字变成向量。用本地模型（默认 BGE-M3），非公开文档的内容不发给任何外部 API（手册 B-9 第 5 条）。

为什么选 BGE-M3：多语种（中 / 英 / 法都在训练语料里），同一个意思的中文问题和法语原文会落在相近的位置，
这正是 BM25 做不到的"跨语言"；输出 1024 维，最长支持 8192 个 token，chunk 不会被截断。
"""
from functools import lru_cache
from typing import Protocol


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer   # 延迟导入：没装也不影响其他功能和测试
        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        # normalize：向量长度统一成 1，余弦相似度就等于点积，和 pgvector 的 <=> 余弦距离对应
        return self.model.encode(texts, batch_size=16, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 100).tolist()


@lru_cache(maxsize=1)
def get_embedder(model_name: str) -> Embedder:
    """模型加载要十几秒，进程里只加载一次。"""
    return SentenceTransformerEmbedder(model_name)


def to_pgvector(vec: list[float]) -> str:
    """pgvector 接受 '[0.1,0.2,…]' 这种文本格式，省得再装一个适配库。"""
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
