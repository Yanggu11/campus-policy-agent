"""解析结果的数据结构，字段和 db/init.sql 的 section、chunk 表一一对应。"""
from dataclasses import dataclass, field


@dataclass
class Line:
    """PDF 里的一行文字，带上判断标题要用的排版信息。"""
    page: int
    text: str
    size: float = 0.0   # 这一行的主要字号
    bold: bool = False  # 这一行大部分字符是粗体
    table: list[list[str]] | None = None  # 不为空时，这一"行"代表整张表格（第一行是表头）
    top: float = 0.0    # 原始版面纵坐标（多栏排版分块用；普通行可为 0）
    bottom: float = 0.0
    column: str | None = None  # 多栏页行标记：L/R 栏内行，F 跨栏整行；普通页为 None


@dataclass
class Section:
    section_id: str
    doc_id: str
    parent_id: str | None
    level: int                      # 0 = 文档根，1 = 编/附件，2 = 条或小标题
    kind: str                       # root / titre / article / heading / annex / figure / faq_item
    heading: str
    path: list[str]                 # 从根到这里的标题
    number: str | None = None       # 'Titre 3'、'Article 2'；没有就空
    page_start: int | None = None
    page_end: int | None = None
    text: list[str] = field(default_factory=list)  # 正文行，切 chunk 用，不入库
    layout_block: bool = False  # 同一张分栏海报上的版块，可用该页标识核对适用范围


@dataclass
class Chunk:
    chunk_id: str
    section_id: str
    seq: int
    text: str                       # 开头带 [章节路径]
    lang: str
    char_count: int
