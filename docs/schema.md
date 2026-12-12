# 条款 Schema（v0.1 设计）

> 2026-12-04 · 选型理由见 [decisions/001](decisions/001-clause-unit-and-storage.md)
> 原则：**数据库是事实来源，向量索引只负责召回候选**。命中以后一律回数据库取原文，并检查有效性和访问级别。

## 1. 先看真实文档长什么样

| 文档类型 | 例子 | 结构 | 能不能靠编号切 |
|---|---|---|---|
| 正式规章 | ECL 学业规章 | 编（Titre 1–6）→ 条（Article 1–3，**只有前两编有**）→ 不编号的小标题（例：Rattrapages）→ 条目列表；附件 1–4 | 不能，第 3–6 编没有条号 |
| 手册 | 国际学生欢迎手册 | 编号章节 1.1、2.4… | 能 |
| 网页 | 学生站点 Scolarité | 折叠面板，每个面板一个 `h4` 标题 | 靠 HTML 标签 |
| 表格类 | 校历、课程手册 | 一页里法英对照，信息在表格行里 | 按行或按块 |
| 幻灯片 | 选修课选课规则 | 一页一个主题 | 按页 |

结论：**不假设有条号**。统一用"章节路径"表示位置，有编号就记下编号，没有就只用标题。

## 2. 数据模型

```
document_family ──< document_version ──< section（树）──< chunk ──── embedding
   同一份文档           某个版本的文件          编/条/小标题        检索单元       向量（可重建）
```

### document_family（同一份文档的所有版本）

| 字段 | 类型 | 说明 |
|---|---|---|
| family_id | text PK | 例：`ecl-reglement-etudes` |
| title | text | 规范名称 |
| publisher | text | ECL / ENSCL / IG2I / ITEEM / International Office … |
| doc_kind | text | regulation / guide / webpage / handbook / calendar / slides |

### document_version（一个具体文件，对应 manifest 的一行）

| 字段 | 类型 | 说明 |
|---|---|---|
| doc_id | text PK | manifest 里的 `cl-NNN` |
| family_id | text FK | |
| lang | text | fr / en / fr+en |
| translation_of | text FK | 另一种语言版本的 doc_id（manifest 的 pair_id） |
| version_label | text | `2026-27`、`v0.2` |
| effective_from / effective_to | date | 文件或官方写明的生效区间；不知道就留空 |
| validity | text | active / archived / unknown |
| academic_year | text | 文件对应的学年，例：`2026-27`（2026-12-12 加） |
| issued_on | text | 文件自己的日期，可以只到年或年月（2026-12-12 加） |
| version_status | text | 这一行版本信息有没有经本人确认：manifest / proposed / confirmed（2026-12-12 加，迁移 002） |
| confidence | text | high / medium / low（同上） |
| checked_at | date | validity 的核对日（同上） |
| basis | text | 判断依据，一句话（同上） |
| access | text | **public / private**（private = 只在本地用） |
| source_url | text | 公开网址；内网填 `ENT` |
| local_path, sha256 | text | 原文件位置和哈希 |
| fetched_at | date | 下载日期 |

### version_supersedes（取代关系，2026-12-12 由单列改成表）

| 字段 | 说明 |
|---|---|
| doc_id | 新版本 |
| supersedes | 被它取代的旧版本；一份新版本可以取代多份 |
| status | 这条关系是否经本人确认：manifest / proposed / confirmed。版本感知检索只对 confirmed 做硬处理（拿掉旧版），proposed 只降序、加说明（迁移 002） |

版本字段（族、翻译、学年、日期、状态、确认状态、依据、取代关系）的唯一来源是文档收集文件夹里的 `versions.csv`，由 `python -m app.versions apply` 写入；入库只写内容。规则见 [version-chain.md](version-chain.md)。公开文档的这部分信息由 `python -m app.versions export-public` 导出到仓库的 `metadata/`，供公开评测复现。

### schema_migration（已执行的迁移）

`db/migrations/` 里的脚本按文件名顺序执行，执行过的记在这里（`name`、`applied_at`）；`python -m app.versions migrate` 只执行还没记的。新建数据库用 `db/init.sql`，它已经包含全部迁移的结果，并把迁移都记为已执行。

### section（章节树）

| 字段 | 类型 | 说明 |
|---|---|---|
| section_id | text PK | `{doc_id}#{路径编码}`，例：`cl-112#t3/rattrapages` |
| doc_id | text FK | |
| parent_id | text FK | 根节点为空 |
| level | int | 0 = 文档，1 = 编，2 = 条或小标题，3 = 更细 |
| kind | text | titre / article / heading / annex / page / table / faq_item |
| number | text | `Titre 3`、`Article 2`、`2.4`；没有就空 |
| heading | text | 原文标题 |
| path | text[] | 从根到这里的标题，例：`["Titre 3 : Contrôle des aptitudes…", "Rattrapages"]` |
| page_start / page_end | int | PDF 页码；网页为空 |

### chunk（检索单元，引用到这一层）

| 字段 | 类型 | 说明 |
|---|---|---|
| chunk_id | text PK | `{section_id}:{序号}` |
| section_id | text FK | |
| text | text | 原文，去掉页眉页脚 |
| lang | text | 这段的实际语言（法英对照文档里逐段判断） |
| char_count | int | |
| scope | jsonb | 适用范围：`{"school":["ECL"],"year":["G2"],"programme":["double_degree"],"eu":null}`；规则见第 4 节 |
| content_hash | text | 用来判断两个版本之间这段有没有变 |

### embedding

| 字段 | 说明 |
|---|---|
| chunk_id, model | 联合主键；换模型时整表重建 |
| vector | pgvector |

## 3. 切分规则

1. **按结构切，长度兜底**：一个 chunk 不跨 section；section 太长就按段落拆，每块 300–800 字符，相邻块重叠一句；单个段落超过 800 字符就按句子硬切。
2. **标题进正文**：chunk 文本前面加上它的 `path`，例如 `[Titre 3 › Rattrapages] En cas de non-validation…`。文枢踩过坑：标题不进正文，"补考"这种词就检索不到。
3. **去掉页眉页脚，按出现频率判断**：把数字换成占位符后，在一半以上页面都出现的行就是页眉页脚（学业规章里是"École Centrale de Lille"和"9/19"这种页码）。不要只靠正则，页眉不一定带页码。
4. **PDF 标题按字体识别，不按文字长短猜**：用 pdfplumber 读每行的字号和是否粗体。学业规章里 14 号粗体 = 编，11 号粗体 = 条或小标题。每份文档的字号对应关系在入库时自动统计（出现次数少、字号大、粗体的行是标题）。
5. **编号文档用目录校验**：欢迎手册这类有目录的，先读目录里的编号和标题，正文里只认目录中出现过的标题。否则邮编"62300 Lens"会被当成章节号。
6. **图示类附件整体保留**：流程图、示意图提取出来是碎片，不再往下拆标题，整页作为一个 `kind=figure` 的 section，只存一个 chunk（v0.1 检索价值低，可以不建向量）。
7. **列表跟着上一句**：`•` 开头的条目和引出它的那句话放在同一个 chunk 里。
8. **表格按行，带表头**：校历每一行（"G2 / 秋季学期 / 开课 01/09/2026"）、学业规章附件 4 评分表的每一档（A+、A、B…）各成一个 chunk，前面加上表头。
9. **法英对照的文档**：同一页里的法语和英语分别判断语言，各自存 chunk，再用 `translation_of` 关联。
10. **网页**：每个 `h4` 折叠面板是一个 section。

### 试切结果（2026-12-04，临时脚本，不进仓库）

| 文档 | 第一版规则的问题 | 改进后 |
|---|---|---|
| 学业规章 cl-112 | 页眉"École Centrale de Lille"被当成小标题，抢走正文，"Rattrapages"一节切出 0 段；附件流程图拆出上百个假标题；评分表每行被当成标题 | 规则 3、4、6、8：字体识别出第 8–12 页 16 个标题，无误判 |
| 欢迎手册 cl-050 | 邮编被当成章节号；最长 chunk 1136 字符 | 规则 5、1 |
| 学生站点 cl-070 | 无问题：12 个面板 → 12 段，长度中位数 284、最长 435 字符 | — |

### 正式实现（2026-12-05，代码在 `app/ingest/`）

运行：`uv run python -m app.ingest --docs-dir <文档收集文件夹> --preset v0.1 --include-private`，输出 `out/parsed.jsonl`（git 已忽略）。

v0.1 范围（学业规章 + 学生站点 16 个中英法页面）：17 份文档 → 250 个章节 → 310 个 chunk，长度中位数 435 字符。另外用全部 65 份公开文档跑过一遍，没有报错。

实现时比设计多出来的规则：

| 规则 | 为什么加 |
|---|---|
| 页眉页脚只在**每页开头 2 行和末尾 2 行**里找 | 单元测试发现：只按频率判断，"Paragraphe 2 de la page 1/2/3"这种只差数字的正文也会被删 |
| 整页空格字符少于字母数的 10% 时，按字号比例（0.15）判断词间空格；其余页面用 pdfplumber 默认值。旋转的字仍按默认规则抽 | 课程和交换项目 PDF（cl-040~049）里没有空格字符，词间只靠约 2.7pt 的空隙，默认 3pt 的阈值把整行粘成 `DisciplineElectives(24ECTS)`；对所有页一律用比例，又会把字距拉宽的标题拆成 G U I D E |
| 抽取前先 `dedupe_chars` 去掉重叠的重复字 | 伪粗体把同一个字在同一位置画两遍，抽成 `CChhaalllleennggeess` |
| 抽取前先去掉中心落在页面外的字；线框不去 | 排版时被裁掉的文字还留在 PDF 里，坐标在页面外，读者看不到却被抽出来（欢迎手册 cl-050 第 19、29、30 页共 1,487 个字符：路线说明的法语版、地图上的地址标签，画在页面下方或左侧；渲染核对过，没有一个压在可见内容上）。线框要留着：cl-097 有表格边线画到页面外，去掉后认不出表格 |
| 表格用 pdfplumber 的 `find_tables` 识别（至少 3 行 3 列），表格区域的文字不再按普通行读；整张表成为 `kind=table` 的章节，一行一个 chunk，格式 `表头: 值 \| …` | 学业规章附件 4 的评分表：每个等级（A+ … J）一块，能直接回答"A+ 是多少分" |
| 网页里含标题的块只当容器，继续往里拆 | 学生站点法语版有一个没闭合的 `<p>` 把整页包了进去，标题全被吞掉 |
| `<main>` 里的字不到整页 30% 时改用 `<body>` | 主站法语版"Venir étudier"的 `<main>` 提前闭合，只剩 67 个字符 |
| 网页标题层级按"这一页用到的最高一级"定 | 学生站点只有 h4，应当是并列的 1 级，而不是都挂在第一个 h4 下面 |
| 连续两个文字相同的标题只留一个 | 主站同一个标题会渲染两次（适配手机） |
| 站点里一半以上页面都有的文字块当模板去掉（页面少于 4 个不判断） | 每页末尾的全站导航文字 |

2026-12-05 追加的两条（入库全部文档时发现）：

| 规则 | 为什么加 |
|---|---|
| 标题至少含 2 个字母，网址不算标题；排在最前面、只出现在一页上的大字号不参与定级（3 页以上的文档） | 欢迎手册第 4 页信息图的统计数字"154""262"曾被当成 1 级标题，后面整本书都挂在"262"下面 |
| 同页、同字号、中间没有正文的两行标题合并（以冒号结尾的标签式标题除外） | 欢迎手册的章节名折成两行（"Preparing" / "your arrival"） |

全部入库后：105 份文档（公开 65、本地 40）→ 2407 个 chunk。欢迎手册识别出 11 个章节，和目录一致。

### 已知问题（v0.1 先不处理）

- **校历**：日期格子被识别成表格（"1 Sa""2 Di"），产生大量很短的 chunk；页码"2/4"出现在非页边位置时没去掉。校历要单独写解析。
- **纯图片 PDF**（例如恐袭应对指南 cl-092）：没有文字层，要先 OCR。
- **附件里的时间轴图**（学业规章附件 1、2）：图中文字和正文混在一起，可读性一般，但正文规则都在。
- **层级只有两级**：更细的小标题会被拉平成同级（例如"Licences et Masters"下面的几个子项）。
- **页眉判断的边界情况**：如果每页第 2 行都是只差数字的正文，仍会被当成带页码的页眉。
- **PPTX** 还不支持（选修课选课规则 cl-148）。

## 4. 适用范围（scope）怎么填

- 先从文档级继承：ITEEM 的出勤规定 → `school=["ITEEM"]`；学生站点页面 → 全校。
- 再从章节标题补：标题里出现 G1/G2/G3、"double diplôme"、"échange" 就加上对应的值。
- 判断不了就留空，表示"对所有人适用"。v0.1 不追求精确，v1.0 做用户画像时再细化。

## 5. 引用格式（由代码生成，不让模型自己写）

```
[cl-112 · Règlement des études ECL · Titre 3 › Rattrapages · p.9 · v0.2（2026-07-03）]
```

文枢踩过坑：生成和校验两个 Agent 各自约定引用格式（一个用 `[来源1]`，一个要 `[1]`），校验打回重写两次。这里由代码在检索阶段给每个 chunk 编号，模型只能引用编号，最后由代码换成上面的完整引用。

已实现（`app/answer.py`，见[决策 005](decisions/005-cited-answer.md)）：模型返回的编号按第一次出现的顺序重新编号，不存在的编号删掉并给出警告。

## 6. 检索时的硬规则

- 只取 `validity != archived` 的版本；如果只找到 archived，回答里要提醒"可能已过期"。
- 同一个 family 有多个版本时，取 `effective_from` 最新的；新旧版本的同一段内容不同，在答案里说明。
- `access = private` 的内容只在本地实例里出现；对外演示用的实例只加载 public。

## 7. 和 manifest.csv 的对应

| manifest 列 | 去向 |
|---|---|
| doc_id, lang, version, local_path, sha256, downloaded_at, url | document_version 同名或对应字段 |
| pair_id | 第一次生成 `versions.csv` 时作为 translation_of 的初稿；之后以 versions.csv 为准 |
| validity | 同上（validity） |
| effective_date | 同上：多是文件日期，放进 issued_on |
| status | done → access=public；private_local → access=private；exclude_* 和 duplicate → 不入库 |
| title, publisher | document_family（族由 versions.csv 决定） |
| scene | 不入库：只用于收集阶段统计覆盖面，回答时不靠它 |
