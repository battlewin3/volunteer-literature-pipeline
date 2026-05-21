# 志愿文献处理流水线 (Volunteer Literature Processing Pipeline)

中文志愿主题学术文献 PDF → TXT → 清洗 → 关键词提取 → 分类 → 编目全流程处理。

## 流水线阶段

| 阶段 | 脚本 | 说明 |
|------|------|------|
| 1. 收集 | `run_pipeline.py` (stage 1) | 扫描原始数据目录，收集所有 PDF 文件 |
| 2. 提取 | `pdf2txt.py` | PDF → TXT，支持双栏学术版面检测与正确排序 |
| 3. 年份抽取 | `correct_years.py` | 从文本和文件名中抽取文献出版年份 |
| 4. 清洗 | `clean_txt.py` | 7 阶段管道：去页眉页脚、去参考文献、合并断行、去表格碎片等 |
| 5. 分类 | `classify_relevance.py` | 基于关键词的志愿主题相关性评分（高/中/低/不相关） |
| 6. 关键词 | `build_keywords.py` | jieba 分词 + TF-IDF，每篇抽取 5 个主题关键词 |
| 7. 编目 | `run_pipeline.py` (stage 6) | 生成按年份/相关性的 Excel 编目与统计交叉表 |

## 辅助工具

| 脚本 | 说明 |
|------|------|
| `fix_columns.py` | 检测并修复双栏 PDF 的文本交错问题 |
| `utils.py` | 公共工具：停用词加载、年份抽取、PDF 收集 |

## 目录结构

```
├── pdf2txt.py              # PDF 文本提取
├── clean_txt.py            # TXT 清洗管道
├── build_keywords.py       # TF-IDF 关键词抽取
├── classify_relevance.py   # 志愿主题相关性分类
├── correct_years.py        # 年份识别
├── fix_columns.py          # 双栏检测与修复
├── run_pipeline.py         # 主控流水线
├── utils.py                # 公共工具
├── requirements.txt        # Python 依赖
├── data/
│   └── 停用词表.txt         # 中文停用词表
└── 原始数据/                # 源 PDF（不入库）
```

## 安装与运行

```bash
# 安装依赖
pip install -r requirements.txt

# 运行完整流水线
python run_pipeline.py --input-dir 原始数据 --output-dir output --data-dir data --workers 8

# 单独运行各阶段
python pdf2txt.py 原始数据 -o output/raw -w 8
python clean_txt.py --input-dir output/raw --output-dir output/cleaned
python build_keywords.py --input-dir output/cleaned --output-dir output/metadata
python classify_relevance.py --input-dir output/cleaned --output-dir output

# 双栏修复
python fix_columns.py --fix --workers 8
```

## 依赖

- **pdfplumber** ≥ 0.11.0 — PDF 文本提取
- **jieba** ≥ 0.42.1 — 中文分词
- **scikit-learn** ≥ 1.3.0 — TF-IDF 向量化
- **openpyxl** ≥ 3.1.2 — Excel 编目输出
- **numpy** ≥ 1.24.0 — 数值计算
- **tqdm** ≥ 4.66.0 — 进度条
