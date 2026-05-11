# SemantiScope

## 页面概览

SemantiScope 是一个可交互的工业级语义表示与对比分析系统，面向文本理解、语义检索原型验证和表示学习教学演示。系统把 TF-IDF、LSA、Word2Vec、GloVe、FastText 与句向量均值池化整合到同一个 Streamlit 工作台中，支持粘贴英文语料、实时训练局部模型、切换算法参数并观察语义空间变化。

![TF-IDF 与 LSA 页面](assets/screenshots/01-tfidf-lsa.png)

![Word2Vec 相似词查询页面](assets/screenshots/02-word2vec.png)

![GloVe 词类比页面](assets/screenshots/03-glove-analogy.png)

![FastText 与 Sent2Vec 页面](assets/screenshots/04-fasttext-sent2vec.png)

## 核心能力

- 传统统计表示：按句切分英文语料，计算 TF-IDF 矩阵，输出权重最高的 5 个关键词。
- LSA 语义投影：基于 CountVectorizer 的文档-词矩阵，使用 TruncatedSVD 将词汇投影到 2D 空间。
- Word2Vec 对比训练：支持 CBOW 与 Skip-Gram 两种训练架构，提供上下文窗口和向量维度配置。
- GloVe 类比实验：提供 `A - B + C` 词类比计算器和两词余弦相似度评分。
- FastText OOV 测试：对比 Word2Vec 的未登录词失败与 FastText 的子词推断能力。
- Sent2Vec 简化实现：使用 FastText 词向量均值池化生成句向量，并计算句子级余弦相似度。

## 技术栈

- Python 3.9+
- Streamlit
- gensim
- scikit-learn
- nltk
- pandas / numpy
- plotly

## 本地运行

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

启动后访问 Streamlit 输出的本地地址，通常是 `http://127.0.0.1:8501`。

## GloVe 模型说明

为保证项目在普通网络环境下也能快速打开，GloVe 标签页默认使用一个轻量演示向量空间，能够稳定展示 `king - man + woman -> queen` 等类比关系。若需要使用真实预训练模型，可在页面中打开 `Load online glove-twitter-25 model` 开关，系统会通过 `gensim.downloader` 加载并缓存 `glove-twitter-25`。

## 交付文件

- 核心应用：[app.py](app.py)
- 依赖清单：[requirements.txt](requirements.txt)
- 展示页面：[docs/overview.html](docs/overview.html)
- 项目说明 PDF：[reports/SemantiScope_Project_Report.pdf](reports/SemantiScope_Project_Report.pdf)
- 截图脚本：[scripts/capture_screenshots.cjs](scripts/capture_screenshots.cjs)
- 报告生成脚本：[scripts/generate_report.py](scripts/generate_report.py)

## 生成截图与报告

在 Streamlit 服务运行时执行：

```bash
NODE_PATH=/Users/sunnyxia/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules \
/Users/sunnyxia/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node scripts/capture_screenshots.cjs

.venv/bin/python scripts/generate_report.py
```

## 项目结构

```text
.
├── app.py
├── requirements.txt
├── README.md
├── assets/
│   └── screenshots/
├── docs/
│   └── overview.html
├── reports/
│   └── SemantiScope_Project_Report.pdf
└── scripts/
    ├── capture_screenshots.cjs
    └── generate_report.py
```
