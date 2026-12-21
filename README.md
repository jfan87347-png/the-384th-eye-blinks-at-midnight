# MIND-small 新闻排序与跨日模型选择

[最终论文](report/main.pdf) · [论文源文件](report/main.tex)

## 数据和特征

仓库包含四问代码、论文和实验汇总。合作者可直接阅读论文或修改 TeX，通过分支和 Pull Request 提交改动。

完整复现需要项目组提供的 MINDsmall_train、MINDsmall_dev 原始目录，以及 data 下的 news_embedding.npy 和 news_embedding_index.tsv。向量版本见 [embedding_metadata.json](data/embedding_metadata.json)。本仓库保留样本编号划分，原始新闻、用户行为、向量和逐展示预测仅在本地使用。

在根目录创建 .venv，运行 .venv/bin/python -m pip install -r requirements.txt，按顺序执行下列 Notebook。
 
| 顺序 | 入口 | 产物 |
|---|---|---|
| 1 | [数据预处理](数据预处理/01_数据预处理.ipynb) | 新闻、展示、历史与候选明细 |
| 2 | [基础特征](特征工程/02_特征工程.ipynb) | [33 个基础字段](数据预处理与特征构建说明.md) |
| 3 | [第二版特征](特征工程第二版/03_第二版特征工程.ipynb) | [补充 42 个字段](特征工程第二版/第二版补充特征构建说明.md)，合计 75 个 |

首次构建时在第三个 Notebook 设置 REBUILD=True。两套主表各 1,181,137 行，由脚本在本地导出 CSV 和 Parquet。

## 四问与结果

| 章节 | 实验 | 主要输出 |
|---|---|---|
| 第一问 | 新闻聚类、余弦相似度与点击率、余弦排序 | [主题](第一问解答/主题统计含名称.csv) · [分箱](第一问解答/论文区间点击率.csv) · [每日基准](第二问解答/模型/结果/余弦基准逐日指标.csv) |
| 第二问 | 三折滚动验证、完整与末五条历史、14 日复核 | [锁定参数](第二问解答/模型/结果/滚动锁定.csv) · [配对比较](第二问解答/模型/结果/余弦基准配对比较.csv) · [特征贡献](report/q2_single_features.csv) |
| 第三问 | 按展示抽样与模型调整 | [运行说明](第三问解答/第二版/README.md) · [调整前后](第三问解答/第二版/第二阶段/结果/调整前后汇总.csv) |
| 第四问 | 向量白化与降维 | [复现步骤](第四问解答/README.md) · [对照结果](第四问解答/输出/对照结果.csv) |

## 复现命令

在项目根目录运行。第二问按已有文件跳过训练。完整重训前请先将第二问解答/模型/结果移至仓库外备份，再执行下列命令。仅编译论文时可直接从 cd report 开始。

~~~bash
.venv/bin/python 第一问解答/elbow.py
.venv/bin/python 第一问解答/analysis.py
bash 第二问解答/run.sh
bash 第三问解答/run.sh v2
bash 第三问解答/run2.sh v2
.venv/bin/python 第四问解答/whitening.py
~~~

第一问的余弦排序与第二问共用模型/cosine_baseline.py。执行下列命令可重新生成论文图表和统计结果。第一问投影默认读取已保存的坐标，重新聚类后可给 q1_semantics.py 加 --project。

~~~bash
for script in report/*.py; do .venv/bin/python "$script" || exit 1; done
cd report
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
~~~

正文表格写在 TeX 文件中，改变实验设置后需同步更新。当前项目使用 macOS、XeLaTeX 和本地 .venv 环境，Python 依赖见 [requirements.txt](requirements.txt)。
