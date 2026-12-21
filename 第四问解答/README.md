# 第四问 · 新闻向量白化与降维

复现 [Su 等（2021）原文表 1](https://arxiv.org/pdf/2103.15316) 中 BERT-base 的 target 实验思路。按[作者 demo.py](https://github.com/bojone/BERT-whitening/blob/main/demo.py) 的协方差分解与归一化步骤，用 NumPy 重写向量变换。STS-B 数值取自原文，实际运行数据为 MIND-small 的 development 样本。

## 运行

在项目根目录执行，依赖现有虚拟环境中的 numpy、scipy、pandas 和 pyarrow。

~~~sh
.venv/bin/python 第四问解答/whitening.py
~~~

1. 按 data/news_embedding_index.tsv 的 news_id 查 row，读取 data/news_embedding.npy。使用 数据预处理/输出/development/history_detail.parquet 和 特征工程第二版/输出/development/model_features_v2_full.parquet。
2. 分别评价 11 月 11、12、13 和 14 日。每次用 9 日至前一日候选和历史中的去重新闻拟合变换。原文使用目标集全部无标签句子，本实验按日期限制拟合范围。
3. 对比原始、中心化、PCA 128 维、白化 381 维和白化 128 维。对协方差做 SVD，舍去奇异值不超过最大奇异值乘以维数和机器精度的方向。程序检查归一化前白化样本的协方差为单位阵。
4. 新闻逐条归一化，取完整历史均值与候选的余弦。复算原始分数并与第一问核对，误差容限 0.000002，基准使用原表分数。调用 第二问解答/ranking.py 的 evaluate 处理并列和展示内评价。前三日等权平均，14 日单列。

## 输出

- [对照结果](输出/对照结果.csv) 给出每日 nDCG@5、三折均值和留出日相对基准的绝对差。
- [逐日指标](输出/逐日指标.csv) 给出拟合新闻数、展示数、AUC、MRR、nDCG@5 和 nDCG@10。
- 展示得分（本地文件） 每次展示一行，按 source 和 impression_id 定位。
- [论文段落](../report/problem4.tex) 由 report/main.tex 引入。原文表 1 的 Spearman 分数除以 100 后列示。
