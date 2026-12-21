"""在第二问已锁定的逐展示结果上，检验两个用户组的历史收益。"""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
results = root.parent / '第二问解答' / '模型' / '结果'
key = ['seen', 'user_id', 'source', 'impression_id']
parts = {}
for w in ('full', 'last5'):
    data = pd.read_parquet(results / f'{w}_Rank_hold.parquet')
    assert data.groupby(key).seed.nunique().eq(5).all()
    parts[w] = data.groupby(key)['nDCG@5'].mean()
wide = pd.DataFrame(parts)
assert len(wide) == 6049 and not wide.isna().any().any()
wide['gain'] = wide.full - wide.last5
rng = np.random.default_rng(2026)
def draw(df):
    by = df.groupby(level='user_id')
    sums, counts = by.sum().values, by.size().values
    rep = []
    for _ in range(20000):
        idx = rng.integers(len(counts), size=len(counts))
        rep.append(sums[idx].sum(0) / counts[idx].sum())
    return np.array(rep)

rows = []
def record(name, estimate, rep):
    for k, col in enumerate(wide):
        lo, hi = np.quantile(rep[:, k], [.025, .975])
        lo99,hi99 = np.quantile(rep[:, k], [.005,.995])
        stars = '**' if lo99*hi99>0 else ('*' if lo*hi>0 else '')
        rows.append([name, col, estimate[k], lo, hi, lo99, hi99, stars])

seen, unseen = wide.loc[True], wide.loc[False]
assert not set(seen.index.get_level_values(0)) & set(unseen.index.get_level_values(0))
a, b = draw(seen), draw(unseen)
record('seen', seen.mean().values, a)
record('unseen', unseen.mean().values, b)
record('seen - unseen', (seen.mean()-unseen.mean()).values, a-b)
record('all', wide.mean().values, draw(wide))
out = pd.DataFrame(rows, columns=['group','metric','mean','lo','hi','lo99','hi99','stars'])
out.to_csv(root/'q2_user_bootstrap.csv',index=False,encoding='utf-8-sig')
print(out.round(5).to_string(index=False))
