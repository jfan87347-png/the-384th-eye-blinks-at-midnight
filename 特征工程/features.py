"""低维新闻排序特征。输入明细按展示顺序排列。"""
from pathlib import Path
import sys
from collections import Counter
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from csv_export import export_csv

OUT = Path(__file__).parent / '输出'
KEY = ['source', 'impression_id']
META = KEY + ['split','timestamp','user_id','candidate_position','candidate_news_id','label']
MATCH = ('cosine_similarity sim_max sim_mean sim_std sim_top3_mean sim_last '
         'category_match_ratio subcategory_match_ratio category_seen subcategory_seen '
         'last_category_match news_seen').split()


def load(split):
    folder = ROOT / '数据预处理' / '输出' / split
    return tuple(pd.read_parquet(folder / f'{name}.parquet') for name in
                 ('dim_news','selected_impressions','history_detail','candidate_detail'))


def news_features(news):
    result = news[['news_id','embedding_row','category','subcategory']].copy()
    for field in ('title','abstract'):
        result[field+'_len'] = news[field].map(lambda x: len(x.split()))
        result[field+'_entity_count'] = news[field+'_entities'].map(
            lambda x: len(json.loads(x or '[]')))
    result['has_abstract'] = result.abstract_len.gt(0)
    assert np.array_equal(result.embedding_row, np.arange(len(result)))
    return result


def candidate_features(shows, candidates, news):
    base = candidates.merge(shows[KEY + ['split','timestamp']], on=KEY, validate='m:1')
    base = base.merge(news.rename(columns={'news_id':'candidate_news_id'}),
                      on=['embedding_row','candidate_news_id'], validate='m:1')
    assert len(base) == len(candidates)
    base['hour'] = base.timestamp.dt.hour
    base['weekday'] = base.timestamp.dt.weekday
    base['is_weekend'] = base.weekday >= 5
    groups = base.groupby(KEY, sort=False)
    base['candidate_count'] = groups.category.transform('size')
    base['candidate_category_count'] = groups.category.transform('nunique')
    counts = base.groupby(KEY+['category'], sort=False).category.transform('size')
    base['category_share'] = (counts/base.candidate_count).astype('float32')
    return base


def boundaries(shows, detail, position):
    """用展示键对齐两张明细的起止位置，空历史对应零长度区间。"""
    ids = pd.MultiIndex.from_frame(shows[KEY]).get_indexer(pd.MultiIndex.from_frame(detail[KEY]))
    assert (ids >= 0).all() and (np.diff(ids) >= 0).all()
    offsets = np.r_[0, np.bincount(ids, minlength=len(shows)).cumsum()]
    assert np.array_equal(detail[position], np.arange(len(ids)) - offsets[ids] + 1)
    return offsets


def history_and_matches(shows, history, base, news, window):
    """每次只计算一组候选与历史的相似度矩阵，避免全表笛卡尔积。"""
    if window not in ('full','last5'):
        raise ValueError(window)
    vectors = np.load(ROOT / 'data/news_embedding.npy', mmap_mode='r')
    cats, subs = (pd.factorize(news[k])[0] for k in ('category','subcategory'))
    lengths = news.title_len.to_numpy()
    ho = boundaries(shows, history, 'history_position')
    co = boundaries(shows, base, 'candidate_position')
    hi, ci = history.embedding_row.to_numpy(), base.embedding_row.to_numpy()
    stats = []
    matches = np.zeros((len(base),len(MATCH)), dtype='float32')
    for i in range(len(shows)):
        h = hi[ho[i]:ho[i+1]]
        if window == 'last5':
            h = h[-5:]
        m = len(h)
        if not m:
            stats.append((0,False,0,0,0.,0.,0.))
            continue
        sl = slice(co[i],co[i+1])
        c = ci[sl]
        H = vectors[h]
        norm = np.linalg.norm(H.mean(axis=0))
        cat, sub = Counter(cats[h]), Counter(subs[h])
        p = np.array(list(cat.values())) / m
        stats.append((m,True,len(cat),len(sub),-p @ np.log(p),lengths[h].mean(),norm))
        sim = vectors[c] @ H.T
        avg = sim.mean(axis=1)
        k = min(3,m)
        top = np.partition(sim,-k,axis=1)[:,-k:].mean(axis=1)
        a = np.array([cat[x] for x in cats[c]])
        b = np.array([sub[x] for x in subs[c]])
        seen = set(h)
        matches[sl] = np.column_stack((
            avg/norm if norm else np.zeros_like(avg), sim.max(axis=1), avg,
            sim.std(axis=1), top, sim[:,-1], a/m, b/m, a>0, b>0,
            cats[c] == cats[h[-1]], [x in seen for x in c]))
    names = ('history_len has_history history_category_count history_subcategory_count '
             'history_category_entropy history_mean_title_len history_embedding_norm').split()
    profiles = shows[KEY].join(pd.DataFrame(stats,columns=names))
    return profiles, pd.DataFrame(matches,columns=MATCH,index=base.index)


def assemble(base, profiles, matches):
    assert matches.index.equals(base.index)
    table = base.drop(columns='embedding_row').join(matches).merge(
        profiles, on=KEY, how='left', validate='m:1')
    avg = table.groupby(KEY,sort=False).cosine_similarity.transform('mean')
    table['relative_similarity'] = table.cosine_similarity - avg
    assert len(table) == len(base) and not table.isna().any().any()
    assert not table.duplicated(KEY+['candidate_news_id']).any()
    assert np.isfinite(table.select_dtypes('number').to_numpy()).all()
    assert not table.loc[~table.has_history,MATCH].to_numpy().any()
    return table[META + [col for col in table if col not in META]]


def save(split, name, table):
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    table.to_parquet(folder / (name+'.parquet'),index=False)
    export_csv(table, folder / f'{name}.csv')
    print(name, table.shape)
