"""MIND 原始文件读取、样本筛选和明细展开。"""
from pathlib import Path
import sys
import csv
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from csv_export import export_csv

OUT = Path(__file__).parent / '输出'
KEY = ['source', 'impression_id']


def read_tsv(path, columns):
    return pd.read_csv(path, sep='\t', names=columns, quoting=csv.QUOTE_NONE,
                       keep_default_na=False)


def news_dimension():
    columns = 'news_id category subcategory title abstract url title_entities abstract_entities'.split()
    frames = [read_tsv(ROOT / f'MINDsmall_{s}/news.tsv', columns) for s in ('train', 'dev')]
    news = pd.concat(frames).drop(columns='url').drop_duplicates()
    index = pd.read_csv(DATA / 'news_embedding_index.tsv', sep='\t')
    vectors = np.load(DATA / 'news_embedding.npy', mmap_mode='r')
    meta = json.loads((DATA / 'embedding_metadata.json').read_text())
    assert vectors.shape == (meta['rows'], meta['dimension'])
    assert np.array_equal(np.sort(index.row), np.arange(len(vectors)))
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    dim = news.merge(index[['news_id', 'row']], how='outer', validate='1:1', indicator=True)
    assert dim['_merge'].eq('both').all()
    return (dim.drop(columns='_merge').rename(columns={'row':'embedding_row'})
            .sort_values('embedding_row', ignore_index=True))


def impressions(split='development'):
    if split not in ('development', 'E1', 'E2'):
        raise ValueError(split)
    samples = pd.read_csv(DATA / 'sample_split.csv')
    assert not samples.duplicated(KEY).any()
    samples = samples[samples.split == split]
    source, = samples.source.unique()
    cols = 'impression_id user_id timestamp history impressions'.split()
    raw = read_tsv(ROOT / f'MINDsmall_{source}/behaviors.tsv', cols)
    raw['source'] = source
    df = samples.merge(raw, on=KEY, how='left', validate='1:1')
    assert df.impressions.notna().all() and df.impressions.ne('').all()
    df['timestamp'] = pd.to_datetime(df.timestamp, format='%m/%d/%Y %I:%M:%S %p')
    return df.sort_values(['timestamp', *KEY], ignore_index=True)


def expand(df, news, history=False):
    """同一展示内保留原始顺序，位置从 1 开始。"""
    field = 'history' if history else 'impressions'
    prefix = 'history' if history else 'candidate'
    items = df[field].str.split().explode().dropna()
    detail = df.loc[items.index, KEY + ['user_id']].copy()
    detail[prefix + '_position'] = detail.groupby(level=0).cumcount() + 1
    if not history:
        parts = items.str.rsplit('-', n=1, expand=True)
        assert parts[1].isin(['0', '1']).all()
        detail['label'] = parts[1].astype('int8')
        items = parts[0]
    detail[prefix + '_news_id'] = items
    detail['embedding_row'] = items.map(news.set_index('news_id').embedding_row).astype('int32')
    if not history:
        assert not detail.duplicated(KEY + ['candidate_news_id']).any()
        assert detail.index.nunique() == len(df)
    return detail.reset_index(drop=True)


def save(split, **tables):
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(folder / f'{name}.parquet', index=False)
        export_csv(table, folder / f'{name}.csv')
        print(name, table.shape)
