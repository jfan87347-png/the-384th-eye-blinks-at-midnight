"""完整 CSV 和适合 Excel 查看、按展示分片的副本。"""
from pathlib import Path
import shutil
import pandas as pd

def export_csv(table, path):
    path = Path(path)
    limit = 1_000_000
    if len(table) <= limit:
        table.to_csv(path, index=False, encoding='utf-8-sig')
        return
    folder = path.parent / 'Excel分片'
    folder.mkdir(exist_ok=True)
    start = 0
    parts = []
    with path.open('wb') as full:
        while start < len(table):
            end = min(start + limit, len(table))
            if end < len(table):
                ids = table['impression_id'].array
                while end > start and ids[end-1] == ids[end]:
                    end -= 1
                if end == start:
                    raise ValueError('单次展示超过分片容量')
            part = folder / f'{path.stem}_part{len(parts)+1:02d}.csv'
            table.iloc[start:end].to_csv(part, index=False, encoding='utf-8-sig')
            with part.open('rb') as src:
                if start:
                    src.readline()
                shutil.copyfileobj(src, full)
            parts.append(part)
            start = end
    for old in folder.glob(path.stem+'_part[0-9][0-9].csv'):
        if old not in parts:
            old.unlink()

def convert(path):
    df = pd.read_parquet(path)
    export_csv(df, path.with_suffix('.csv'))
    print(path.stem, df.shape, flush=True)

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    paths = Path(__file__).parent.glob('*/输出/development/*.parquet')
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(convert, sorted(paths, key=lambda p: -p.stat().st_size)))
