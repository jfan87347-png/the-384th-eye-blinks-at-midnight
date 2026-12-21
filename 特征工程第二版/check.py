from build import OUT,OLD,KEY,NEWS,HIST,PAIR,FUSION
import numpy as np
import pandas as pd
import pyarrow.csv as csv

def check():
    summary=[]
    keys=KEY+['candidate_news_id']
    idx=pd.read_parquet(OLD/"model_features_full.parquet", columns=keys)
    assert not idx.duplicated(keys).any()
    extra=NEWS+HIST+PAIR+['entity_relative_similarity']+FUSION
    for w in ['full','last5']:
        old=pd.read_parquet(OLD/f'model_features_{w}.parquet')
        file=OUT/f'model_features_v2_{w}'
        d=pd.read_parquet(file.with_suffix('.parquet'))
        assert old.equals(d[old.columns]) and d[keys].equals(idx[keys])
        assert list(d.columns[41:])==extra and np.isfinite(d[extra].to_numpy()).all()
        assert (d.loc[d.entity_match_available.eq(0),['entity_cosine_similarity','entity_pair_sim_max']]==0).all().all()
        assert (d.loc[~d.has_history,HIST+PAIR]==0).all().all()
        assert d.groupby(KEY).entity_relative_similarity.mean().abs().max()<1e-6
        def csv_count(p):
            return sum(b.num_rows for b in csv.open_csv(str(p),convert_options=csv.ConvertOptions(include_columns=['impression_id'])))
        assert csv_count(file.with_suffix('.csv'))==len(d)
        assert sum(csv_count(p) for p in (OUT/'Excel分片').glob(file.name+'_part*.csv'))==len(d)
        if w=='full':
            mask=d.history_len.le(5)
            short=d.loc[mask,extra]
        else:
            assert short.equals(d.loc[mask,extra])
        summary.append(dict(window=w,rows=len(d),columns=len(d.columns),new_columns=len(extra),
          usable_candidate=int(d.has_entity_embedding.sum()),usable_pair=int(d.entity_match_available.sum()),
          overlap=int(d.entity_seen.sum()),short_identical=len(short)))
        del old,d
    report=pd.DataFrame(summary)
    report.to_csv(OUT/'核对结果.csv',index=False,encoding='utf-8-sig')
    print(report.to_string(index=False))

if __name__=='__main__':
    check()
