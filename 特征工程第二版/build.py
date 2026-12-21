"""第二版增量特征，直接使用第一版 development 明细和宽表。"""
from pathlib import Path
from collections import Counter
import sys,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from csv_export import export_csv
PRE=ROOT/'数据预处理/输出/development'
OLD=ROOT/'特征工程/输出/development'
OUT=HERE/'输出/development'
OUT.mkdir(exist_ok=True,parents=True)
KEY=['source','impression_id']
NEWS=('entity_unique_count entity_occurrence_count entity_type_count entity_type_entropy '
      'entity_conf_mean entity_conf_max entity_repeat_ratio title_abstract_entity_overlap '
      'has_entity_embedding entity_embedding_coverage').split()
HIST=('history_entity_unique_count history_entity_total_count history_entity_entropy '
      'history_entity_type_entropy history_entity_top1_ratio history_entity_top5_ratio '
      'history_entity_coverage history_entity_embedding_norm').split()
PAIR=('entity_overlap_count entity_overlap_ratio entity_jaccard entity_seen entity_history_freq_max '
      'entity_history_freq_mean entity_last_match entity_top5_match entity_cosine_similarity '
      'entity_sim_max entity_sim_mean entity_sim_std entity_sim_top3_mean entity_sim_last '
      'entity_pair_sim_max entity_match_available title_entity_cosine abstract_entity_cosine '
      'weighted_entity_cosine').split()
FUSION='text_entity_sim_product text_entity_sim_difference text_entity_sim_max entity_match_text_sim'.split()

def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.where(norm>0,norm,1)

def entropy(counter):
    if not counter:return 0.
    p=np.array(list(counter.values()),float)/sum(counter.values())
    return -p@np.log(p)

def write(d,name):
    d.to_parquet(OUT/f'{name}.parquet',index=False)
    export_csv(d,OUT/f'{name}.csv')
    print(name,d.shape,flush=True)

def entities(news):
    tables=[]
    for source in ['train','dev']:
        t=pd.read_csv(ROOT/f'MINDsmall_{source}/entity_embedding.vec',sep='\t',header=None,index_col=0).dropna(axis=1,how='all')
        assert t.index.is_unique and t.shape[1]==100
        tables.append(t)
    v=pd.concat(tables)
    common=tables[0].index.intersection(tables[1].index)
    assert np.allclose(tables[0].loc[common],tables[1].loc[common])
    v=v.loc[~v.index.duplicated()]
    E=unit(v.to_numpy('float32'))
    assert np.isfinite(E).all() and np.allclose(np.linalg.norm(E,axis=1),1)
    ix=dict(zip(v.index,range(len(v))))
    # 对每条新闻同时保存四种池化结果，行号沿用第一版 embedding_row
    pools=np.zeros((len(news),4,100),dtype='float32')
    ids=[]; types=[]; rows=[]; details=[]; valid=[]
    for i,r in enumerate(news.itertuples()):
        sets=[set(),set()]
        conf=[]; freq=Counter(); kind=Counter(); mx={}
        for j,field in enumerate(['title','abstract']):
            for pos,e in enumerate(json.loads(getattr(r,field+'_entities') or '[]'),1):
                q=e['WikidataId']; c=e['Confidence']; n=len(e['OccurrenceOffsets'])
                sets[j].add(q); conf.append(c); kind[e['Type']]+=1
                freq[q]+=max(1,n); mx[q]=max(mx.get(q,0),c)
                details.append((r.news_id,field,pos,q,e['Type'],c,n,q in ix))
        a,b=sets; allids=a|b
        ids.append(allids);types.append(kind)
        avail=sorted(q for q in allids if q in ix)
        indexes=[ix[q] for q in avail]
        valid.append(indexes)
        if avail:
            pools[i,0]=E[indexes].mean(0)
            for j,part in enumerate(sets,1):
                sub=[ix[q] for q in sorted(part) if q in ix]
                if sub:pools[i,j]=E[sub].mean(0)
            weights=[mx[q]*np.log1p(freq[q])*(1+(q in a)) for q in avail]
            pools[i,3]=np.average(E[indexes],axis=0,weights=weights)
        total=sum(freq.values())
        rows.append([len(allids),total,len(kind),entropy(kind),sum(conf)/max(1,len(conf)),
                     max(conf,default=0),1-len(allids)/total if total else 0,
                     len(a&b)/max(1,len(allids)),int(bool(avail)),len(avail)/max(1,len(allids))])
    pools=unit(pools)
    write(pd.DataFrame(details,columns='news_id source_field entity_position entity_id entity_type confidence offset_count has_vector'.split()),'news_entity_detail')
    static=pd.DataFrame(rows,columns=NEWS,dtype='float32')
    write(news[['news_id','embedding_row']].join(static),'news_entity_features')
    np.save(OUT/'entity_pools.npy',pools)
    return ids,types,valid,E,pools,static

def bounds(shows,df,position):
    g=pd.MultiIndex.from_frame(shows[KEY]).get_indexer(pd.MultiIndex.from_frame(df[KEY]))
    assert (g>=0).all() and (np.diff(g)>=0).all()
    offsets=np.r_[0,np.bincount(g,minlength=len(shows)).cumsum()]
    assert np.array_equal(df[position],np.arange(len(g))-offsets[g]+1)
    return offsets,g

def history_features(w,shows,hist,cand,news,objects):
    ids,types,valid,E,pools,static=objects
    T=np.load(ROOT/'data/news_embedding.npy',mmap_mode='r')
    cats=pd.factorize(news.category)[0]
    ho,_=bounds(shows,hist,'history_position')
    co,g=bounds(shows,cand,'candidate_position')
    hi=hist.embedding_row.to_numpy();ci=cand.embedding_row.to_numpy()
    m=len(cand)
    profiles=np.zeros((len(shows),len(HIST)),np.float32)
    match=np.zeros((m,len(PAIR)),np.float32)
    users=np.zeros((len(shows),484),np.float32)
    for i in range(len(shows)):
        h=hi[ho[i]:ho[i+1]]
        if w=='last5':h=h[-5:]
        if not len(h):continue
        sl=slice(co[i],co[i+1]);c=ci[sl]
        count=Counter();kind=Counter()
        for x in h:
            count.update(ids[x]);kind.update(types[x])
        top=sorted(count,key=lambda q:(-count[q],q))[:5]
        total=sum(count.values())
        hu=pools[h];cu=pools[c]
        mask=hu[:,0].any(axis=1)
        u=unit(hu.sum(axis=0))
        users[i,:384]=unit(T[h].mean(0));users[i,384:]=u[0]
        profiles[i]=[len(count),total,entropy(count),entropy(kind),
                     max(count.values(),default=0)/max(1,total),
                     sum(count[q] for q in top)/max(1,total),mask.mean(),
                     np.linalg.norm(hu[mask,0].mean(0)) if mask.any() else 0]
        # 计算四种池化对应的历史—候选相似度
        scores=np.einsum('ijk,jk->ij',cu,u)
        match[sl,8]=scores[:,0];match[sl,16:]=scores[:,1:]
        sim=cu[:,0]@hu[mask,0].T
        pairmax={}
        if mask.any():
            k=min(3,sim.shape[1])
            match[sl,9:13]=np.column_stack((sim.max(1),sim.mean(1),sim.std(1),
                                      np.partition(sim,-k,axis=1)[:,-k:].mean(1)))
            match[sl,13]=cu[:,0]@hu[-1,0]
            match[sl,15]=cu[:,0].any(1)
            he=sorted({a for x in h for a in valid[x]})
            ce=sorted({a for x in c for a in valid[x]})
            if ce:pairmax=dict(zip(ce,(E[ce]@E[he].T).max(1)))
        for j,x in enumerate(c,sl.start):
            qids=ids[x]
            if not qids:continue
            freq=[count[q] for q in qids]
            hits=sum(f>0 for f in freq)
            match[j,:8]=[hits,hits/len(qids),hits/(len(count)+len(qids)-hits),hits>0,
                         max(freq)/len(h),sum(freq)/(len(h)*len(qids)),
                         not qids.isdisjoint(ids[h[-1]]),not qids.isdisjoint(top)]
            if pairmax: match[j,14]=max((pairmax[a] for a in valid[x]),default=0)
    np.save(OUT/f'user_vectors_{w}.npy',users)
    profile=shows[KEY].join(pd.DataFrame(profiles,columns=HIST))
    profile.insert(2,'user_vector_row',np.arange(len(shows)))
    write(profile,'history_entity_'+w)
    return pd.DataFrame(np.column_stack((static.to_numpy()[ci],profiles[g],match)),
                        columns=NEWS+HIST+PAIR),g

def assemble(w,cand,extra,g):
    base=pd.read_parquet(OLD/f'model_features_{w}.parquet')
    keys=KEY+['candidate_news_id','candidate_position','user_id','label']
    assert base[keys].equals(cand[keys])
    a=extra.entity_cosine_similarity
    extra['entity_relative_similarity']=a-a.groupby(g).transform('mean')
    text=base.cosine_similarity
    extra[FUSION[0]]=text*a
    extra[FUSION[1]]=(text-a).abs()*extra.entity_match_available
    extra[FUSION[2]]=np.maximum(text,a)*extra.entity_match_available
    extra[FUSION[3]]=text*extra.entity_overlap_ratio
    assert np.isfinite(extra.to_numpy()).all() and len(extra)==len(base)
    write(base.join(extra),'model_features_v2_'+w)

def build():
    news,shows,hist,cand=[pd.read_parquet(PRE/(x+'.parquet')) for x in
                          ('dim_news','selected_impressions','history_detail','candidate_detail')]
    assert np.array_equal(news.embedding_row,np.arange(len(news)))
    obj=entities(news)
    for w in ('full','last5'):
        extra,g=history_features(w,shows,hist,cand,news,obj)
        assemble(w,cand,extra,g)

if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        build()
