"""按可用并发数运行第二阶段。每个分片遇到已完成的批次自动跳过。"""
from pathlib import Path
from collections import deque
import argparse,subprocess,os,sys,time
root=Path(__file__).resolve().parent
def alive(pid):
    try:
        os.kill(pid,0)
        return True
    except ProcessLookupError:
        return False

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--follow',nargs='*',type=int,default=[])
    args=parser.parse_args()
    assert args.workers>0
    if args.follow: os.environ["Q3_PIPELINE"]="1"
    log=root/'第二阶段/日志'
    log.mkdir(parents=True,exist_ok=True)
    cache=root/'第二阶段/分批'
    from stage1 import jobs
    samples=[(day,draw,pct) for day,draw,pct in jobs() if pct!=100]
    todo=deque()
    for i in range(20):
        todo.append(('net',i,20))
        todo.append(('rank',i,20))
        if i%2==0:todo.append(('linear',i//2,10))
    active={};errors=[]
    while todo or active:
        for p in list(active):
            if p.poll() is not None:
                job=active.pop(p)
                if p.returncode:errors.append(job)
        now=sum(map(alive,args.follow))
        while todo and len(active)+now<args.workers:
            kind,i,n=todo.popleft()
            if all((cache/f'{kind}_{d}_{r}_{pct}.csv').is_file()
                   for j,(d,r,pct) in enumerate(samples) if j*n//len(samples)==i):
                continue
            with (log/f'{kind}_{i}.log').open('a') as out:
                p=subprocess.Popen([sys.executable,'stage2.py',kind,str(i),str(n)],cwd=root,stdout=out,stderr=subprocess.STDOUT)
            active[p]=(kind,i)
            print(time.strftime('%H:%M:%S'),kind,i,'pending',len(todo),flush=True)
        time.sleep(2)
    if errors:raise RuntimeError(errors)
if __name__=='__main__':main()
