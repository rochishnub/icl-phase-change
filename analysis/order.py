"""Summarize the first sustained progress crossings of the functional probes.

Run after snapshot_functions.py. Reads functions.csv and functions_check.csv
from this script's folder. This is exploratory, with a coarse observation grid.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv
root = Path(__file__).resolve().parent

def first_crossing(rows, key, q):
    scores = [float(r[key]) for r in rows]
    if scores[-1] <= scores[0]:
        return None
    level = scores[0]+q*(scores[-1]-scores[0])
    return next(i for i in range(len(scores)) if min(scores[i:]) >= level)

def rank(rows, b, q):
    times = [first_crossing(rows, k, q) for k in ['C_balanced', b, 'A_prev']]
    if None in times:
        return 'unresolved', times
    c, btime, a = times
    if c < btime < a:
        return 'C then B then A',times
    if c <= btime <= a:
        return 'tie in expected order',times
    return 'reversal',times

details = []
for file in ('functions.csv','functions_check.csv'):
    runs = defaultdict(list)
    with (root/file).open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            runs[(r['labels'],r['seed'])].append(r)
    for b in ['B_forced_all','B_forced_one','B_native']:
        for q in (.1,.2,.25,.3,.5,.75):
            counts = Counter()
            for (L,seed),run in runs.items():
                run.sort(key=lambda r:int(r['sequences']))
                order, indices = rank(run,b,q)
                counts[order] += 1
                ctime,btime,atime = [('' if i is None else run[i]['snapshot']) for i in indices]
                details.append(dict(batch=file,eval_seed=run[0]['eval_seed'],labels=L,seed=seed,
                     B_probe=b,progress=q,C_crossing=ctime,B_crossing=btime,A_crossing=atime,order=order))
            print(file,b,q,dict(counts))
with (root/'order.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(details[0]))
    w.writeheader()
    w.writerows(details)
