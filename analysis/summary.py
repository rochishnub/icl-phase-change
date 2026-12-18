"""Check saved 15-label results and print the loss table for the report."""
from pathlib import Path
import csv
import json
from statistics import mean, stdev

fd = Path(__file__).resolve().parent
snaps=['init','plateau_start','plateau_mid','plateau_75','plateau_end']
groups=['A','B','C','freeze_A','freeze_B','freeze_C','ABC']
root = fd.parent / 'experiment' / 'results' / 'C50_L15' / 'logs'
D={(s,g,i):json.load(open(root/f'onward_seed{i}_{s}_{g}.json')) for g in groups for s in snaps for i in range(3)}
bs={i:json.load(open(root/f'base_seed{i}.json')) for i in range(3)}
fr=[r for r in csv.DictReader(open(fd/'functions.csv')) if r['labels']=='15']
F={(r['snapshot'],int(r['seed'])):r for r in fr}
ordcsv=[r for r in csv.DictReader(open(fd/'order.csv')) if r['labels']=='15' and r['B_probe']=='B_forced_all']
def v(s,g,k='loss',t=4000000):
 return [d[k][d['sequences'].index(t)] for d in [D[s,g,i] for i in range(3)]]
def stat(xs,d=3):
 return f'{mean(xs):.{d}f} +/- {stdev(xs):.{d}f}'
def paired(s,a,b):return [x-y for x,y in zip(v(s,a),v(s,b))]

if __name__=='__main__':
    stages=['init','plateau_start','plateau_25','plateau_mid','plateau_75','plateau_end','final']
    from math import isclose
    keys=['C_balanced','B_forced_all','A_prev']
    for r in ordcsv:
        if r['eval_seed']!='12345':continue
        for k,name in zip(keys,'CBA'):
            s=int(r['seed']);scores=[float(F[h,s][k]) for h in stages]
            threshold=scores[0]+float(r['progress'])*(scores[-1]-scores[0])
            first=next(t for i,t in enumerate(stages) if min(scores[i:])>=threshold)
            assert r[name+'_crossing']==first
    assert all(isclose(d['loss'][0],bs[i]['snapshots'][s]['loss']) and d['frozen_unchanged'] and d['sequences'][-1]==4000000 for (s,g,i),d in D.items())
    for s in snaps[-2:]:
        for i in range(3):
            assert v(s,'A')[i]<min(v(s,g)[i] for g in ['B','C','freeze_A'])
            assert v(s,'freeze_A')[i]>max(v(s,g)[i] for g in ['freeze_B','freeze_C'])
    print('Checked all sustained crossings, paired initial losses, freeze checks and rankings.')
    for g in groups:
        print(g,' & '.join('$'+stat(v(s,g)).replace(' +/- ',r'\pm')+'$' for s in snaps[1:]))

