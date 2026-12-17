"""Functional probes of the original checkpoints. Run from icl-phase-change:
    python snapshot_functions.py --out functions.csv
Use --repo PATH for another working directory and --eval-seed N to draw
a fresh batch of 1,000 examples from the same training distribution.

A: strongest head's mean attention from the second label to the image
before it, as in snapshot_test.py. Also track both positions per head.
B: compare query attention logits at the correct and incorrect label.
Repeat with only the two layer-1 label rows forced to previous images,
retaining learned value, projection, normalization and residual operations.
C: force layer-2 query attention onto each label separately (including
the distractor) and check whether the output follows the selected label.
These are behavioral diagnostics. Each uses parts of the other pathways.
"""
from pathlib import Path
import os, sys, json, csv, argparse
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
import torch

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--out', type=Path)
    p.add_argument('--eval-seed', type=int, default=12345)
    args = p.parse_args()
    root = args.repo.resolve()/'snapshot_test'
    sys.path.insert(0,str(root))
    import snapshot_test as st
    torch.set_num_threads(1)
    rows = []
    for L in (5,15):
        task = st.Task({'classes':50,'labels':L})
        model = task.new_model().eval()
        x,y = task.batch(1000,torch.Generator('cpu').manual_seed(args.eval_seed))
        folder = root/'results'/f'C50_L{L}'
        idx = torch.arange(len(y))
        correct = torch.where(y[:,0]==y[:,2],1,3)
        ih = task.nb['IH']
        keep = task.nb['ONLY_IH']
        for seed in range(3):
            states = torch.load(folder/'weights'/f'snaps_seed{seed}.pt',map_location='cpu',weights_only=True)
            base = json.loads((folder/'logs'/f'base_seed{seed}.json').read_text())
            for name,state in states.items():
                model.load_state_dict(state)
                x0 = model.embed(x,y)
                h1,_,att1 = model.layer(0,x0)
                h2,scores,att2 = model.layer(1,h1,keep_heads=keep)
                prev = att1[:,:,3,2].mean(0).max().item()
                both = ((att1[:,:,1,0]+att1[:,:,3,2])*0.5).mean(0)
                def pair(s):
                    d = s[idx,ih,4,correct] - s[idx,ih,4,4-correct]
                    return (d.gt(0).float()+0.5*d.eq(0)).mean().item(), d.mean().item()
                ordinary,margin = pair(scores)
                def force(first_head=None):
                    a = att1.clone()
                    heads = slice(None) if first_head is None else first_head
                    for pos in (1,3):
                        a[:,heads,pos,:] = 0
                        a[:,heads,pos,pos-1] = 1
                    forced = model.layer(0,x0,pattern=a)[0]
                    return pair(model.layer(1,forced,keep_heads=keep)[1])
                routed,forcedmargin = force()
                one,_ = force(int(both.argmax()))
                def copy(position):
                    a = att2.clone()
                    a[:,ih,4,:] = 0
                    a[idx,ih,4,position] = 1
                    out = model.layer(1,h1,pattern=a,keep_heads=keep)[0]
                    scores = model.readout(out)
                    label = y[idx,(position-1)//2]
                    return (scores.argmax(-1)==label).float().mean().item(),task.F.cross_entropy(scores,label).item()
                right,loss = copy(correct)
                wrong,_ = copy(4-correct)
                base_acc = (model.readout(h2).argmax(-1)==y[:,2]).float().mean().item()
                snap = base['snapshots'][name]
                if args.eval_seed==12345:
                    assert abs(base_acc-snap['acc'])<1e-5
                    assert abs(prev-snap['prev3'])<1e-5
                    assert abs(loss-snap['C_given_perfect_match'])<1e-4
                rows.append(dict(labels=L,seed=seed,eval_seed=args.eval_seed,snapshot=name,
                          sequences=snap['sequences'],accuracy=base_acc,A_prev=prev,A_both=both.max().item(),
                          B_native=ordinary,B_forced_all=routed,B_forced_one=one,
                          B_margin_native=margin,B_margin_forced_all=forcedmargin,
                          C_correct=right,C_distractor=wrong,C_balanced=(right+wrong)/2,
                          C_correct_loss=loss))
    if args.out:
        with args.out.open('x',newline='',encoding='utf-8') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r['labels'],r['seed'],f"{r['snapshot']:14}",' '.join(f"{k}={r[k]:.3f}" for k in ['A_prev','B_native','B_forced_all','B_forced_one','C_balanced','C_distractor']))

if __name__=='__main__':
    main()
