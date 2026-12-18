"""Plateau snapshot test (freeze version). Usage and background: see README.md in this folder.

    python snapshot_test.py                  # run everything with the default settings
    python snapshot_test.py --help           # all options

Stage 1 trains normally and saves five snapshots of the weights. Stage 2 continues training from each snapshot
with only some of the weights allowed to change. Runs that already have a log file are skipped, so the command
can be stopped and restarted. Each stage-2 run also saves its end state, so asking for a longer
--onward-sequences later continues the finished runs instead of starting them again.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'      # CPU only: the group's committed logs reproduce exactly on CPU
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'      # one thread per run; we run many runs at once
import argparse, json, math, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent / 'reproduction'        # the group's notebooks (features file in ../data)
LOG2 = math.log(2)

# ----------------------------------------------------------------------------------------------------------------
# What can be frozen. Each group is a list of (parameter name, rows); rows=None means the whole parameter.
# The layer-2 attention stores query, key and value weights in one matrix: rows 0-127 are query+key, 128-191 value.
# ----------------------------------------------------------------------------------------------------------------
D_MODEL = 64
GROUPS = {
    'A': [('attns.0.qkv.weight', None), ('attns.0.proj.weight', None),                 # all of layer 1
          ('norms.0.weight', None), ('norms.0.bias', None)],
    'B': [('attns.1.qkv.weight', slice(0, 2 * D_MODEL))],                              # layer-2 query and key
    'C': [('attns.1.qkv.weight', slice(2 * D_MODEL, 3 * D_MODEL)),                     # layer-2 value,
          ('attns.1.proj.weight', None),                                               # layer-2 output projection,
          ('final_norm.weight', None), ('final_norm.bias', None),                      # final LayerNorm,
          ('unembed.weight', None), ('unembed.bias', None)],                           # unembedding
    'shared': [('img_embed.weight', None), ('img_embed.bias', None),                   # image embedding,
               ('label_embed.weight', None),                                           # label embedding,
               ('norms.1.weight', None), ('norms.1.bias', None)],                      # LayerNorm feeding layer 2
}
# A condition names the groups that are allowed to train. Everything else stays frozen at the snapshot's weights.
CONDITIONS = {
    'B': ('B',), 'C': ('C',), 'A': ('A',),
    'B_shared': ('B', 'shared'), 'C_shared': ('C', 'shared'), 'A_shared': ('A', 'shared'),
    'shared': ('shared',),                       # control: only the shared embeddings train; A, B and C all frozen
    'freeze_A': ('B', 'C'), 'freeze_B': ('A', 'C'), 'freeze_C': ('A', 'B'),      # one part frozen, embeddings frozen
    'ABC': ('A', 'B', 'C'),                      # control for freeze-one: only the shared embeddings frozen
    'all': ('A', 'B', 'C', 'shared'),            # control: nothing frozen, only the optimizer is restarted
}
# Every snapshot that normal training saves. The plateau ones sit at 0, 25, 50, 75 and 100% of the plateau.
ALL_SNAPSHOTS = ('init', 'plateau_start', 'plateau_25', 'plateau_mid', 'plateau_75', 'plateau_end', 'final')
SNAPSHOTS = ('init', 'plateau_start', 'plateau_mid', 'plateau_end', 'final')      # the default set to train onward from
DEFAULT_CONDITIONS = ('B', 'C', 'B_shared', 'C_shared', 'all')
LOG_KEYS = ('sequences', 'loss', 'acc', 'prev3', 'induction', 'on_labels')


def result_dirs(cfg):
    """Folders for one data setting: <out>/C50_L5/logs and <out>/C50_L5/weights."""
    root = Path(cfg['out']) / f"C{cfg['classes']}_L{cfg['labels']}"
    return root, root / 'logs', root / 'weights'


# ----------------------------------------------------------------------------------------------------------------
# The group's model and data code, taken from reproduction/clamping.ipynb so there is only one copy of it.
# ----------------------------------------------------------------------------------------------------------------
_notebook = None

def notebook():
    """Run the notebook's setup, data, model and forward-pass cells once per process; return their names."""
    global _notebook
    if _notebook is None:
        import matplotlib
        matplotlib.use('Agg')                    # the notebook imports pyplot; never open a window
        import torch
        torch.set_num_threads(1)
        cells = json.loads((CODE_DIR / 'clamping.ipynb').read_text(encoding='utf-8'))['cells']
        cells = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
        names, cwd = {}, os.getcwd()
        os.chdir(CODE_DIR)                       # the notebook reads the features file by relative path
        try:
            for marker in ('FEATURES_FILE =', 'def sample_batch', 'class Model', 'def forward_normal'):
                found = [c for c in cells if marker in c]
                assert len(found) == 1, f'expected one notebook cell containing "{marker}", found {len(found)}'
                exec(found[0], names)
        finally:
            os.chdir(cwd)
        assert names['DEVICE'] == 'cpu' and names['D_MODEL'] == D_MODEL
        _notebook = names
    return _notebook


class Task:
    """The data setting, a fixed evaluation batch, and the measurements taken on it."""

    def __init__(self, cfg):
        nb = self.nb = notebook()
        self.torch, self.F = nb['torch'], nb['F']
        self.n_labels = cfg['labels']
        self.classes, self.pairs = nb['train_split'](cfg['classes'], cfg['labels'])
        self.eval_images, self.eval_labels = self.batch(1000, self.torch.Generator('cpu').manual_seed(12345))
        # position of the correct label token in 'image label image label query'
        self.correct = self.torch.where(self.eval_labels[:, 0] == self.eval_labels[:, 2], 1, 3)

    def batch(self, n, generator):
        return self.nb['sample_batch'](n, self.classes, self.pairs, generator)

    def new_model(self):
        return self.nb['Model'](self.n_labels)

    def loss(self, model, images, labels, forward='forward_normal'):
        return self.F.cross_entropy(self.nb[forward](model, images, labels), labels[:, 2])

    def measure(self, model, log, seen):
        """Append one evaluation to the log (see README.md for what each field means)."""
        nb, torch = self.nb, self.torch
        with torch.no_grad():
            x = model.embed(self.eval_images, self.eval_labels)
            x, _, layer1 = model.layer(0, x)
            x, _, layer2 = model.layer(1, x, keep_heads=nb['ONLY_IH'])
            logits = model.readout(x)
            query = layer2[:, nb['IH'], 4]                         # query row of the one active layer-2 head
            rows = torch.arange(len(query))
            log['sequences'].append(seen)
            log['loss'].append(self.F.cross_entropy(logits, self.eval_labels[:, 2]).item())
            log['acc'].append((logits.argmax(-1) == self.eval_labels[:, 2]).float().mean().item())
            log['prev3'].append(layer1[:, :, 3, 2].mean(0).max().item())
            log['induction'].append((query[rows, self.correct] - query[rows, 4 - self.correct]).mean().item())
            log['on_labels'].append((query[:, 1] + query[:, 3]).mean().item())

    def clamp_readings(self, model):
        """Loss on the evaluation batch if the other subcircuits were made perfect right now (no training)."""
        with self.torch.no_grad():
            read = lambda forward: self.loss(model, self.eval_images, self.eval_labels, forward).item()
            return {'B_given_perfect_A_and_C': read('forward_clamp_AC'),
                    'C_given_perfect_match': read('forward_clamp_AB'),
                    'B_and_C_given_perfect_A': read('forward_clamp_A')}


# ----------------------------------------------------------------------------------------------------------------
# Stage 1: normal training, then pick the snapshots
# ----------------------------------------------------------------------------------------------------------------
def run_base(cfg, seed):
    """Normal training (same random draws as the notebook's train()), keeping the weights every eval point."""
    start = time.time()
    task = Task(cfg); torch = task.torch
    _, logs, weights = result_dirs(cfg)
    torch.manual_seed(seed)                                        # model initialization
    data = torch.Generator('cpu').manual_seed(seed + 1)            # training data order
    model = task.new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    log, checkpoints = {k: [] for k in LOG_KEYS}, []

    def evaluate(seen):
        task.measure(model, log, seen)
        checkpoints.append({k: v.clone() for k, v in model.state_dict().items()})

    for seen in range(0, cfg['base_sequences'], cfg['batch_size']):
        if seen % cfg['base_eval_every'] < cfg['batch_size']:
            evaluate(seen)
        loss = task.loss(model, *task.batch(cfg['batch_size'], data))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    evaluate(cfg['base_sequences'])

    # Snapshot rule. The plateau is where the loss is within +-band of log 2.
    below = lambda level: next(i for i, l in enumerate(log['loss']) if l < level)
    plateau_start = below((1 + cfg['plateau_band']) * LOG2)
    plateau_end = below((1 - cfg['plateau_band']) * LOG2) - 1      # last evaluation still on the plateau
    quarter = lambda k: plateau_start + (k * (plateau_end - plateau_start)) // 4
    index = {'init': 0, 'plateau_start': plateau_start, 'plateau_25': quarter(1), 'plateau_mid': quarter(2),
             'plateau_75': quarter(3), 'plateau_end': plateau_end, 'final': len(log['loss']) - 1}
    probe, log['snapshots'] = task.new_model(), {}
    for name, i in index.items():
        probe.load_state_dict(checkpoints[i])
        log['snapshots'][name] = {'index': i, **{k: log[k][i] for k in LOG_KEYS}, **task.clamp_readings(probe)}
    log['phase_change'] = log['sequences'][below(0.5 * LOG2)]
    log['config'] = {k: v for k, v in cfg.items() if k not in ('out', 'workers')}     # settings only, no local paths

    torch.save({name: checkpoints[i] for name, i in index.items()}, weights / f'snaps_seed{seed}.pt')
    if cfg['save_all_checkpoints']:
        torch.save(checkpoints, weights / f'all_ckpts_seed{seed}.pt')
    (logs / f'base_seed{seed}.json').write_text(json.dumps(log))
    return log['loss'][-1], time.time() - start


# ----------------------------------------------------------------------------------------------------------------
# Stage 2: continue from a snapshot with only some weights allowed to change
# ----------------------------------------------------------------------------------------------------------------
def trainable_masks(model, condition):
    """For every parameter, a True/False tensor of its shape: True where the weight may change."""
    torch = notebook()['torch']
    masks = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in model.named_parameters()}
    for group in CONDITIONS[condition]:
        for name, rows in GROUPS[group]:
            masks[name][rows if rows is not None else slice(None)] = True
    return masks


def onward_files(cfg, seed, snapshot, condition):
    """The log of one stage-2 run and its saved end state (weights, optimizer, position in the data order)."""
    _, logs, weights = result_dirs(cfg)
    name = f'seed{seed}_{snapshot}_{condition}'
    return logs / f'onward_{name}.json', weights / f'end_{name}.pt'


def sequences_trained(cfg, length):
    """Sequences actually seen by a run of the given length: whole batches only."""
    return -(-length // cfg['batch_size']) * cfg['batch_size']


def logged_length(log):
    """Stage 2 always records the final sequence count, even in older logs without config."""
    return log['sequences'][-1]


def run_onward(cfg, seed, snapshot, condition):
    start = time.time()
    task = Task(cfg); torch = task.torch
    _, logs, weights = result_dirs(cfg)
    log_file, end_file = onward_files(cfg, seed, snapshot, condition)
    model = task.new_model()
    model.load_state_dict(torch.load(weights / f'snaps_seed{seed}.pt')[snapshot])

    masks = trainable_masks(model, condition)
    for name, p in model.named_parameters():
        p.requires_grad_(bool(masks[name].any()))
    trainable = [p for name, p in model.named_parameters() if masks[name].any()]
    # Parameters that are only partly trainable (the layer-2 query/key/value matrix) get their frozen rows'
    # gradient set to zero each step. With Adam and no weight decay, a weight whose gradient is always zero
    # never moves. This is checked at the end ('frozen_unchanged').
    partly = [(p, masks[name]) for name, p in model.named_parameters() if masks[name].any() and not masks[name].all()]
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    optimizer = torch.optim.Adam(trainable, lr=cfg['lr'])           # fresh optimizer in every condition
    data = torch.Generator('cpu').manual_seed(1000 + seed)          # same data order for all runs of a seed
    log = {k: [] for k in LOG_KEYS}
    log['n_trainable'] = int(sum(m.sum() for m in masks.values()))
    log['clamp_readings_start'] = task.clamp_readings(model)
    first = 0
    if log_file.exists() and end_file.exists():                     # a shorter finished run: continue it
        old, state = json.loads(log_file.read_text()), torch.load(end_file)
        if state['sequences'] == sequences_trained(cfg, logged_length(old)) < cfg['onward_sequences']:
            model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
            data.set_state(state['data'])
            first = state['sequences']
            log.update({k: old[k][:-1] for k in LOG_KEYS})          # drop the old end-of-run measurement
    for seen in range(first, cfg['onward_sequences'], cfg['batch_size']):
        every = cfg['onward_eval_every_early'] if seen < cfg['onward_early_until'] else cfg['onward_eval_every']
        if seen % every < cfg['batch_size']:
            task.measure(model, log, seen)
        loss = task.loss(model, *task.batch(cfg['batch_size'], data))
        optimizer.zero_grad(); loss.backward()
        for p, mask in partly:
            p.grad.mul_(mask)
        optimizer.step()
    task.measure(model, log, cfg['onward_sequences'])

    after = {name: p.detach() for name, p in model.named_parameters()}
    log['clamp_readings_end'] = task.clamp_readings(model)
    log['frozen_unchanged'] = all(torch.equal(before[k][~masks[k]], after[k][~masks[k]]) for k in masks)
    # relative change of each trainable parameter; None where it started at exactly zero (biases before training)
    log['moved'] = {k: ((after[k] - before[k]).norm().item() / before[k].norm().item() if before[k].norm() > 0 else None)
                    for k in masks if masks[k].any()}
    log['config'] = {k: v for k, v in cfg.items() if k not in ('out', 'workers')}     # settings only, no local paths
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'data': data.get_state(),
                'sequences': sequences_trained(cfg, cfg['onward_sequences'])}, end_file)
    log_file.write_text(json.dumps(log))
    return log['loss'][-1], time.time() - start


# ----------------------------------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------------------------------
def run_jobs(function, jobs, cfg, label):
    """Run function(cfg, *job) for every job in parallel processes and print one line per finished run."""
    if not jobs:
        print(f'{label}: nothing to do, all logs exist'); return True
    print(f'{label}: {len(jobs)} runs on {cfg["workers"]} processes', flush=True)
    start, ok = time.time(), True
    with ProcessPoolExecutor(cfg['workers']) as pool:
        futures = {pool.submit(function, cfg, *job): job for job in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            name = ' '.join(str(v) for v in futures[future])
            try:
                final_loss, seconds = future.result()
                print(f'  [{n}/{len(jobs)}] {name}: final loss {final_loss:.4f} ({seconds:.0f}s)', flush=True)
            except Exception as error:
                ok = False
                print(f'  [{n}/{len(jobs)}] {name}: FAILED: {error!r}', flush=True)
    print(f'{label}: finished in {time.time() - start:.0f}s', flush=True)
    return ok


def main():
    p = argparse.ArgumentParser(description='Plateau snapshot test, freeze version (see README.md).',
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--classes', type=int, default=50, help='number of Omniglot classes')
    p.add_argument('--labels', type=int, default=5, help='number of labels')
    p.add_argument('--conditions', nargs='+', default=list(DEFAULT_CONDITIONS), choices=list(CONDITIONS),
                   help='which weights may train after the snapshot')
    p.add_argument('--snapshots', nargs='+', default=list(SNAPSHOTS), choices=list(ALL_SNAPSHOTS),
                   help='which snapshots to train onward from')
    p.add_argument('--stage', choices=('all', 'base', 'onward'), default='all')
    p.add_argument('--workers', type=int, default=max(1, min(20, (os.cpu_count() or 2) - 2)), help='runs at once')
    p.add_argument('--out', default=str(HERE / 'results'), help='results folder')
    p.add_argument('--plateau-band', type=float, default=0.1,
                   help='plateau = loss within this fraction above/below log 2')
    p.add_argument('--base-sequences', type=int, default=2_000_000, help='length of normal training')
    p.add_argument('--onward-sequences', type=int, default=1_000_000, help='length of training after a snapshot')
    p.add_argument('--onward-eval-every', type=int, default=2000,
                   help='sequences between measurements after the first 100,000 (every 500 before that)')
    p.add_argument('--save-all-checkpoints', action='store_true',
                   help='also keep every 5,000-sequence checkpoint of normal training (about 100 MB per seed)')
    cfg = vars(p.parse_args())
    cfg.update(lr=1e-5, batch_size=32, base_eval_every=5000,               # as in the notebook's train()
               onward_eval_every_early=500, onward_early_until=100_000)

    root, logs, weights = result_dirs(cfg)
    logs.mkdir(parents=True, exist_ok=True); weights.mkdir(parents=True, exist_ok=True)
    try:
        print('results folder:', os.path.relpath(root))
    except ValueError:                           # different drive on Windows
        print('results folder:', root)
    ok = True
    if cfg['stage'] in ('all', 'base'):
        jobs = [(s,) for s in cfg['seeds']
                if not ((logs / f'base_seed{s}.json').exists() and (weights / f'snaps_seed{s}.pt').exists())]
        ok = run_jobs(run_base, jobs, cfg, 'stage 1, normal training')
    if ok and cfg['stage'] in ('all', 'onward'):
        missing = [s for s in cfg['seeds'] if not (weights / f'snaps_seed{s}.pt').exists()]
        assert not missing, f'no snapshots for seeds {missing}: run stage 1 first'
        def length(log_file):                    # how long the saved run is; 0 if there is none
            return logged_length(json.loads(log_file.read_text())) if log_file.exists() else 0
        jobs = [(s, snap, c) for s in cfg['seeds'] for snap in cfg['snapshots'] for c in cfg['conditions']
                if length(onward_files(cfg, s, snap, c)[0]) < cfg['onward_sequences']]
        ok = run_jobs(run_onward, jobs, cfg, 'stage 2, training onward from snapshots')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
