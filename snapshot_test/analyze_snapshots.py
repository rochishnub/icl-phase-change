"""Tables and figure for the plateau snapshot test. Reads the logs written by snapshot_test.py.

    python analyze_snapshots.py              # default setting (50 classes, 5 labels)
    python analyze_snapshots.py --help

Writes summary.txt and snapshot_test.png into the results folder of that setting, and prints the summary.
"""
import argparse, json, math

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from snapshot_test import CONDITIONS, ALL_SNAPSHOTS, CODE_DIR, HERE, LOG2, result_dirs

TITLES = {'A': 'A alone (layer 1)', 'B': 'B alone (layer-2 query/key)', 'C': 'C alone (layer-2 value/output, unembedding)',
          'A_shared': 'A + shared embeddings', 'B_shared': 'B + shared embeddings', 'C_shared': 'C + shared embeddings',
          'shared': 'Shared embeddings only (A, B, C frozen)',
          'freeze_A': 'A frozen (B, C train; embeddings frozen)', 'freeze_B': 'B frozen (A, C train; embeddings frozen)',
          'freeze_C': 'C frozen (A, B train; embeddings frozen)', 'ABC': 'A, B, C train (embeddings frozen)', 'all': 'Everything trainable (restart control)'}
SNAPSHOT_NAMES = {'init': 'before training', 'plateau_start': 'plateau start', 'plateau_25': 'plateau 25%',
                  'plateau_mid': 'plateau middle', 'plateau_75': 'plateau 75%', 'plateau_end': 'plateau end',
                  'final': 'end of training'}
COLORS = dict(zip(ALL_SNAPSHOTS, ('#888888', '#1f77b4', '#17becf', '#2ca02c', '#bcbd22', '#ff7f0e', '#d62728')))

p = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
p.add_argument('--classes', type=int, default=50)
p.add_argument('--labels', type=int, default=5)
p.add_argument('--out', default=str(HERE / 'results'), help='results folder used by snapshot_test.py')
p.add_argument('--ymax', type=float, default=2.2, help='top of the loss axis (use about 1.0 to zoom in on the plateau)')
args = p.parse_args()
root, logs, _ = result_dirs(vars(args))
load = lambda name: json.loads((logs / f'{name}.json').read_text())

# ---- which runs exist
seeds = sorted(int(f.stem.split('seed')[1]) for f in logs.glob('base_seed*.json'))
assert seeds, f'no logs in {logs}: run snapshot_test.py first'
base = {s: load(f'base_seed{s}') for s in seeds}
done = lambda s, n, c: (logs / f'onward_seed{s}_{n}_{c}.json').exists()
SNAPSHOTS = [n for n in ALL_SNAPSHOTS if any(done(s, n, c) for s in seeds for c in CONDITIONS)]     # the ones that were run
conditions = [c for c in CONDITIONS if all(done(s, n, c) for s in seeds for n in SNAPSHOTS)]
skipped = [c for c in CONDITIONS if c not in conditions and any(done(s, n, c) for s in seeds for n in SNAPSHOTS)]
runs = {(s, n, c): load(f'onward_seed{s}_{n}_{c}') for s in seeds for n in SNAPSHOTS for c in conditions}

lines = []
def say(text=''):
    print(text); lines.append(text)

def time_to(run, level):
    """Thousand sequences after the snapshot until the loss first falls below level (nan if never)."""
    hit = [t for t, l in zip(run['sequences'], run['loss']) if l < level]
    return hit[0] / 1000 if hit else float('nan')

loss_at = lambda run, sequences: float(np.interp(sequences, run['sequences'], run['loss']))

def spread(values, digits=3):
    """'mean [min, max]' over seeds; counts the seeds where the value is missing."""
    v = np.array(values, float); missing = int(np.isnan(v).sum())
    if missing == len(v):
        return 'never'
    text = f'{np.nanmean(v):.{digits}f} [{np.nanmin(v):.{digits}f}, {np.nanmax(v):.{digits}f}]'
    return text + (f' ({missing} of {len(v)} never)' if missing else '')

# ---- checks
say(f'Setting: {args.classes} classes, {args.labels} labels. Seeds: {seeds}. Conditions: {conditions}.')
lengths = {}
for c in conditions:
    lengths.setdefault(runs[(seeds[0], SNAPSHOTS[0], c)]['sequences'][-1], []).append(c)
say('Snapshots: ' + ', '.join(SNAPSHOT_NAMES[n] for n in SNAPSHOTS) + '. Run length after a snapshot: '
    + '; '.join(f'{n:,} sequences' + (f' ({", ".join(cs)})' if len(lengths) > 1 else '') for n, cs in lengths.items()) + '.')
if skipped:
    say(f'Left out because some of their runs are missing: {skipped}')
committed = CODE_DIR / 'clamp_logs' / f'normal_C{args.classes}_L{args.labels}_seed0.json'
if 0 in seeds and committed.exists():
    ref = json.loads(committed.read_text()); mine = dict(zip(base[0]['sequences'], base[0]['loss']))
    diff = [abs(mine[s] - l) for s, l in zip(ref['sequences'], ref['loss']) if s in mine]
    say(f'Check: seed 0 normal training vs the committed log {committed.name}: {len(diff)} shared points, largest difference {max(diff):.1e}')
say(f'Check: frozen weights unchanged in every run: {all(r["frozen_unchanged"] for r in runs.values())}')
say('Trainable weights per condition: ' + ', '.join(f'{c} {runs[(seeds[0], SNAPSHOTS[0], c)]["n_trainable"]:,}' for c in conditions))

# ---- snapshots
say('\n===== Snapshots (taken from normal training) =====')
say('"loss if others perfect" applies the notebook\'s clamps to the snapshot without any training.')
for s in seeds:
    say(f'seed {s}: phase change (loss < half of log 2) at {base[s]["phase_change"] / 1000:.0f}k sequences')
    for n in SNAPSHOTS:
        q = base[s]['snapshots'][n]
        say(f'   {SNAPSHOT_NAMES[n]:15s} at {q["sequences"] / 1000:5.0f}k  loss {q["loss"]:.3f}  accuracy {q["acc"]:.3f}  '
            f'previous-token attention {q["prev3"]:.2f}  induction {q["induction"]:+.2f}  | loss if others perfect: '
            f'B {q["B_given_perfect_A_and_C"]:.3f}  C {q["C_given_perfect_match"]:.3f}')

# ---- onward training
say('\n===== Training onward from each snapshot: mean over seeds [min, max] =====')
say('Times are thousand sequences after the snapshot. "never" = not within the run.')
for c in conditions:
    say(f'\n--- {TITLES[c]} ---')
    say(f'  {"snapshot":15s} | loss at start        | loss after 100k      | loss at end of run   | time to loss < half log 2 | time to loss < 0.1 | accuracy at end')
    for n in SNAPSHOTS:
        rs = [runs[(s, n, c)] for s in seeds]
        say(f'  {SNAPSHOT_NAMES[n]:15s} | {spread([r["loss"][0] for r in rs])} | {spread([loss_at(r, 1e5) for r in rs])} | '
            f'{spread([r["loss"][-1] for r in rs])} | {spread([time_to(r, .5 * LOG2) for r in rs], 0)} | '
            f'{spread([time_to(r, .1) for r in rs], 0)} | {spread([r["acc"][-1] for r in rs])}')

say('\n===== For reference: sequences left until the phase change in the original run (thousands, per seed) =====')
for n in [n for n in SNAPSHOTS if n != 'final']:
    say(f'  {SNAPSHOT_NAMES[n]:15s} ' + ' '.join(f'{(base[s]["phase_change"] - base[s]["snapshots"][n]["sequences"]) / 1000:.0f}' for s in seeds))

say('\n===== Layer-1 previous-token attention (strongest head; chance 0.25): at the snapshot -> at end of run, mean over seeds =====')
for c in conditions:
    say(f'  {c:9s} ' + ' | '.join(f'{SNAPSHOT_NAMES[n]}: {np.mean([runs[(s, n, c)]["prev3"][0] for s in seeds]):.2f} -> '
                                  f'{np.mean([runs[(s, n, c)]["prev3"][-1] for s in seeds]):.2f}' for n in SNAPSHOTS))

# ---- figure: normal training with the snapshot points, then one panel per condition
n_panels = 1 + len(conditions)
n_rows = math.ceil(n_panels / 3)
fig, axes = plt.subplots(n_rows, 3, figsize=(17, 4.6 * n_rows + 0.6), squeeze=False)
ax = axes[0, 0]
for s in seeds:
    ax.plot(np.array(base[s]['sequences']) / 1000, base[s]['loss'], c='k', lw=1, alpha=.6)
    for n in SNAPSHOTS:
        q = base[s]['snapshots'][n]
        ax.plot(q['sequences'] / 1000, q['loss'], 'o', c=COLORS[n], ms=7, label=SNAPSHOT_NAMES[n] if s == seeds[0] else None)
ax.set(title=f'Normal training ({len(seeds)} seeds) and where the snapshots were taken', ylim=(-0.05 * args.ymax, args.ymax),
       ylabel='training loss', xlabel='# sequences seen (thousands)')
ax.legend(fontsize=8)
for ax, c in zip(axes.flat[1:], conditions):
    for n in SNAPSHOTS:
        for s in seeds:
            r = runs[(s, n, c)]; last = n == 'final'          # the end-of-training line sits at zero: draw it thick, on top
            ax.plot(np.array(r['sequences']) / 1000, r['loss'], c=COLORS[n], lw=2.2 if last else 1.1, alpha=.85, zorder=5 if last else 2)
    ax.set(title=TITLES[c], ylim=(-0.05 * args.ymax, args.ymax), ylabel='training loss', xlabel='# sequences after the snapshot (thousands)')
for ax in axes.flat[:n_panels]:
    ax.axhline(LOG2, c='k', ls='--', lw=.8); ax.grid(alpha=.3)
for ax in axes.flat[n_panels:]:
    ax.set_visible(False)
handles = [plt.Line2D([], [], c=COLORS[n], lw=2.2 if n == 'final' else 1.5, label='snapshot: ' + SNAPSHOT_NAMES[n]) for n in SNAPSHOTS]
fig.legend(handles=handles, loc='lower center', ncol=len(SNAPSHOTS), fontsize=10, frameon=False)
fig.suptitle('Plateau snapshot test, freeze version: continue training from a snapshot with only the named weights allowed to change\n'
             f'({args.classes} classes, {args.labels} labels, {len(seeds)} seeds; dashed line = log 2)', fontsize=12)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(root / 'snapshot_test.png', dpi=130)
(root / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(f'\nsaved {root / "snapshot_test.png"} and {root / "summary.txt"}')
