"""Figures of the final report, from the evaluate.py JSON files in report/results/val300 (and, for the chunk-length
curve, the 100-scene table of notes/v3/chunk/README.md).

    python report/final/make_figures.py --results report/results/val300 --out report/final/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Validated categorical slots (light surface) and text inks.
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
SEQ = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
    'axes.edgecolor': MUTED, 'axes.labelcolor': TEXT, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'text.color': TEXT, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'legend.frameon': False, 'pdf.fonttype': 42,
    'axes.titlelocation': 'left', 'axes.titleweight': 'bold'})

# 100 val scenes x sample seeds 0, 2, 3, control final/ pair (notes/v3/chunk/README.md, "Results").
# k -> (mean final boxes, mean peak boxes, actor + WM seconds per episode)
CHUNK = {
    'no WM, 1 sample': {1: (2.547, 3.023, 58.5), 2: (2.627, 3.027, 28.0), 4: (2.403, 2.897, 15.3),
                        8: (2.143, 2.770, 9.1), 16: (2.010, 2.467, 6.4)},
    'WM ranks 32 samples': {1: (2.490, 3.000, 161.0), 2: (2.530, 2.990, 77.6), 4: (2.680, 3.140, 36.2),
                            8: (2.470, 2.987, 18.2), 16: (2.527, 3.047, 10.1)},
}


def load(results, run):
    episodes = {}
    for f in sorted((results/run).glob('*.json')):
        r = json.loads(f.read_text())
        for e in r.get('episodes', []):
            episodes[(e['scene_seed'], r['sample_seed'])] = e
    if len(episodes) != 900:
        raise SystemExit(f'{run}: {len(episodes)} episodes, expected 900')
    return episodes


def scene_ci(episodes, key, n=2000, seed=0):
    per = {}
    for (scene, _), e in episodes.items():
        per.setdefault(scene, []).append(float(e[key]))
    means = np.array([np.mean(v) for v in per.values()])
    draws = means[np.random.default_rng(seed).integers(len(means), size=(n, len(means)))].mean(1)
    return float(means.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, linewidth=.6)
    ax.set_axisbelow(True)


def official(results, out):
    runs = [('baseline-policy', 'Course policy', AQUA), ('baseline-planner', 'Course planner', ORANGE),
            ('main', 'Ours (D-32-X4)', BLUE)]
    fig, ax = plt.subplots(figsize=(4.6, 2.1))
    x = np.arange(4)
    width = .26
    for i, (run, label, color) in enumerate(runs):
        ep = load(results, run).values()
        share = [100*np.mean([e['max_placed'] >= c for e in ep]) for c in range(1, 5)]
        bars = ax.bar(x+(i-1)*width, share, width, color=color, edgecolor='white', linewidth=1, label=label)
        for b, v in zip(bars, share):
            ax.text(b.get_x()+b.get_width()/2, v+1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=6.5,
                    color=TEXT if run == 'main' else MUTED)
    ax.set_xticks(x, ['≥ 1 box', '≥ 2 boxes', '≥ 3 boxes', '4 boxes'])
    ax.set_ylabel('Episodes reaching it (%)')
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    grid(ax)
    ax.legend(loc='upper right', ncol=3, fontsize=7, handlelength=1, columnspacing=1, bbox_to_anchor=(1, 1.1))
    fig.tight_layout()
    fig.savefig(out/'official.pdf')
    fig.savefig(out/'official.png', dpi=200)


def chunk(out):
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.1))
    colors = {'no WM, 1 sample': ORANGE, 'WM ranks 32 samples': BLUE}
    ks = [1, 2, 4, 8, 16]
    for ax, idx, title in ((axes[0], 1, 'Mean boxes (peak)'), (axes[1], 0, 'Final boxes')):
        for name, rows in CHUNK.items():
            y = [rows[k][idx] for k in ks]
            ax.plot(ks, y, color=colors[name], linewidth=1.6, marker='o', markersize=4,
                    markeredgecolor='white', markeredgewidth=.8, label=name)
        ax.set_xscale('log', base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel('Blocks executed per sample (k)')
        ax.set_title(title)
        grid(ax)
    axes[0].set_ylim(2.35, 3.25)
    axes[1].set_ylim(1.9, 2.8)
    sub = CHUNK['WM ranks 32 samples'][4]
    for ax, idx in ((axes[0], 1), (axes[1], 0)):
        ax.annotate('submitted', (4, sub[idx]), xytext=(6, 9), textcoords='offset points', fontsize=6.5, color=TEXT,
                    arrowprops=dict(arrowstyle='-', color=MUTED, linewidth=.6))
    axes[0].legend(loc='lower left', fontsize=6.5, handlelength=1.5)
    ax = axes[2]
    for name, rows in CHUNK.items():
        xs = [rows[k][2] for k in ks]
        ys = [rows[k][1] for k in ks]
        ax.plot(xs, ys, color=colors[name], linewidth=1.6, marker='o', markersize=4, markeredgecolor='white',
                markeredgewidth=.8)
        for k, xv, yv in zip(ks, xs, ys):
            if k in (1, 16):
                ax.annotate(f'k={k}', (xv, yv), xytext=(0, -10 if name.startswith('no') else 5),
                            textcoords='offset points', fontsize=6, color=MUTED, ha='center')
    ax.set_xscale('log')
    ax.set_xticks([5, 10, 20, 50, 100, 200], ['5', '10', '20', '50', '100', '200'])
    ax.minorticks_off()
    ax.set_xlabel('Planning compute (s / episode)')
    ax.set_title('Mean boxes vs. compute')
    ax.set_ylim(2.35, 3.25)
    grid(ax, 'both')
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out/'chunk.pdf')
    fig.savefig(out/'chunk.png', dpi=200)


def stages(results, out):
    rows = [('baseline-policy', 'Course policy (no goal)'), ('v2-d1', 'v2: course policy + goal adapter'),
            ('v3-d1', 'v3: distilled actor'), ('v3fh-d1', 'v3-FH: + frame history'),
            ('joint-d1', 'v3-FH + joint finetune'), None,
            ('v3fh-x4', 'v3-FH, course WM'), ('main', 'v3-FH + joint finetune (ours)')]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    y = 0
    ticks, labels = [], []
    for row in rows:
        if row is None:
            y += .9
            continue
        run, label = row
        ep = load(results, run)
        for key, color, dy in (('max_placed', BLUE, -.13), ('final_count', ORANGE, .13)):
            m, lo, hi = scene_ci(ep, key)
            ax.plot([lo, hi], [y+dy, y+dy], color=color, linewidth=1.4, solid_capstyle='round')
            ax.plot(m, y+dy, 'o', color=color, markersize=4.5, markeredgecolor='white', markeredgewidth=.8)
            if key == 'max_placed':
                ax.text(hi+.04, y+dy, f'{m:.2f}', va='center', fontsize=6.5, color=TEXT)
        ticks.append(y)
        labels.append(label)
        y += 1
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlim(.9, 3.35)
    ax.set_xlabel('Boxes per episode (mean, 95% scene-bootstrap interval)')
    grid(ax, 'x')
    ax.tick_params(axis='y', length=0)
    ax.text(.92, -.75, 'Actor alone, one sample per block', fontsize=6.5, color=MUTED, style='italic')
    ax.text(.92, 5.2, 'Submitted planner (D-32-X4)', fontsize=6.5, color=MUTED, style='italic', va='center')
    ax.plot([], [], 'o', color=BLUE, markersize=4.5, label='Mean boxes (peak)')
    ax.plot([], [], 'o', color=ORANGE, markersize=4.5, label='Final boxes')
    ax.legend(loc='lower left', fontsize=6.5, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(out/'stages.pdf')
    fig.savefig(out/'stages.png', dpi=200)


def failures(results, out):
    ep = list(load(results, 'main').values())
    counts = np.zeros((5, 5), int)
    for e in ep:
        counts[e['max_placed'], e['final_count']] += 1
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.6, 2.2), gridspec_kw=dict(width_ratios=[1.05, 1]))
    levels = [0, 1, 10, 30, 60, 120, 240, 400]
    color_index = np.digitize(counts, levels[1:])
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(['#ffffff']+SEQ)
    ax.pcolormesh(np.arange(6)-.5, np.arange(6)-.5, color_index, cmap=cmap, vmin=0, vmax=len(SEQ),
                  edgecolors='white', linewidth=1.5)
    ax.set_aspect('equal')
    for p in range(5):
        for f in range(5):
            if counts[p, f]:
                dark = color_index[p, f] >= 4
                ax.text(f, p, str(counts[p, f]), ha='center', va='center', fontsize=6.5,
                        color='white' if dark else TEXT)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xlabel('Final boxes')
    ax.set_ylabel('Peak boxes')
    ax.set_title('Peak vs. final boxes')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    peaks = [1, 2, 3, 4]
    share = [100*np.mean([e['final_count'] < p for e in ep if e['max_placed'] == p]) for p in peaks]
    n = [sum(e['max_placed'] == p for e in ep) for p in peaks]
    bars = bx.bar(peaks, share, .55, color=BLUE, edgecolor='white', linewidth=1)
    for b, v, k in zip(bars, share, n):
        bx.text(b.get_x()+b.get_width()/2, v+1.5, f'{v:.0f}%', ha='center', va='bottom', fontsize=6.5)
    bx.set_xticks(peaks, [f'{p}\nn={k}' for p, k in zip(peaks, n)])
    bx.set_xlabel('Peak boxes')
    bx.set_ylabel('Ending below peak (%)')
    bx.set_ylim(0, 82)
    bx.set_title('Lost after the peak')
    grid(bx)
    fig.tight_layout(w_pad=3)
    fig.savefig(out/'failures.pdf')
    fig.savefig(out/'failures.png', dpi=200)


def method(out):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(6.6, 2.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    trained, plain = '#cce3fd', '#f2f2f2'
    boxes = {
        'frame': (.065, .70, .11, .2, 'Frame $x_t$\n(front | side)', plain),
        'enc': (.215, .70, .11, .2, 'Encoder $E$', trained),
        'sub': (.065, .22, .11, .2, 'Subgoal images\n(every 80 steps)', plain),
        'adv': (.215, .22, .11, .2, '$E$ + subgoal\nadvance rule', trained),
        'hist': (.40, .86, .19, .12, '3 past latents, 8 past blocks', plain),
        'actor': (.40, .50, .13, .26, 'Goal actor $\\pi_\\theta$\n(rectified flow)\n32 chunks', trained),
        'wm': (.585, .50, .13, .26, 'World model $f_\\phi$\n16-block rollouts\nfrom $z_{t-2:t}$', trained),
        'score': (.765, .50, .13, .26, 'Score\n$\\min_j\\ ||\\hat{z}_j - g_m||^2$\npick the best', plain),
        'exec': (.93, .50, .12, .26, 'Execute\nblocks 1-4,\nthen re-plan', plain),
    }
    for x, y, w, h, text, color in boxes.values():
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle='round,pad=0.005,rounding_size=0.015',
                                    facecolor=color, edgecolor=MUTED, linewidth=.7))
        ax.text(x, y, text, ha='center', va='center', fontsize=6.8, color=TEXT, linespacing=1.25)

    def arrow(a, b, label=None, dashed=False, rad=0., lx=0., ly=.035):
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=MUTED, linewidth=.8, shrinkA=0,
                                                        shrinkB=0, linestyle='--' if dashed else '-',
                                                        connectionstyle=f'arc3,rad={rad}', mutation_scale=7))
        if label:
            ax.text((a[0]+b[0])/2+lx, (a[1]+b[1])/2+ly, label, ha='center', va='bottom', fontsize=6.3, color=MUTED)
    arrow((.12, .70), (.16, .70))
    arrow((.12, .22), (.16, .22))
    arrow((.27, .70), (.335, .56), '$z_t$', lx=-.01)
    arrow((.27, .22), (.335, .44), '$g_m$', lx=-.01, ly=-.07)
    arrow((.40, .80), (.40, .63))
    arrow((.465, .50), (.52, .50))
    arrow((.65, .50), (.70, .50))
    arrow((.83, .50), (.87, .50))
    arrow((.27, .19), (.765, .37), '$g_m$', dashed=True, rad=.12, lx=.12, ly=-.12)
    ax.add_patch(FancyBboxPatch((.80, .885), .018, .04, boxstyle='round,pad=0.002', facecolor=trained,
                                edgecolor=MUTED, linewidth=.6))
    ax.text(.825, .905, 'finetuned jointly', va='center', fontsize=6.3, color=MUTED)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out/'method.pdf')
    fig.savefig(out/'method.png', dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, default=Path('report/results/val300'))
    p.add_argument('--out', type=Path, default=Path('report/final/figures'))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    method(a.out)
    official(a.results, a.out)
    chunk(a.out)
    stages(a.results, a.out)
    failures(a.results, a.out)
    print('wrote', sorted(f.name for f in a.out.glob('*.pdf')))


if __name__ == '__main__':
    main()
