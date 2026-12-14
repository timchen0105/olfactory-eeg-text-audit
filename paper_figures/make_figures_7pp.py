"""
Figures 1 and 2 of the published paper (seven pages), written to published/.

Same data, colours and encodings as make_figures.py / make_figures_camera_ready.py, redrawn at
their printed size (one 3.3in column) so that every label is 9pt, as the AAAI kit requires
("Labels and other text with the actual illustration must be at least nine-point type").
Include them with width=\\columnwidth: the PNG is drawn at that width, so nothing is scaled.

  fig_concept_col.png  the pipeline (was the two-column fig0_concept.png)
  fig_forest_col.png   every participant's composite minus own null (was fig3_forest.png);
                       the per-arm means, CIs and counts are in the text, not in the panel
"""
import os, json
import numpy as np
import make_figures as MF          # style (rcParams) and colours only
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, os.pardir, 'olfactory_e2t_pretrain', 'plan123_intensity_text', 'rebuttal')
OUT = os.path.join(HERE, 'published')
os.makedirs(OUT, exist_ok=True)
COLW = 3.30                         # AAAI column width (7in text, 0.375in gutter)
FS = 9                              # kit minimum for text inside a figure
plt.rcParams.update({'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
                     'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
                     'savefig.bbox': None, 'mathtext.fontset': 'stix'})


def fig_forest_col():
    A = json.load(open(os.path.join(R, 'r11_conc_stratified.json')))['per_subject']
    B = json.load(open(os.path.join(R, 'r12_intb_null_spread.json')))
    S8 = json.load(open(os.path.join(R, 'r8_participants.json')))['summary']
    arms = {
        'Int-A': (np.array([v['pD_both'] - v['NULLx|pD_both'] for v in A.values()]),
                  np.array([v['NULLx_sd|pD_both'] for v in A.values()])),
        'Int-B2': (np.array([r['comp'] - r['null'] for r in B['Int-B2']['rows']]),
                   np.array([r['null_sd'] for r in B['Int-B2']['rows']])),
        'Int-B1': (np.array([r['comp'] - r['null'] for r in B['Int-B1']['rows']]),
                   np.array([r['null_sd'] for r in B['Int-B1']['rows']])),
    }
    for k, (e, _) in arms.items():   # identical per-participant values to r8's group effects
        assert abs(e.mean() - S8[k]['effect']) < 1e-12, (k, e.mean(), S8[k]['effect'])

    fig = plt.figure(figsize=(COLW, 1.62))
    ax = fig.add_axes([0.155, 0.17, 0.835, 0.80])
    gap, x0, ticks = 5, 0, []
    for name, (e, s) in arms.items():
        o = np.argsort(e)
        e, s = e[o], s[o]
        x = x0 + np.arange(1, len(e) + 1)
        m, (clo, chi) = S8[name]['effect'], S8[name]['ci95']
        ax.fill_between([x[0] - 0.6, x[-1] + 0.6], clo, chi, color=MF.C_ALT, alpha=0.18,
                        linewidth=0, zorder=0)
        ax.plot([x[0] - 0.6, x[-1] + 0.6], [m, m], color=MF.C_ALT, lw=1.0, zorder=1)
        ax.errorbar(x, e, yerr=1.96 * s, fmt='none', ecolor='0.68', elinewidth=0.45, capsize=0,
                    zorder=2)
        pos = e > 0
        ax.plot(x[pos], e[pos], 'o', color=MF.C_MAIN, ms=2.3, mew=0, zorder=3)
        ax.plot(x[~pos], e[~pos], 'o', mfc='white', mec=MF.C_NULL, mew=0.55, ms=2.3, zorder=3)
        ticks.append(((x[0] + x[-1]) / 2, f'{name} ({len(e)})'))
        x0 = x[-1] + gap
    ax.axhline(0, color='black', lw=0.5, ls=':', zorder=1)
    ax.set_xlim(-0.5, x0 - gap + 1.5)
    ax.set_xticks([t for t, _ in ticks])
    ax.set_xticklabels([l for _, l in ticks])
    ax.tick_params(axis='x', length=0, pad=2)
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_yticklabels(['−0.5', '0', '0.5'])
    ax.set_ylabel('composite $\\rho$ − own null', labelpad=1)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(os.path.join(OUT, 'fig_forest_col.png'), dpi=600)
    plt.close(fig)
    print('[ok] fig_forest_col.png', {k: round(float(v[0].mean()), 4) for k, v in arms.items()})


def fig_concept_col():
    """Row 1: EEG -> band power -> ridge W -> sentence space with the seven-rung ladder.
    Row 2: where the training rung comes from (the participant's own rating; the phrases are
    never shown to anyone), and the two read-outs."""
    H = 1.50
    fig = plt.figure(figsize=(COLW, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ux = 100.0
    uy = ux * H / COLW                # equal aspect: one unit is the same length on both axes
    ax.set_xlim(0, ux); ax.set_ylim(0, uy); ax.axis('off')

    def box(x, y, w, h, fc='white', lw=0.7):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor='black', linewidth=lw,
                                   zorder=2))

    def arrow(x0, y0, x1, y1, color='black', lw=0.7):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), zorder=3,
                    arrowprops=dict(arrowstyle='-|>', lw=lw, color=color, shrinkA=0, shrinkB=0,
                                    mutation_scale=7))

    top = uy - 3.0                    # centre line of the row-1 captions
    r1y, r1h = 24.0, 15.0             # row-1 boxes
    mid = r1y + r1h / 2
    # 1. single-trial EEG
    box(1.0, r1y, 22.0, r1h, MF.TINT[0])
    t = np.linspace(0, 1, 160)
    rng = np.random.default_rng(3)
    for i in range(4):
        yy = r1y + r1h - 3.0 - 3.0 * i
        sgl = np.cumsum(rng.standard_normal(len(t))) * 0.18
        sgl -= sgl.mean()
        ax.plot(2.0 + t * 20.0, yy + np.clip(sgl, -1.1, 1.1), lw=0.45, color='0.15', zorder=3)
    ax.plot([6.0, 6.0], [r1y + 0.6, r1y + r1h - 0.6], lw=0.5, ls=':', color='0.45', zorder=3)
    ax.text(12.0, top, 'EEG trial', ha='center', va='center')
    arrow(23.6, mid, 31.4, mid)
    # 2. log band power, 6 bands x 4 ROIs
    box(32.0, r1y, 21.0, r1h, MF.TINT[1])
    for r in range(4):
        for c in range(6):
            v = 0.30 + 0.55 * ((r * 6 + c) % 5) / 4.0
            ax.add_patch(plt.Rectangle((33.4 + c * 3.0, r1y + 1.3 + r * 3.2), 2.5, 2.7,
                                       facecolor=plt.cm.Blues(0.15 + 0.75 * v), edgecolor='0.6',
                                       linewidth=0.25, zorder=3))
    ax.text(42.5, top, 'band power', ha='center', va='center')
    arrow(53.6, mid, 61.4, mid)
    ax.text(57.5, mid + 1.6, '$\\mathbf{W}$', ha='center', va='bottom')
    # 3. frozen sentence-embedding space with the seven-rung ladder
    box(62.0, r1y, 37.0, r1h, MF.TINT[2])
    lx = np.linspace(66.0, 95.5, 7)
    ly = r1y + 3.4 + 5.6 * np.sin(np.linspace(0.15, 2.0, 7))
    ax.plot(lx, ly, lw=0.6, ls='--', color='0.55', zorder=3)
    ax.scatter(lx, ly, s=11, c=plt.cm.Blues(np.linspace(0.40, 0.98, 7)), edgecolor='none',
               zorder=4)
    wx, wy = 83.0, r1y + r1h - 2.4
    ax.scatter([wx], [wy], s=16, facecolor='white', edgecolor=MF.C_ALT, linewidth=0.9, zorder=5)
    ax.text(wx - 1.8, wy, '$\\mathbf{Wx}$', ha='right', va='center')
    ax.plot([wx, lx[4]], [wy, ly[4]], lw=0.75, ls=(0, (1.2, 1.2)), color=MF.C_ALT, zorder=4)
    ax.scatter([lx[4]], [ly[4]], s=42, facecolor='none', edgecolor=MF.C_ALT, linewidth=0.85,
               zorder=6)
    ax.text(lx[0], ly[0] + 3.3, '$\\mathbf{e}_0$', ha='center', va='center')
    ax.text(lx[-1], ly[-1] + 3.3, '$\\mathbf{e}_6$', ha='center', va='center')
    ax.text(80.5, top, 'sentence space $\\mathbb{R}^{384}$', ha='center', va='center')

    # row 2: where the rung comes from (left) and the two read-outs (right)
    r2y, r2h = 0.8, 9.0
    ax.text(1.0, 16.6, 'rung = septile of the', ha='left', va='center', color='0.2')
    ax.text(1.0, 11.4, 'participant\u2019s own rating', ha='left', va='center', color='0.2')
    ax.text(1.0, 4.6, 'rung 5 \u2192 \u201ca strong smell\u201d', ha='left', va='center',
            color='0.2')
    arrow(41.5, 15.5, 61.6, r1y + 2.2, color='0.45', lw=0.6)
    box(52.5, r2y, 26.0, r2h)
    ax.text(65.5, r2y + r2h / 2, 'nearest phrase', ha='center', va='center')
    box(80.5, r2y, 18.5, r2h)
    ax.text(89.75, r2y + r2h / 2, 'axis $\\langle\\cdot,\\mathbf{u}\\rangle$', ha='center',
            va='center')
    arrow(70.0, r1y - 0.3, 66.5, r2y + r2h + 0.4)
    arrow(89.75, r1y - 0.3, 89.75, r2y + r2h + 0.4)
    fig.savefig(os.path.join(OUT, 'fig_concept_col.png'), dpi=600)
    plt.close(fig)
    print('[ok] fig_concept_col.png')


if __name__ == '__main__':
    fig_forest_col()
    fig_concept_col()
