"""
Figures added or redrawn for the AAAI-27 camera-ready version.

Writes into paper_figures/camera_ready/ and reuses the style, colours and widths of
make_figures.py (which is imported only for those constants; its own figures are not redrawn).

  fig2_random_axis.png  Figure "random axis", redrawn from the in-fold rerun
                        (rebuttal/r2_random_axis_infold.json) instead of the leaky
                        numbers hard-coded in make_figures.py.
  fig3_forest.png       Participant-level forest plot (new in the camera-ready version).
                        Point = composite minus the participant's own matched-null mean;
                        bar = +/-1.96 SD of that participant's 200-draw null
                        (r11 for Int-A, r12 for Int-B); band = group mean effect with its
                        bootstrap 95% CI over participants (r8).
"""
import os, json
import numpy as np
import make_figures as MF          # style (rcParams) and constants only
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, os.pardir, 'olfactory_e2t_pretrain', 'plan123_intensity_text', 'rebuttal')
OUT = os.path.join(HERE, 'camera_ready')
os.makedirs(OUT, exist_ok=True)
WIDE = 6.9                         # two-column figure* width (text width is 7in)


def fig_random_axis_infold():
    S = json.load(open(os.path.join(R, 'r2_random_axis_infold.json')))['summary']
    regs = ['cv', 'detrend', 'zs', 'zs_detrend']
    labels = ['CV', 'detrend', 'zero-shot', 'ZS+detrend']
    g = lambda k: [S[f'AXIS|{r}'][k] for r in regs]
    text, rmean, rmin, rmax, integer = g('text'), g('rand_mean'), g('rand_min'), g('rand_max'), g('integer')
    pval = [f"{p:.2f}".lstrip('0') for p in g('p_text_vs_rand')]

    fig, ax = plt.subplots(figsize=(MF.COL, 1.95))
    x = np.arange(len(regs))
    for xi, lo, hi in zip(x, rmin, rmax):
        ax.add_patch(plt.Rectangle((xi - 0.26, lo), 0.52, hi - lo, facecolor=MF.C_BAND, alpha=0.45,
                                   edgecolor=MF.C_BAND, linewidth=0.6, zorder=1))
    ax.plot([], [], marker='s', color=MF.C_BAND, alpha=0.65, markeredgecolor=MF.C_BAND,
            linestyle='none', markersize=6, label='20 random codes (range)')
    ax.plot(x, rmean, linestyle='--', color=MF.C_BAND, linewidth=1.0, zorder=2)
    ax.plot(x, text, marker='o', linestyle='none', color=MF.C_MAIN, markersize=5, zorder=4,
            label='text ladder (SBERT, 384-d)')
    ax.plot(x, integer, marker='^', linestyle='none', markerfacecolor='white', markeredgecolor=MF.C_ALT,
            markeredgewidth=1.1, markersize=5, zorder=3, label='plain integer 0–6 (1-d)')
    for xi in x:
        top = max(rmax[xi], text[xi], integer[xi])
        ax.text(xi, top + 0.005, 'p=' + pval[xi], ha='center', fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylabel('Spearman $\\rho$')
    ax.set_ylim(0.02, 0.140)
    ax.legend(frameon=False, loc='lower left', handletextpad=0.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(os.path.join(OUT, 'fig2_random_axis.png'))
    plt.close(fig)
    print('[ok] fig2_random_axis.png (in-fold)', [round(v, 4) for v in text])


def fig_forest():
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
    # the effects must equal r8's group effects exactly (same per-participant values)
    for k, (e, _) in arms.items():
        assert abs(e.mean() - S8[k]['effect']) < 1e-12, (k, e.mean(), S8[k]['effect'])
    lo_all = min((e - 1.96 * s).min() for e, s in arms.values())
    hi_all = max((e + 1.96 * s).max() for e, s in arms.values())
    pad = 0.04
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.05), sharey=True,
                            gridspec_kw=dict(width_ratios=[len(arms[k][0]) for k in arms], wspace=0.06))
    for ax, (name, (e, s)) in zip(axs, arms.items()):
        o = np.argsort(e)
        e, s = e[o], s[o]
        x = np.arange(1, len(e) + 1)
        m, (clo, chi) = S8[name]['effect'], S8[name]['ci95']
        ax.axhspan(clo, chi, color=MF.C_ALT, alpha=0.16, linewidth=0, zorder=0)
        ax.axhline(m, color=MF.C_ALT, linewidth=1.0, zorder=1)
        ax.axhline(0, color='black', linewidth=0.6, linestyle=':', zorder=1)
        ax.errorbar(x, e, yerr=1.96 * s, fmt='none', ecolor='0.62', elinewidth=0.55, capsize=0, zorder=2)
        pos = e > 0
        ax.plot(x[pos], e[pos], 'o', color=MF.C_MAIN, markersize=2.6, zorder=3)
        ax.plot(x[~pos], e[~pos], 'o', markerfacecolor='white', markeredgecolor=MF.C_NULL,
                markeredgewidth=0.7, markersize=2.6, zorder=3)
        ax.set_xlim(0, len(e) + 1)
        ax.set_xticks([])
        ax.set_xlabel('participants, sorted')
        above = S8[name]['n_above_own_null']
        f = lambda v: f'{v:+.3f}'.replace('-', '−')
        ax.set_title(f'{name} (n = {len(e)})', fontsize=7.5)
        ax.text(0.03, 0.97, f'mean {f(m)}\n95% CI [{f(clo)}, {f(chi)}]\n{above}/{len(e)} above own null',
                transform=ax.transAxes, ha='left', va='top', fontsize=6, linespacing=1.15)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('composite $\\rho$ minus own null')
    axs[0].set_ylim(lo_all - pad, hi_all + pad)
    fig.savefig(os.path.join(OUT, 'fig3_forest.png'))
    plt.close(fig)
    print('[ok] fig3_forest.png', {k: round(float(v[0].mean()), 4) for k, v in arms.items()})


if __name__ == '__main__':
    fig_random_axis_infold()
    fig_forest()
