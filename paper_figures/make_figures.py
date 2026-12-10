"""
Figures for the AAAI-27 submission.

AAAI hard constraints encoded here:
  * Output is 600-dpi PNG, not PDF.  A raster has no font objects at all, which clears
    BOTH the Type-3 ban AND the rule that "fonts that require non-English language
    support (CID and Identity-H) must be converted to outlines" -- matplotlib's vector
    backend emits Identity-H for every glyph, including mathtext.  pdf.fonttype is left
    at 42 anyway so that any future PDF export is not silently Type 3.
  * No colour-only encoding: every series is distinguished by marker AND linestyle AND
    fill, so the figure survives grayscale conversion.
  * Column width is 3.3in; we draw slightly narrower to avoid overfull boxes.
"""
import os
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({
    'pdf.fonttype': 42,          # <-- the one that matters
    'ps.fonttype': 42,
    'font.family': 'serif',
    'font.serif': ['Nimbus Roman', 'Times New Roman', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 6.5,
    'axes.linewidth': 0.6,
    'lines.linewidth': 1.1,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.01,
    'savefig.dpi': 600,          # AAAI requires >= 300 dpi
})
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
COL = 3.15   # slightly under the 3.3in column

# Okabe-Ito colourblind-safe hues.  Yellow is deliberately omitted: the AAAI instructions
# warn that "yellow can disappear" when the archival version is printed in grayscale.
# Colour is used only as a REDUNDANT layer -- every series also differs in marker, linestyle
# or fill, so each figure is still decipherable with the colour thrown away, which is what
# "your paper must be decipherable without using color for distinction" requires.
C_MAIN = '#0072B2'   # blue        -- the real / text series, and the target path
C_ALT  = '#D55E00'   # vermillion  -- the comparison series, and the read-out action
C_BAND = '#56B4E9'   # sky blue    -- the random-code band
C_NULL = '#5A5A5A'   # grey        -- permutation nulls
TINT   = ['#EEF3F8', '#FBF1E8', '#EDF6F1']   # very light stage tints (grouping only)


# ----------------------------------------------------------------- Figure 0 (teaser)
def fig_concept():
    """Pipeline overview for the top of page 1.

    Drawn to be accurate rather than flattering: the rating -> quantise -> sentence step is
    shown explicitly, because that is where the text actually enters (nothing linguistic is
    ever presented to the participant), and both read-outs are drawn because the paper's
    positive result survives in only one of them.
    """
    fig, ax = plt.subplots(figsize=(6.9, 1.58))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis('off')

    def box(x, y, w, h, fc='white'):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor='black',
                                   linewidth=0.7, zorder=2))

    def arrow(x0, x1, y, label='', dy=1.6):
        ax.annotate('', xy=(x1, y), xytext=(x0, y), zorder=3,
                    arrowprops=dict(arrowstyle='-|>', lw=0.7, color='black',
                                    shrinkA=0, shrinkB=0))
        if label:
            ax.text((x0 + x1) / 2, y + dy, label, ha='center', va='bottom', fontsize=6.6)

    # ---- 1. single-trial EEG, 4 ROI channels
    box(1, 12, 15, 17, TINT[0])
    t = np.linspace(0, 1, 220)
    rng = np.random.default_rng(3)
    for i in range(4):
        y = 26.0 - 3.6 * i
        s = np.cumsum(rng.standard_normal(len(t))) * 0.22
        s -= s.mean()
        ax.plot(1.8 + t * 13.4, y + np.clip(s, -1.3, 1.3), lw=0.45, color='0.15', zorder=3)
    ax.plot([4.6, 4.6], [12.6, 28.4], lw=0.5, ls=':', color='0.45', zorder=3)
    ax.text(8.5, 9.0, '$-1$ to $+3.85$ s', ha='center', fontsize=6.2, color='0.35')
    ax.text(8.5, 30.6, 'single trial, 4 OB/PC ROI', ha='center', fontsize=6.9)

    arrow(16.5, 23.5, 20.5, 'Welch')

    # ---- 2. band power 6 x 4
    box(24, 12, 13, 17, TINT[1])
    for r in range(4):
        for c in range(6):
            v = 0.30 + 0.55 * ((r * 6 + c) % 5) / 4.0
            ax.add_patch(plt.Rectangle((25.2 + c * 1.85, 14.0 + r * 3.1), 1.55, 2.6,
                                       facecolor=plt.cm.Blues(0.15 + 0.75 * v), edgecolor='0.6',
                                       linewidth=0.25, zorder=3))
    ax.text(30.5, 30.6, 'log band power  $6{\\times}4{=}24$', ha='center', fontsize=6.9)

    arrow(37.5, 45.5, 20.5, 'ridge $\\mathbf{W}$')

    # ---- 3. the frozen sentence-embedding space with the seven-rung ladder
    box(46, 12, 24, 17, TINT[2])
    lx = np.linspace(48.6, 67.4, 7)
    ly = 18.0 + 4.2 * np.sin(np.linspace(0.15, 2.0, 7))
    ax.plot(lx, ly, lw=0.6, ls='--', color='0.55', zorder=3)
    ax.scatter(lx, ly, s=13, c=plt.cm.Blues(np.linspace(0.40, 0.98, 7)),
               edgecolor='none', zorder=4)
    # placed so that rung 4 is unambiguously the nearest, with enough separation that the
    # "retrieve the nearest rung" link is still visible at print size
    ax.scatter([61.5], [27.0], s=22, facecolor='white', edgecolor=C_ALT,
               linewidth=1.0, marker='o', zorder=5)
    ax.text(60.1, 27.0, '$\\mathbf{Wx}$', ha='right', va='center', fontsize=6.8)
    ax.plot([61.5, lx[4]], [27.0, ly[4]], lw=0.75, ls=(0, (1.2, 1.2)), color=C_ALT, zorder=4)
    # ring the retrieved rung: the nearest-neighbour margin (4.89 vs 5.57) is too small to read
    # off the drawing, so mark the winner rather than rely on the reader measuring distances
    ax.scatter([lx[4]], [ly[4]], s=58, facecolor='none', edgecolor=C_ALT, linewidth=0.9,
               zorder=6)
    ax.text(48.0, ly[0] - 2.6, '$\\mathbf{e}_0$', ha='center', fontsize=6.6)
    ax.text(68.2, ly[-1] + 1.9, '$\\mathbf{e}_6$', ha='center', fontsize=6.6)
    ax.text(58, 30.6, 'frozen sentence encoder, $\\mathbb{R}^{384}$', ha='center', fontsize=6.9)

    # ---- where the training target comes from: the participant gives a NUMBER, and we attach
    # the sentence to it post hoc.  No language is presented to the participant at any point.
    ax.annotate('', xy=(58, 12.2), xytext=(58, 8.0), zorder=3,
                arrowprops=dict(arrowstyle='-|>', lw=0.6, color='0.4'))
    ax.text(58, 5.4, 'rungs come from the participant\'s rating: '
                     '$r$ $\\rightarrow$ quantise $\\rightarrow$ "a strong smell"',
            ha='center', fontsize=6.6, color='0.2')

    # ---- 4. the two read-outs
    arrow(70.5, 77.5, 24.5)
    arrow(70.5, 77.5, 16.5)
    box(78, 21.5, 21, 7.5)
    ax.text(88.5, 25.2, 'argmax$_k\\,\\cos$  $\\rightarrow$  phrase', ha='center',
            va='center', fontsize=6.8)
    box(78, 13.0, 21, 7.5)
    ax.text(88.5, 16.7, '$\\langle\\cdot,\\mathbf{u}\\rangle$  $\\rightarrow$  '
                        'Spearman $\\rho$', ha='center', va='center', fontsize=6.8)
    ax.text(99.4, 30.0, 'discrete', ha='right', fontsize=6.0, color='0.35')
    ax.text(99.4, 11.0, 'continuous', ha='right', fontsize=6.0, color='0.35')

    # ---- evaluation protocol strip
    ax.add_patch(plt.Rectangle((1, 34.2), 98, 5.0, facecolor='0.93', edgecolor='0.6',
                               linewidth=0.5, zorder=1))
    ax.text(50, 36.7, 'trained on the other odorants and on air, drift removed in-fold; '
                      'scored $\\it{within}$ the held-out odorant',
            ha='center', va='center', fontsize=6.9)

    fig.savefig(os.path.join(OUT, 'fig0_concept.png'))
    plt.close(fig)
    print('[ok] fig0_concept.png')


# ----------------------------------------------------------------- Figure 1
def fig_main():
    """The pseudo-trial averaging curve.

    Panel (a) of the earlier version -- three bars for Int-A and Int-B2 across the control
    ladder -- was dropped: those six numbers are printed in Table 2 with their significance,
    so the bars carried no information the table lacks, and the space buys the concept figure.
    """
    fig, b = plt.subplots(figsize=(COL, 1.72))

    # Values are the in-fold-detrended rerun (t7hj2_averaging_is_it_real.py), so this panel and
    # Table 2 are computed the same way. n is annotated because the pseudo-trial construction
    # drops participants as k grows (45 -> 9 by k=6).
    ks = [1, 2, 3, 4, 6]
    rho = [0.0786, 0.0881, 0.0920, 0.1382, 0.0952]
    nul = [-0.0023, -0.0139, 0.0022, 0.0038, 0.0425]
    ns = [45, 45, 45, 45, 9]
    b.plot(ks, rho, marker='o', color=C_MAIN, markersize=4, label='held-out $\\rho$')
    b.plot(ks, nul, marker='s', linestyle='--', color=C_NULL, markersize=3.5,
           markerfacecolor='white', label='matched permutation null')
    b.axhline(0, color='black', linewidth=0.6, linestyle=':')
    for x, y, n in zip(ks, rho, ns):
        if n < 45:
            b.annotate(f'n={n}', xy=(x, y), xytext=(x - 0.95, y + 0.032), fontsize=6,
                       arrowprops=dict(arrowstyle='->', lw=0.5, color='0.35'))
    b.set_xlim(0.6, 6.5)
    b.set_xticks(ks)
    b.set_xlabel('trials averaged per pseudo-trial, $k$')
    b.set_ylabel('Spearman $\\rho$')
    b.set_ylim(-0.025, 0.205)
    b.legend(frameon=False, loc='upper left', fontsize=6.8)
    b.spines[['top', 'right']].set_visible(False)

    fig.savefig(os.path.join(OUT, 'fig1_main.png'))
    plt.close(fig)
    print('[ok] fig1_main.png')


# ----------------------------------------------------------------- Figure 2
def fig_random_axis():
    """The money figure: the text ladder sits INSIDE the random-axis band."""
    regimes = ['CV', 'detrend', 'zero-shot', 'ZS+detrend']
    text = [0.0693, 0.0550, 0.0862, 0.0763]
    rmean = [0.0597, 0.0629, 0.0950, 0.0778]
    rmin = [0.0531, 0.0611, 0.0812, 0.0740]
    rmax = [0.0665, 0.0650, 0.1056, 0.0822]
    integer = [0.0843, 0.0596, 0.1241, 0.0819]
    pval = ['.21', '.21', '.41', '.84']

    fig, ax = plt.subplots(figsize=(COL, 1.95))
    x = np.arange(len(regimes))

    # random-axis band: min-max across 20 draws
    for xi, lo, hi in zip(x, rmin, rmax):
        ax.add_patch(plt.Rectangle((xi - 0.26, lo), 0.52, hi - lo,
                                   facecolor=C_BAND, alpha=0.45, edgecolor=C_BAND,
                                   linewidth=0.6, zorder=1))
    ax.plot([], [], marker='s', color=C_BAND, alpha=0.65, markeredgecolor=C_BAND,
            linestyle='none', markersize=6, label='20 random axes (range)')
    ax.plot(x, rmean, linestyle='--', color=C_BAND, linewidth=1.0, zorder=2)

    ax.plot(x, text, marker='o', linestyle='none', color=C_MAIN,
            markersize=5, zorder=4, label='text ladder (SBERT, 384-d)')
    ax.plot(x, integer, marker='^', linestyle='none', markerfacecolor='white',
            markeredgecolor=C_ALT, markeredgewidth=1.1, markersize=5,
            zorder=3, label='plain integer 0--6 (1-d)')

    for xi, t, hi in zip(x, text, rmax):
        ax.text(xi, max(hi, t) + 0.006, 'p=' + pval[xi],
                ha='center', fontsize=6)

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=12)
    ax.set_ylabel('Spearman $\\rho$')
    ax.set_ylim(0.03, 0.145)
    ax.legend(frameon=False, loc='upper left', handletextpad=0.5)
    ax.spines[['top', 'right']].set_visible(False)

    fig.savefig(os.path.join(OUT, 'fig2_random_axis.png'))
    plt.close(fig)
    print('[ok] fig2_random_axis.png')


if __name__ == '__main__':
    fig_concept()
    fig_main()
    fig_random_axis()
