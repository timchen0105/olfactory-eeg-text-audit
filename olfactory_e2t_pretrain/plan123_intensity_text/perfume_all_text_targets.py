"""
PERFUME — the complete text-target sweep, including the SUBJECT'S OWN WORDS.
============================================================================
★ THE FIND THAT MOTIVATES THIS. `outputs/training_descriptions.csv` contains **the EEG subjects'
own free-text descriptions**: 10 subjects x 10 scents x 3 = 300 rows, exactly the 300 EEG trials, and
each scent has 30 DISTINCT descriptions (10 subjects x 3) — if it were a scent-level join every
subject would share the same 3, so this is genuinely per-subject. The project's memory states flatly
that "NO public dataset has per-trial subject-generated SEMANTIC text" and that subject-matched
self-report is "never collectable" for these subjects. That is wrong: it has been sitting in
`outputs/` since the initial commit. This is the first time the project can ask the question that
actually matters for brain-to-text: **does EEG predict THIS PERSON'S OWN WORDS?** — not a panel
average, not phrases we wrote.

WHAT THE PREVIOUS PERFUME RUN MISSED (all added here):
  * 6 of the 8 rating scales in `ratings.xlsx` were never tested. Only 淡/濃 (intensity) and
    不喜歡/喜歡 (pleasantness) had been used. The untested ones include **昏昏欲睡 v.s. 精神奕奕
    = AROUSAL**, the classic second affective dimension, plus happy-memory, loneliness/company,
    calm/lively, artificial/natural, and purchase intent. 23 raters, not 21.
  * `scent_gen/reference_descriptions.json` — one rich, fluent description per scent, far more
    informative than the buyer fragments. Never used.
  * The Chinese originals (`scent_description.csv`) alongside the English translations — a
    cross-lingual contrast, never used.
  * ⚠️ The Fruity/Woody/Green labels were previously encoded as `hash(label) % 3` and fed in as an
    ORDINAL SCALAR. That is an arbitrary, meaningless ordering and the earlier cell must be
    discarded. Here they are treated correctly: as a CATEGORY, scored by 3-way retrieval against
    embeddings of the category names.

CONFOUND DISCIPLINE (unchanged, and it dominates this dataset). Perfume is HALF-blocked in time --
each scent appears in only one half of the session, interleaved within that half -- and EEG predicts
acquisition position at rho +0.773 while position correlates with pleasantness at 0.486.
Every target is therefore reported RAW / CVCR(position-detrended) / **WITHIN-RUN**, and only
WITHIN-RUN counts — a CVCR "recovery" that within-run does not confirm is leakage, which is exactly
how perfume's pleasantness result died. Structural ceiling: 3 reps/scent, and within a run only 5
scents, so leave-one-scent-out there has 4 training scents.

CONTROLS: shuffle-target null (5000 perms, free via the response-matrix form, which also avoids the
complement-mean floor); a random-vector acid; and for the subject-own-text arm, a **within-subject
shuffled-description control** (permute which of that subject's descriptions belongs to which scent)
— the decisive one, since it holds the person and the vocabulary fixed and destroys only the pairing.
Any permutation p is computed only when the statistic is finite.
"""
import os, sys, json, re, warnings, numpy as np, pandas as pd

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = SCRIPT_DIR
sys.path.insert(0, SCR); os.chdir(PROJECT_ROOT)
from perfume_intensity_text import (response_matrix, _rho, rowwise_spearman, SCENTS, zscore, ALPHA)
from perfume_cvcr import load_with_pos, detrend_feats
from scipy.stats import ttest_rel

NPERM = 5000
RAT = 'data/ratings.xlsx'
OWN = 'outputs/training_descriptions.csv'
REF = 'scent_gen/reference_descriptions.json'
DESC_ZH = 'data/scent_description.csv'
LAB = 'data/semantic_labels.csv'
RUNS = ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])
# the 8 bipolar scales, in ratings.xlsx column order after the ID column
SCALE_COLS = ['不喜歡 v.s. 喜歡', '昏昏欲睡 v.s.  精神奕奕', '淡 v.s. 濃', '不開心回憶 v.s. 開心回憶',
              '感到孤單 v.s. 感到陪伴', '平靜典雅 v.s. 熱鬧繽紛', '人工味道 v.s. 自然香氣',
              '不願購買 v.s. 願意購買']
SCALE_EN = ['pleasantness', 'AROUSAL', 'intensity', 'happy_memory', 'companionship',
            'liveliness', 'naturalness', 'purchase_intent']


def load_all_scales():
    """-> {scale_en: 10-vector of panel means}, averaged over all rater sheets."""
    xl = pd.ExcelFile(RAT)
    num = lambda s: (int(re.search(r'(\d+)', str(s)).group(1)) if re.search(r'(\d+)', str(s)) else None)
    acc = {en: {} for en in SCALE_EN}
    for sh in xl.sheet_names:
        df = xl.parse(sh, header=1)
        idc = df.columns[1]
        for zh, en in zip(SCALE_COLS, SCALE_EN):
            col = next((c for c in df.columns if str(c).strip() == zh.strip()), None)
            if col is None:
                continue
            for _, r in df.iterrows():
                pid = num(r[idc])
                if pid is None:
                    continue
                try:
                    acc[en].setdefault(pid, []).append(float(r[col]))
                except Exception:
                    pass
    out = {}
    for en in SCALE_EN:
        if not acc[en]:
            continue
        v = np.array([np.nanmean(acc[en].get(num(s), [np.nan])) for s in SCENTS], float)
        if np.isfinite(v).all():
            out[en] = zscore(v)
    return out


def group_test(Ws, s, perms):
    real = np.nanmean([_rho(W, ok, s) for W, ok in Ws])
    if not np.isfinite(real):
        return np.nan, np.nan
    permd = s[perms]; acc = np.zeros(len(perms)); cnt = 0
    for W, ok in Ws:
        m = ok & np.isfinite(W @ s)
        if m.sum() < 4:
            continue
        acc += rowwise_spearman((permd @ W.T)[:, m], permd[:, m]); cnt += 1
    gn = acc / max(cnt, 1)
    return float(real), float((np.sum(gn >= real) + 1) / (len(perms) + 1))


def main():
    data = load_with_pos(); subs = sorted(data)
    scales = load_all_scales()
    print(f"[perfume ALL text targets] {len(subs)} subjects | 10 scents x 3 reps")
    print(f"  panel scales recovered: {list(scales)}  ({len(scales)}/8)\n", flush=True)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')

    # ---- ★ subject's OWN descriptions -> per (subject, scent) embedding ----------------------
    own = pd.read_csv(OWN)
    pfx = {}                                            # 'T12' -> 'No.12'
    for sid in own['scent_id'].unique():
        n = re.search(r'(\d+)', str(sid)).group(1)
        pfx[sid] = f'No.{n}'
    ownE = {}                                           # (subject, scent_index) -> 384-d centroid
    for (sj, sid), g in own.groupby(['subject', 'scent_id']):
        sc = pfx[sid]
        if sc not in SCENTS:
            continue
        txt = [str(t) for t in g['description'].dropna()]
        e = enc.encode(txt, normalize_embeddings=True).astype(np.float64).mean(0)
        ownE[(int(sj), SCENTS.index(sc))] = e / (np.linalg.norm(e) + 1e-12)
    print(f"  subject-own text: {len(ownE)} (subject, scent) cells "
          f"[{len(set(k[0] for k in ownE))} subjects x {len(set(k[1] for k in ownE))} scents]")

    # ---- rich reference descriptions + category labels ---------------------------------------
    ref = json.load(open(REF))
    Eref = enc.encode([ref.get(s, 'a perfume fragrance') for s in SCENTS],
                      normalize_embeddings=True).astype(np.float64)
    lab = pd.read_csv(LAB)
    labmap = {str(r['scent_no']): str(r['original']) for _, r in lab.iterrows()}
    cats = sorted(set(labmap.values()))
    Ecat = enc.encode([f'a {c.lower()} smelling perfume fragrance' for c in cats],
                      normalize_embeddings=True).astype(np.float64)
    true_cat = np.array([cats.index(labmap.get(s, cats[0])) for s in SCENTS])
    print(f"  categories: {cats} -> per-scent {list(true_cat)}\n", flush=True)

    rng = np.random.default_rng(0)
    perms10 = np.array([rng.permutation(10) for _ in range(NPERM)])
    perms5 = np.array([rng.permutation(5) for _ in range(3000)])
    out = {}

    # ================= scalar panel scales, three confound conditions =====================
    for cond in ['RAW', 'CVCR', 'WITHIN-RUN']:
        print("=" * 96)
        print(f"  {cond}   |   8 panel scales   |   Bonferroni p < {0.05/len(scales):.4f}"
              f"{'   ← the only one that counts' if cond == 'WITHIN-RUN' else ''}")
        print("=" * 96)
        print(f"{'scale':20s}{'rho':>10s}{'p':>10s}")
        tg = dict(scales); tg['RANDOM_acid'] = zscore(rng.standard_normal(10))
        if cond != 'WITHIN-RUN':
            Ws = [response_matrix(detrend_feats(data[s][0], data[s][2]) if cond == 'CVCR'
                                  else data[s][0], data[s][1], list(range(10))) for s in subs]
            for k, sv in tg.items():
                r, p = group_test(Ws, sv, perms10)
                star = '*' if p < 0.05 / len(scales) else (':' if p < .05 else ' ')
                print(f"{k:20s}{r:>+10.3f}{p:>10.4f}{star}")
                out.setdefault(cond, {})[k] = dict(rho=r, p=p)
        else:
            for k, sv_full in tg.items():
                reals, accs, cnt = [], np.zeros(3000), 0
                for s in subs:
                    X, y, pos = data[s]
                    for run in RUNS:
                        W, ok = response_matrix(X, y, run)
                        sv = zscore(sv_full[run])
                        reals.append(_rho(W, ok, sv))
                        m = ok & np.isfinite(W @ sv)
                        if m.sum() < 4:
                            continue
                        pd_ = sv[perms5]
                        accs += rowwise_spearman((pd_ @ W.T)[:, m], pd_[:, m]); cnt += 1
                rm = float(np.nanmean(reals))
                if not np.isfinite(rm) or cnt == 0:
                    print(f"{k:20s}{'--':>10s}"); continue
                gn = accs / cnt; p = float((np.sum(gn >= rm) + 1) / 3001)
                star = '*' if p < 0.05 / len(scales) else (':' if p < .05 else ' ')
                print(f"{k:20s}{rm:>+10.3f}{p:>10.4f}{star}")
                out.setdefault(cond, {})[k] = dict(rho=rm, p=p)
        print()

    # ================= ★ SUBJECT'S OWN WORDS — retrieval among their own texts ==============
    print("=" * 96)
    print("  ★ SUBJECT'S OWN DESCRIPTIONS — does EEG retrieve THIS PERSON'S OWN WORDS?")
    print("     (per subject: leave-one-scent-out, retrieve among that subject's own 10 texts)")
    print("=" * 96)
    print(f"{'condition':16s}{'Hit@1':>9s}{'chance':>8s}{'shuf-own':>10s}{'p':>9s}{'rand-code':>11s}")
    for cond in ['RAW', 'CVCR', 'WITHIN-RUN']:
        hits, shufs, rnds = [], [], []
        for s in subs:
            X, y, pos = data[s]
            Xc = detrend_feats(X, pos) if cond == 'CVCR' else X
            blocks = RUNS if cond == 'WITHIN-RUN' else [list(range(10))]
            for blk in blocks:
                idx = [i for i in blk if (s, i) in ownE]
                if len(idx) < 4:
                    continue
                E = np.stack([ownE[(s, i)] for i in idx])
                W, ok = response_matrix(Xc, y, idx)
                P = W @ E
                Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
                En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
                pick = (Pn @ En.T).argmax(1)
                hits.append(np.mean([pick[i] == i for i in range(len(idx)) if ok[i]]))
                hh, rr = [], []
                for _ in range(100):
                    pe = rng.permutation(len(idx))
                    Es = E[pe]; P2 = W @ Es
                    P2n = P2 / (np.linalg.norm(P2, axis=1, keepdims=True) + 1e-12)
                    E2n = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-12)
                    pk = (P2n @ E2n.T).argmax(1)
                    hh.append(np.mean([pk[i] == i for i in range(len(idx)) if ok[i]]))
                    Er = rng.standard_normal((len(idx), E.shape[1]))
                    Er /= np.linalg.norm(Er, axis=1, keepdims=True)
                    P3 = W @ Er
                    P3n = P3 / (np.linalg.norm(P3, axis=1, keepdims=True) + 1e-12)
                    pk3 = (P3n @ Er.T).argmax(1)
                    rr.append(np.mean([pk3[i] == i for i in range(len(idx)) if ok[i]]))
                shufs.append(np.mean(hh)); rnds.append(np.mean(rr))
        if not hits:
            print(f"{cond:16s}{'--':>9s}"); continue
        h, sh, rd = np.array(hits), np.array(shufs), np.array(rnds)
        p = ttest_rel(h, sh).pvalue if len(h) == len(sh) and len(h) > 2 else np.nan
        ch = 1.0 / (5 if cond == 'WITHIN-RUN' else 10)
        print(f"{cond:16s}{h.mean():>9.3f}{ch:>8.3f}{sh.mean():>10.3f}{p:>9.4f}{rd.mean():>11.3f}")
        out.setdefault('OWN_TEXT', {})[cond] = dict(hit1=float(h.mean()), chance=ch,
                                                    shuf=float(sh.mean()),
                                                    p=float(p) if np.isfinite(p) else None,
                                                    rand=float(rd.mean()))
    print()

    # ================= rich reference descriptions + 3-way category =========================
    print("=" * 96)
    print("  RICH reference descriptions (retrieval over 10) and Fruity/Woody/Green (3-way)")
    print("     [the earlier hash(label)%3 ordinal encoding was invalid and is discarded]")
    print("=" * 96)
    print(f"{'condition':16s}{'refTXT Hit@1':>14s}{'shuf':>8s}{'p':>9s}{'category acc':>14s}{'chance':>8s}")
    for cond in ['RAW', 'CVCR']:
        hits, shufs, cacc = [], [], []
        for s in subs:
            X, y, pos = data[s]
            Xc = detrend_feats(X, pos) if cond == 'CVCR' else X
            W, ok = response_matrix(Xc, y, list(range(10)))
            P = W @ Eref
            Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
            En = Eref / (np.linalg.norm(Eref, axis=1, keepdims=True) + 1e-12)
            pick = (Pn @ En.T).argmax(1)
            hits.append(np.mean([pick[i] == i for i in range(10) if ok[i]]))
            hh = []
            for _ in range(100):
                pe = rng.permutation(10); Es = Eref[pe]
                P2 = W @ Es
                P2n = P2 / (np.linalg.norm(P2, axis=1, keepdims=True) + 1e-12)
                E2n = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-12)
                pk = (P2n @ E2n.T).argmax(1)
                hh.append(np.mean([pk[i] == i for i in range(10) if ok[i]]))
            shufs.append(np.mean(hh))
            # 3-way category: predict the category embedding, argmax over the 3 category names
            Pc = W @ Ecat[true_cat]
            Pcn = Pc / (np.linalg.norm(Pc, axis=1, keepdims=True) + 1e-12)
            Ecn = Ecat / (np.linalg.norm(Ecat, axis=1, keepdims=True) + 1e-12)
            pk = (Pcn @ Ecn.T).argmax(1)
            cacc.append(np.mean([pk[i] == true_cat[i] for i in range(10) if ok[i]]))
        h, sh, ca = np.array(hits), np.array(shufs), np.array(cacc)
        p = ttest_rel(h, sh).pvalue if len(h) > 2 else np.nan
        base = max(np.bincount(true_cat)) / 10.0        # majority-class baseline, not 1/3
        print(f"{cond:16s}{h.mean():>14.3f}{sh.mean():>8.3f}{p:>9.4f}{ca.mean():>14.3f}{base:>8.3f}")
        out.setdefault('REF_CAT', {})[cond] = dict(ref_hit1=float(h.mean()), ref_shuf=float(sh.mean()),
                                                   ref_p=float(p) if np.isfinite(p) else None,
                                                   cat_acc=float(ca.mean()), cat_baseline=float(base))

    json.dump(out, open(os.path.join(SCR, 'perfume_all_text_targets.json'), 'w'), indent=2)
    print(f"\n[saved] perfume_all_text_targets.json")
    print("[read] The subject-own-text arm is the one that matters: its control holds the PERSON and "
          "the VOCABULARY fixed and permutes only which text belongs to which scent, so beating it "
          "cannot be a vocabulary or style effect. Trust WITHIN-RUN only — RAW/CVCR carry perfume's "
          "time confound (EEG->position rho +0.773). Category accuracy is scored against the "
          "MAJORITY-CLASS baseline, not 1/3, because the labels are unbalanced.")


if __name__ == '__main__':
    main()
