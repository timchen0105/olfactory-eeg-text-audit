"""
fqw2m loader — including the MCOS `behavior.mat` crack that unlocked this dataset.
==================================================================================
fqw2m (Iravani/Nordén/Lundström, PLOS Biology 2024) was mirrored locally in July 2026 but has never
been usable for the intensity-text work, because its PER-TRIAL VAS ratings live in a MATLAB `table`
object serialised as an MCOS class. scipy, pymatreader and Octave all failed on it, and the project
logged it as "UNREACHABLE without MATLAB". That blocker is now removed.

HOW THE CRACK WORKS (v7 MAT-file with MCOS objects):
  1. scipy CAN read the hidden `__function_workspace__` variable — it is the serialised subsystem.
  2. That byte blob is itself a MAT-file body. Its first 8 bytes are `00 01 'IM' 00 00 00 00`; the
     real data starts at byte 8 with the `0e 00 00 00` miMATRIX tag. So prepend a synthetic 128-byte
     header: `b'\\x00'*124 + b'\\x00\\x01IM' + fw[8:]`, then seek to 128 and read one variable.
     (Padding with spaces instead of zeros corrupts the subsystem-offset field and the read fails.)
  3. The result is a struct with field `MCOS`, which is a MatlabOpaque STRUCTURED array — note
     `root.MCOS['arr']`, not `root.MCOS.arr`; attribute access raises. Its element 0 is the
     11-element FileWrapper cell.
  4. FileWrapper{2} holds the table's column data, FileWrapper{7} holds the column NAMES.
     Columns: ['trial', 'sub', 'intensity', 'familarity'(sic), 'pleasantness', 'code'].

VERIFIED: indexing the behavior `code` column by `trialinfo[:,1]` reproduces `trialinfo[:,0]`
exactly (match rate 1.000) on every subject, so behaviour rows align with EEG trials without
guesswork. 20/20 exp_2 subjects crack; trial counts vary {240, 180, 126}.

WHY THIS DATASET MATTERS: it is the same lab and paradigm as t7hj2 (interleaved, confound-gate
PASSED, source-space OB/piriform ROIs) but with 6 odorants instead of 3 -- so leave-one-odorant-out
zero-shot has 6 folds -- and THREE per-trial subject-matched rating dimensions instead of two.
Measured within-subject coupling: intensity-familiarity +0.378, intensity-pleasantness -0.174,
familiarity-pleasantness +0.149. The intensity/pleasantness pair is near-decoupled, matching the
condition that let t7hj2 yield a second separable axis (-0.037), so fqw2m is a genuine replication
substrate rather than another per-odor dataset.
"""
import os, io, glob, warnings, numpy as np, h5py

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore')
from scipy.io.matlab import _mio5 as m5
from scipy.signal import welch

FQ2 = os.path.join(PROJECT_ROOT, 'raw_data/external_olfactory/lundstrom_fqw2m/exp_2/data')
FQ1 = os.path.join(PROJECT_ROOT, 'raw_data/external_olfactory/lundstrom_fqw2m/exp_1/data')
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 50), (50, 90)]
COLS = {'trial': 0, 'sub': 1, 'intensity': 2, 'familiarity': 3, 'pleasantness': 4, 'code': 5}


def crack_behavior(path):
    """MCOS `table` -> {column_name: 1-D float array}. See module docstring for the format."""
    with open(path, 'rb') as fh:
        r = m5.MatFile5Reader(fh, struct_as_record=False, squeeze_me=True)
        r.initialize_read()
        fw = np.asarray(r.get_variables()['__function_workspace__']).tobytes()
    rr = m5.MatFile5Reader(io.BytesIO(b'\x00' * 124 + b'\x00\x01IM' + fw[8:]),
                           struct_as_record=False, squeeze_me=True)
    rr.initialize_read(); rr.mat_stream.seek(128)
    hdr, _ = rr.read_var_header()
    root = rr.read_var_array(hdr, process=True)
    cell = np.asarray(np.asarray(root.MCOS['arr']).ravel()[0]).ravel()
    cols = [np.asarray(x).ravel().astype(float) for x in np.asarray(cell[2]).ravel()]
    names = []
    for x in np.asarray(cell[7]).ravel():
        xa = np.asarray(x).ravel()
        names.append(str(xa[0]) if xa.size else '?')
    names = [n.replace('familarity', 'familiarity') for n in names]
    return {n: c for n, c in zip(names, cols)}


def load_source(path):
    """source_data_ROI -> trials list of (n_ch, n_time), trialinfo (n_tr, 3), fs."""
    with h5py.File(path, 'r') as f:
        g = f['source_data_ROI']
        ti = np.array(g['trialinfo'])
        if ti.shape[0] < ti.shape[1]:
            ti = ti.T                                    # -> (n_tr, 3)
        trials = []
        for ref in np.asarray(g['trial']).ravel():
            a = np.array(f[ref])
            trials.append(a.T if a.shape[0] > a.shape[1] else a)   # -> (ch, time)
        tref = np.asarray(g['time']).ravel()[0]
        tvec = np.array(f[tref]).ravel()
    fs = float(round(1.0 / np.median(np.diff(tvec))))
    return trials, ti, fs, tvec


def feats_bp(trials, fs):
    out = []
    for x in trials:
        f, p = welch(x, fs=fs, nperseg=min(256, x.shape[1]), axis=1)
        out.append(np.log(np.concatenate([p[:, (f >= lo) & (f < hi)].mean(1)
                                          for lo, hi in BANDS]) + 1e-24))
    return np.stack(out)


def load_subject(subdir):
    """-> dict(F, intensity, familiarity, pleasantness, odor, acq, fs) aligned to CLEAN EEG trials.

    exp_1 and exp_2 do NOT share a schema, so the alignment is SOLVED rather than assumed:
      * exp_2 stores the odour code bit-wise ({1,2,4,8,16,32}) in both behaviour and trialinfo;
        exp_1 stores 1..4 in behaviour but bit-wise {1,2,4,8} in trialinfo, i.e. code -> 2**(code-1).
      * the behaviour-row index sits in trialinfo column 1 for almost every subject but column 2 for
        one, and exp_1 subjects have 3 or 6 trialinfo columns depending on the subject.
      * one exp_1 subject has no `code` column at all.
    We therefore try every candidate index column against both encodings and accept ONLY an exact
    (1.000) match; anything less raises. A subject whose behaviour/EEG correspondence cannot be
    verified is dropped, never approximated — a silent misalignment would fabricate a result.
    Gate outcome on exp_1: 38/40 aligned exactly, 1 lacks `code`, 1 misaligned.
    """
    b = crack_behavior(os.path.join(subdir, 'behavior.mat'))
    if 'code' not in b:
        raise RuntimeError(f'{subdir}: behaviour table has no `code` column — cannot verify alignment')
    trials, ti, fs, tvec = load_source(os.path.join(subdir, 'source_data.mat'))
    # fqw2m epochs run -1.2..+1.3 s, so 48% of every sample is PRE-stimulus baseline and the
    # original feature Welch-averaged over all of it. POSTONLY=1 restricts the periodogram to
    # t >= 0 so the feature cannot be carried by anticipation or by pre-onset drift.
    if os.environ.get('POSTONLY', '0') == '1':
        ip = np.where(tvec >= 0)[0]
        F = feats_bp([x[:, ip] for x in trials], fs)
    else:
        F = feats_bp(trials, fs)
    raw_code = np.asarray(b['code'], float)
    best = None
    for enc_name, enc in (('identity', raw_code), ('bitwise', 2.0 ** (raw_code - 1))):
        for c in range(1, ti.shape[1]):
            idx = ti[:, c].astype(int) - 1
            m = (idx >= 0) & (idx < len(enc))
            if m.sum() < 20:
                continue
            if np.all(enc[idx[m]] == ti[m, 0]):
                best = (c, enc, enc_name, m, idx)
                break
        if best:
            break
    if best is None:
        raise RuntimeError(f'{subdir}: no trialinfo column reproduces the behaviour codes exactly '
                           f'— do not use this subject')
    c, enc, enc_name, m, idx = best
    F, ti, idx = F[m], ti[m], idx[m]
    codes = sorted(np.unique(enc))
    cmap = {v: i for i, v in enumerate(codes)}
    return dict(F=F, fs=fs, acq=ti[:, c].astype(float),
                odor=np.array([cmap[v] for v in ti[:, 0]]),
                intensity=np.asarray(b['intensity'], float)[idx],
                familiarity=np.asarray(b['familiarity'], float)[idx],
                pleasantness=np.asarray(b['pleasantness'], float)[idx],
                n_odor=len(codes), code_encoding=enc_name, index_col=c)


def list_subjects(exp=2):
    root = FQ2 if exp == 2 else FQ1
    if not os.path.isdir(root):
        return []
    ds = [d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d)
          and os.path.exists(os.path.join(d, 'behavior.mat'))
          and os.path.exists(os.path.join(d, 'source_data.mat'))]
    return sorted(ds, key=lambda x: int(os.path.basename(x)) if os.path.basename(x).isdigit() else 0)


if __name__ == '__main__':
    for exp in (2, 1):
        subs = list_subjects(exp)
        print(f"\n=== exp_{exp}: {len(subs)} subjects with both files ===")
        okn = 0
        for s in subs[:3]:
            try:
                d = load_subject(s)
                print(f"  {os.path.basename(s)}: F{d['F'].shape} fs={d['fs']:.0f} "
                      f"odors={d['n_odor']} trials={len(d['odor'])} "
                      f"int[{np.nanmin(d['intensity']):.0f},{np.nanmax(d['intensity']):.0f}] "
                      f"ple[{np.nanmin(d['pleasantness']):.0f},{np.nanmax(d['pleasantness']):.0f}]")
                okn += 1
            except Exception as e:
                print(f"  {os.path.basename(s)}: FAIL {type(e).__name__}: {e}")
        print(f"  (checked {okn} ok)")
