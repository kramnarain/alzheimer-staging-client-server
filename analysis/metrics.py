"""
Metrics reported in the paper, from the per-image files written by score_sets.py.

    python metrics.py results

Writes results/metrics.json.
"""
import csv, glob, os, sys, collections, json
import numpy as np
E = sys.argv[1] if len(sys.argv) > 1 else "results"
C = ["CN", "MCI", "AD"]


def auc(y, s):
    y = np.array(y); s = np.array(s); P = s[y == 1]; N = s[y == 0]
    if len(P) == 0 or len(N) == 0:
        return None
    return float(((P[:, None] > N[None, :]).sum() + 0.5 * (P[:, None] == N[None, :]).sum()) / (len(P) * len(N)))


def met(rows):
    cm = np.zeros((3, 3), int)
    for r in rows:
        cm[C.index(r['true']), C.index(r['pred'])] += 1
    sup = cm.sum(1); pres = [i for i in range(3) if sup[i]]
    rec = [cm[i, i] / sup[i] if sup[i] else 0 for i in range(3)]
    prec = [cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0 for i in range(3)]
    f1 = [2 * p * r / (p + r) if p + r else 0 for p, r in zip(prec, rec)]
    s = cm.sum(); t = cm.sum(1); p = cm.sum(0)
    den = (float(s * s - (p * p).sum()) * float(s * s - (t * t).sum())) ** 0.5
    mcc = float((cm.trace() * s - (p * t).sum()) / den) if den else 0
    aucs = [auc([int(r['true'] == C[i]) for r in rows], [float(r['p_' + C[i]]) for r in rows]) for i in pres]
    aucs = [a for a in aucs if a is not None]
    return dict(n=int(s), correct=int(cm.trace()), acc=cm.trace() / s if s else 0,
                bacc=float(np.mean([rec[i] for i in pres])), mf1=float(np.mean(f1)), mcc=mcc,
                auc=float(np.mean(aucs)) if aucs else None, rec=rec, prec=prec, f1=f1, cm=cm.tolist())


def boot(rows, key, B=2000):
    # resample subjects (or images when no subject id) with replacement
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r['file'].rsplit('_s', 1)[0] if key == 'subj' else r['file']].append(r)
    g = list(groups.values())
    rng = np.random.default_rng(42)
    arr = np.zeros((len(g), 3, 3))
    for i, rs in enumerate(g):
        for r in rs:
            arr[i, C.index(r['true']), C.index(r['pred'])] += 1
    out = []
    for _ in range(B):
        cm = arr[rng.integers(0, len(g), len(g))].sum(0)
        sup = cm.sum(1)
        out.append(np.mean([cm[i, i] / sup[i] for i in range(3) if sup[i]]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


res = {}
for f in sorted(glob.glob(os.path.join(E, "*.csv"))):
    rows = list(csv.DictReader(open(f)))
    k = os.path.basename(f)[:-4]
    sel = [r for r in rows if r['uncertain'] == '0']
    subj = collections.defaultdict(list)
    for r in rows:
        subj[r['file'].rsplit('_s', 1)[0]].append(r)
    sr = []
    if 'kaggle' not in k:
        for sid, g in subj.items():
            pm = {c: float(np.mean([float(x['p_' + c]) for x in g])) for c in C}
            sr.append(dict(file=sid, true=g[0]['true'], pred=max(pm, key=pm.get), **{'p_' + c: pm[c] for c in C}))
    ok = [float(r['confidence']) for r in rows if r['true'] == r['pred']]
    no = [float(r['confidence']) for r in rows if r['true'] != r['pred']]
    res[k] = dict(all=met(rows), sel=met(sel) if sel else None, subj=met(sr) if sr else None, nsubj=len(sr),
                  ci=boot(rows, 'img' if 'kaggle' in k else 'subj'),
                  gated=sum(int(r['uncertain']) for r in rows), offplane=sum(int(r['view_mismatch']) for r in rows),
                  low=sum(1 for r in rows if float(r['confidence']) < 0.45 or float(r['margin']) < 0.10),
                  views=dict(collections.Counter(r['view'] for r in rows)),
                  cleaned=sum(int(r['was_cleaned']) for r in rows),
                  conf_ok=float(np.mean(ok)), conf_no=float(np.mean(no)),
                  ms=float(np.median([float(r['ms']) for r in rows])),
                  ms95=float(np.percentile([float(r['ms']) for r in rows], 95)))
json.dump(res, open(os.path.join(E, "metrics.json"), 'w'), indent=1, default=float)
for k, v in res.items():
    a = v['all']; s = v['sel']; u = v['subj']
    print(f"{k:26s} n={a['n']} cor={a['correct']} acc={a['acc']*100:.2f} bacc={a['bacc']*100:.2f} ci=[{v['ci'][0]*100:.1f},{v['ci'][1]*100:.1f}] mf1={a['mf1']*100:.2f} mcc={a['mcc']:.3f} auc={a['auc']:.3f} gated={v['gated']} off={v['offplane']} low={v['low']} views={v['views']} clean={v['cleaned']} sel={s['n'] if s else 0}/{s['acc']*100 if s else 0:.2f}/{s['bacc']*100 if s else 0:.2f} subjBA={u['bacc']*100 if u else 0:.2f}({v['nsubj']}) rec={[round(float(x),3) for x in a['rec']]} cm={a['cm']} conf={v['conf_ok']:.3f}/{v['conf_no']:.3f} ms={v['ms']:.0f}/{v['ms95']:.0f}")
