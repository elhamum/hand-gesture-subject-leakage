"""Paired external difference: gesture-bounded rotation against 90 degrees for all (FNN, 3 seeds). Unplanned addition, made after the results were seen.
Usage: python paired_external_variants.py <webcam csv folder> <coords.npz> <90-for-all.npz> <gesture-bounded.npz>  (npz = files in extra_experiments/v1/units)"""
import sys, glob, numpy as np, pandas as pd
G = ["call", "dislike", "fist", "like", "mute", "ok", "one", "palm", "peace", "rock"]
e = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(sys.argv[1] + "/P*.csv"))], ignore_index=True)
t = lambda s: s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])
has = e.accepted.notna() & (e.accepted.astype(str).str.strip() != "")
e = e[np.where(has, t(e.accepted), t(e.detected)) & e.x0.notna()].reset_index(drop=True); y = e.label.map(G.index).to_numpy()
assert (e.participant.nunique(), len(e)) == (13, 232)
ok = [(np.load(f)["ex"] == y).mean(0) for f in sys.argv[2:5]]
c, u = pd.factorize(e.participant); W = np.random.default_rng(42).multinomial(len(u), np.full(len(u), 1 / len(u)), size=2000)
def acc(o, m): return (W @ np.bincount(c[m], o[m], len(u))) / (W @ np.bincount(c[m], minlength=len(u)))
for name, m in [("all gestures", y >= 0)] + [(g, y == i) for i, g in enumerate(G)]:
    d = np.nanpercentile((acc(ok[2], m) - acc(ok[1], m)) * 100, [2.5, 97.5])
    print(f"{name}: no rotation {ok[0][m].mean()*100:.2f} | 90 for all {ok[1][m].mean()*100:.2f} | bounded {ok[2][m].mean()*100:.2f} | bounded - 90 {(ok[2]-ok[1])[m].mean()*100:.2f} [{d[0]:.2f}, {d[1]:.2f}]")
