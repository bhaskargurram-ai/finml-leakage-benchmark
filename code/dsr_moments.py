"""Inputs of the deflated Sharpe ratio (Arena B, real data): sample length, skewness, kurtosis of the best trial and dispersion of trial Sharpe ratios."""
import sys, os, json, numpy as np
from scipy.stats import skew, kurtosis
sys.path.insert(0, os.path.dirname(__file__))
from analyze_B import load, portfolio, PPY
RES = sys.argv[1]; R, ex = load(f'{RES}/arenaB_real.pkl'); out = {}
for al, pre in [(0, 'noalign'), (1, 'align')]:
    keys = [k for k in R if k[0] == al]
    for j, nm in [(1, 'net'), (0, 'gross')]:
        M = np.column_stack([portfolio(R[k]['preds'][i], ex['fwd_raw'], ex['ok'])[j] for k in keys for i in range(len(R[k]['grid']))])
        srs = M.mean(0) / M.std(0, ddof=1); b = int(np.argmax(srs)); x = M[:, b]
        out[f'{pre}_{nm}'] = dict(T=int(len(x)), n_trials=int(M.shape[1]), sr_weekly=float(srs[b]), sr_ann=float(srs[b] * np.sqrt(PPY)), skew=float(skew(x)), kurtosis=float(kurtosis(x, fisher=False)),
                                  sd_trial_sr_ann=float(np.std(srs, ddof=1) * np.sqrt(PPY)))
json.dump(out, open(f'{RES}/dsr_moments_B.json', 'w'), indent=1); print(json.dumps(out, indent=1))
