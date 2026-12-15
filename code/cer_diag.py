"""Diagnostics for the certainty-equivalent return (CER) gain in the clean Arena A configuration.
CER gain = 1200 * [CER(model) - CER(historical average)], CER(f) = mean(r_p) - (gamma/2) var(r_p),
r_p,t = rf_t + w_t * rex_t, w_t = clip(f_t / (gamma * var_hat_t), 0, 1.5), gamma = 3."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from analyze_A import load, series, var_hat_from, FAM
from common import r2_os
R = load(sys.argv[1]); OUT = sys.argv[2]; r = R[(0, 0, 0, 0)]
y, ha, rex, rf = r['y'], r['ha'], r['rex'], r['rf']; vh = var_hat_from(r); g = 3.0
def port(fc, lo=0.0, hi=1.5):
    w = np.clip(np.expm1(fc) / (g * vh), lo, hi); rp = rf + w * rex
    return w, 1200 * (rp.mean() - 0.5 * g * rp.var())
w0, c0 = port(ha); rows = [dict(fam='historical average', r2=0.0, cer_level=c0, cer_gain=0.0, mean_w=w0.mean(), sd_w=w0.std(), at0=(w0 == 0).mean(), at_cap=(w0 == 1.5).mean(), corr_w_rex=np.corrcoef(w0, rex)[0, 1], cer_gain_uncapped=0.0, cer_gain_const_w=np.nan)]
_, c0u = port(ha, -1e9, 1e9)
for fam in FAM:
    f, _ = series(r, fam, 0); w, c = port(f); _, cu = port(f, -1e9, 1e9)
    # constant-weight strategy with the model's average weight: isolates the level-of-exposure effect from timing
    rp = rf + w.mean() * rex; cc = 1200 * (rp.mean() - 0.5 * g * rp.var())
    rows.append(dict(fam=fam, r2=100 * r2_os(y, f, ha), cer_level=c, cer_gain=c - c0, mean_w=w.mean(), sd_w=w.std(), at0=(w == 0).mean(), at_cap=(w == 1.5).mean(),
                     corr_w_rex=np.corrcoef(w, rex)[0, 1], cer_gain_uncapped=cu - c0u, cer_gain_const_w=cc - c0))
for wc in (1.0,):
    rp = rf + wc * rex; rows.append(dict(fam=f'constant weight {wc}', cer_level=1200 * (rp.mean() - 0.5 * g * rp.var()), cer_gain=1200 * (rp.mean() - 0.5 * g * rp.var()) - c0, mean_w=wc))
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/cer_diag_A.csv', index=False); print(D.round(3).to_string())
print('mean annualised excess return %.2f%%, mean var_hat (monthly) %.5f, mean HA forecast %.4f' % (1200 * rex.mean(), vh.mean(), np.expm1(ha).mean()))
