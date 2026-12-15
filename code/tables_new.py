"""Tables added in the revision: clean inference and detrending arms (Arena A), CER diagnostics, Arena B paired
bootstrap, regime-uniformity AUC, and the full-text audit table (both coding passes)."""
import json, csv, math, collections as C, pandas as pd, numpy as np
def F(x, k=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return '--'
    v = round(float(x), k); v = 0.0 if v == 0 else v; return f'{v:.{k}f}'
NA = {'ols': 'OLS (6 screened)', 'ridge': 'Ridge', 'lasso': 'Lasso', 'enet': 'Elastic net', 'pcr': 'PCR', 'rf': 'Random forest', 'lgbm': 'LightGBM', 'mlp': 'MLP', 'comb': 'Combination', 'best': 'Best of grid (35)', 'best28': 'Best of grid (28)'}
# ---- clean inference + arms
ci = pd.read_csv('results/clean_inference_A.csv').set_index('fam'); arms = pd.read_csv('results/detrend_arms_A.csv'); spa = json.load(open('results/spa_A.json'))
ar = arms.pivot(index='fam', columns='arm', values='r2'); ap = arms.pivot(index='fam', columns='arm', values='cw_p')
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena A, clean configuration: inference and detrending arms. $R^2_{OS}$ (\%) with its 95\% moving-block bootstrap interval, one-sided $p$-values of the \citet{clark2007} (CW) and \citet{diebold1995} (DM, Newey--West variance) tests against the historical average, and the CER gain (\%). The last four columns repeat the clean pipeline with no detrending of the persistent predictors and with the real-time regression filter of \citet{hamilton2018} ($h=24$, $p=12$) in place of the one-sided HP filter. The \citet{hansen2005} SPA test of the null that no forecast beats the historical average has consistent $p$-values of "
     + f"{spa['grid35']['spa_p_consistent']:.2f} over the {spa['grid35']['n_models']} distinct fixed grid points and {spa['families9']['spa_p_consistent']:.2f} over the nine validation-tuned family forecasts (stationary bootstrap, mean block 12 months, 5{{,}}000 draws)." + r"}\label{tab:cleanA}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}lrlrrrrrrr@{}}\toprule',
     r' & \multicolumn{5}{c}{One-sided HP (baseline)} & \multicolumn{2}{c}{No detrending} & \multicolumn{2}{c}{Hamilton filter}\\\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}',
     r'Model & $R^2_{OS}$ & 95\% CI & CW $p$ & DM $p$ & CER & $R^2_{OS}$ & CW $p$ & $R^2_{OS}$ & CW $p$\\\midrule']
for f in NA:
    r = ci.loc[f]
    L.append(f"{NA[f]} & {F(r.r2)} & [{F(r.boot_lo)}, {F(r.boot_hi)}] & {r.cw_p:.3f} & {r.dm_p:.3f} & {F(r.cer)} & {F(ar.loc[f,'none'])} & {ap.loc[f,'none']:.3f} & {F(ar.loc[f,'Hamilton'])} & {ap.loc[f,'Hamilton']:.3f}" + r'\\' + (r'\midrule' if f == 'comb' else ''))
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']; open('paper/tab_cleanA.tex', 'w').write('\n'.join(L))
# ---- CER diagnostics
cd = pd.read_csv('results/cer_diag_A.csv').set_index('fam')
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena A, clean configuration: anatomy of the CER gain. CER level and gain over the historical-average strategy (\% per year), mean and standard deviation of the equity weight, share of months at the bounds, correlation between the weight and the realised excess return, the gain of a constant-weight strategy with the model's mean weight (level effect), and the gain without the $[0,1.5]$ bounds.}\label{tab:cerdiag}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule',
     r'Forecast & $R^2_{OS}$ & CER & Gain & Mean $w$ & S.d.\ $w$ & $w=0$ & $w=1.5$ & Corr($w$, $r$) & Level effect & Unbounded gain\\\midrule']
names = {'historical average': 'Historical average', **NA}
for f, nm in names.items():
    r = cd.loc[f]; L.append(f"{nm} & {F(r.r2)} & {F(r.cer_level)} & {F(r.cer_gain)} & {F(r.mean_w)} & {F(r.sd_w)} & {F(r.at0)} & {F(r.at_cap)} & {F(r.corr_w_rex)} & {F(r.cer_gain_const_w)} & {F(r.cer_gain_uncapped)}" + r'\\')
r = cd.loc['constant weight 1.0']; L.append(f"Constant weight 1 & -- & {F(r.cer_level)} & {F(r.cer_gain)} & 1.00 & 0.00 & -- & -- & -- & -- & --" + r'\\')
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']; open('paper/tab_cerdiag.tex', 'w').write('\n'.join(L))
# ---- Arena B bootstrap
b = pd.read_csv('results/arenaB_bootstrap.csv'); NBm = {'ridge': 'Ridge', 'lgbm': 'LightGBM', 'best': 'Best of grid'}
chs = ['clean (level)', 'ENTITY', 'FSEL', 'CVSHUF', 'TUNE', 'all four']
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Arena B: sampling uncertainty of the subtle channels. Clean annualised Sharpe ratio and the change in the Sharpe ratio when one channel, or all four, is switched on (ALIGN off), with 95\% intervals from a paired moving-block bootstrap of weekly returns (13-week blocks, 2{,}000 draws; the same weeks are drawn for the clean and the leaky strategy).}\label{tab:bootB}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}ll' + 'rl' * 6 + r'@{}}\toprule',
     ' & & ' + ' & '.join(r'\multicolumn{2}{c}{' + {'clean (level)': 'Clean level', 'all four': 'All four'}.get(c, r'$\Delta$ ' + c) + '}' for c in chs) + r'\\\midrule']
for f in NBm:
    for met, ml in [('gross', 'Gross'), ('net', 'Net')]:
        row = [NBm[f] if met == 'gross' else '', ml]
        for c in chs:
            r = b[(b.fam == f) & (b.channel == c) & (b.metric == met)].iloc[0]; row += [F(r.point), f'[{F(r.lo)}, {F(r.hi)}]']
        L.append(' & '.join(row) + r'\\')
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']; open('paper/tab_bootB.tex', 'w').write('\n'.join(L))
# ---- regime AUC
a = pd.read_csv('results/regime_auc.csv'); piv = a.pivot_table(index=['arena', 'group'], columns='score', values='auc', sort=False); n = a.drop_duplicates(['arena', 'group']).set_index(['arena', 'group']).n_leaky
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Does regime uniformity separate leaky from clean pipelines? For every configuration and model family, the metric ($R^2_{OS}$ in Arena A, gross Sharpe ratio in Arena B) is computed in NBER states, volatility terciles and eras. Scores: the mean max--min range across the three partitions (lower is more uniform); the range divided by the absolute full-sample value (Arena B, where levels differ by an order of magnitude); the worst subsample value; and the share of subsamples with a positive value. Each entry is the AUC, the probability that a leaky configuration looks more uniform than the clean configuration of the same family (0.5 means no information); $n$ is the number of leaky family--configuration pairs.}\label{tab:regauc}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}llrrrrr@{}}\toprule', r'Arena & Leaky configurations compared with clean & $n$ & Range & Relative range & Worst subsample & Share positive\\\midrule']
for (ar_, g), r in piv.iterrows():
    L.append(f"{ar_} & {g} & {int(n.loc[(ar_, g)])} & {F(r.get('range'))} & {F(r.get('relrange', np.nan))} & {F(r.get('minsub'))} & {F(r.get('allpos'))}" + r'\\')
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']; open('paper/tab_regauc.tex', 'w').write('\n'.join(L))
# ---- audit table
p1 = {json.loads(l)['key']: json.loads(l) for l in open('lit/fulltext_codes.jsonl')}; p2 = {json.loads(l)['key']: json.loads(l) for l in open('lit/fulltext_evidence_pass2.jsonl')}
km = {r['key']: r for r in csv.DictReader(open('lit/fulltext_keymap.csv'))}; el = [k for k in km if km[k]['eligible'] == 'yes']; N = len(el)
def wil(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return f'[{100*(c-h):.0f}, {100*(c+h):.0f}]'
def cnt(P, f): return sum(bool(f(P[k])) for k in el)
SHUF = lambda d: d['split'] in ('random_or_shuffled_split', 'kfold_cv_on_time_series')
rows = [('Data split', 'Walk-forward or rolling refits', lambda d: d['split'] == 'walk_forward_or_rolling_refit'), ('', 'Single chronological split', lambda d: d['split'] == 'chronological_single_split'),
        ('', r'Random, shuffled or $K$-fold on time series', SHUF), ('', 'Not described', lambda d: d['split'] == 'unclear'),
        ('Preprocessing scope', 'Training window only', lambda d: d['preproc_scope'] == 'fit_on_train_only'), ('', 'Full sample (described)', lambda d: d['preproc_scope'] == 'fit_on_full_sample'), ('', 'Not reported', lambda d: d['preproc_scope'] == 'not_reported'),
        ('Two-sided decomposition or smoother before split', 'Yes (described)', lambda d: d['two_sided_transform'] == 'yes'), ('', 'Unclear', lambda d: d['two_sided_transform'] == 'unclear'),
        ('Hyperparameter tuning', 'Validation block or CV within training', lambda d: d['tuning_data'] in ('separate_validation_set_before_test', 'cross_validation_within_train')),
        ('', 'On test data, or data not described', lambda d: d['tuning_data'] == 'tuned_on_test_or_unclear'), ('', 'No tuning reported', lambda d: d['tuning_data'] == 'no_tuning_reported'),
        ('Purge or embargo for overlapping labels', 'Yes', lambda d: d['purge_or_embargo'] == 'yes'), ('Multiple-testing or data-snooping adjustment', 'Yes', lambda d: d['multiple_testing_or_snooping_adjustment'] == 'yes'),
        ('Formal forecast-comparison test (DM, CW, MCS)', 'Yes', lambda d: d['forecast_comparison_test'] == 'yes'),
        ('Benchmark', 'Historical average or random walk', lambda d: d['benchmark'] == 'historical_average_or_random_walk'), ('', 'Buy-and-hold', lambda d: d['benchmark'] == 'buy_and_hold'),
        ('', 'Other ML models only', lambda d: d['benchmark'] == 'other_ml_only'), ('', 'None', lambda d: d['benchmark'] == 'none'),
        ('Regime or subperiod analysis', 'Yes', lambda d: d['regime_or_subperiod_analysis'] == 'yes')]
HR = lambda d: SHUF(d) or d['preproc_scope'] == 'fit_on_full_sample' or d['two_sided_transform'] == 'yes' or d['tuning_data'] == 'tuned_on_test_or_unclear'
CL = lambda d: d['split'] == 'walk_forward_or_rolling_refit' and d['preproc_scope'] == 'fit_on_train_only' and d['tuning_data'] in ('separate_validation_set_before_test', 'cross_validation_within_train')
both = lambda f: sum(bool(f(p1[k]) and f(p2[k])) for k in el)
conf = [k for k in el if any(f(p1[k]) and f(p2[k]) for f in (SHUF, lambda d: d['preproc_scope'] == 'fit_on_full_sample', lambda d: d['two_sided_transform'] == 'yes'))]
conf_t = sorted(set(conf) | {k for k in el if p2[k]['tuning_detail'] == 'tuned_on_test_confirmed'})
tc1 = [k for k in el if p1[k]['transaction_costs'] != 'not_applicable']; tcy = sum(p1[k]['transaction_costs'] == 'yes' for k in tc1)
tc2 = [k for k in el if p2[k]['transaction_costs'] != 'not_applicable']; tcy2 = sum(p2[k]['transaction_costs'] == 'yes' for k in tc2)
L = [r'\begin{table}[htbp]\centering\small', r"\caption{Full-text audit of 26 ML return-prediction articles (open-access subsample of a random draw from nine journals, 2019--2026). Counts and shares of the 26 papers under the first automated coding pass, with Wilson 95\% intervals, and counts under an independent second pass with the same tool. ``Described'' means that the paper states the practice; ``not reported'' and ``not described'' mean that the paper is silent.}\label{tab:audit}",
     r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{@{}llrrlr@{}}\toprule', r'Item & Coding & $n$ & Share (\%) & 95\% CI & $n$, second pass\\\midrule']
for it, lab, f in rows:
    k = cnt(p1, f); L.append(f"{it} & {lab} & {k} & {100*k/N:.0f} & {wil(k, N)} & {cnt(p2, f)}" + r'\\')
L.append(f"Transaction costs (trading papers, $n={len(tc1)}$) & Yes & {tcy} & {100*tcy/len(tc1):.0f} & {wil(tcy, len(tc1))} & {tcy2} of {len(tc2)}" + r'\\\midrule')
k = cnt(p1, HR); L.append(f"At least one high-risk code & Including undisclosed tuning data & {k} & {100*k/N:.0f} & {wil(k, N)} & {cnt(p2, HR)}" + r'\\')
L.append(f"Leaky practice described & Shuffled split, full-sample or two-sided step (both passes) & {len(conf)} & {100*len(conf)/N:.0f} & {wil(len(conf), N)} & --" + r'\\')
L.append(f" & Same, or test-set selection found in second pass & {len(conf_t)} & {100*len(conf_t)/N:.0f} & {wil(len(conf_t), N)} & --" + r'\\')
k = cnt(p1, CL); L.append(f"Fully documented clean pipeline & Yes & {k} & {100*k/N:.0f} & {wil(k, N)} & {cnt(p2, CL)}" + r'\\')
L += [r'\bottomrule\end{tabular}', r'\end{adjustbox}', r'\end{table}']; open('paper/tab_audit.tex', 'w').write('\n'.join(L)); print('\n'.join(L[4:]))
print('confirmed', conf, conf_t)
