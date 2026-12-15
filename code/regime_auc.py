"""Does regime uniformity separate leaky from clean pipelines? Computed over ALL 32 configurations and all model
families in both arenas. For each (configuration, family) the performance metric (R2_OS in Arena A, gross Sharpe in
Arena B) is computed in NBER states (2), volatility terciles (3) and eras (3). Scores:
  range   = mean over the three partitions of (max - min) across the partition's subsamples (lower = more uniform)
  minsub  = worst subsample value (higher = more uniform gains)
  allpos  = share of the 8 subsamples with a positive value
AUC = probability that a leaky configuration looks more uniform than the clean configuration of the same family
(0.5 = no information), overall and by the type of channel that is on."""
import sys, os, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
PROC, OUT = sys.argv[1], sys.argv[2]
usrec = pd.read_pickle(f'{PROC}/fred_USREC.pkl'); usrec.index = usrec.index.to_period('M')
def scores(val, parts):
    rg = np.mean([max(val(m) for m in p) - min(val(m) for m in p) for p in parts]); allv = [val(m) for p in parts for m in p]
    return dict(range=rg, minsub=min(allv), allpos=np.mean([v > 0 for v in allv]))
def auc_table(D, chans, groups):
    """D has one row per (config bits, fam) with score columns. Returns AUCs of leaky-vs-clean within family."""
    rows = []
    for gname, sel in groups.items():
        for sc, sign in [('range', -1), ('minsub', 1), ('allpos', 1)]:
            wins = ties = n = 0
            for fam, d in D.groupby('fam'):
                c = d[(d[chans].sum(1) == 0)][sc].iloc[0]; l = d[sel(d)][sc].values
                wins += (sign * l > sign * c).sum(); ties += (l == c).sum(); n += len(l)
            rows.append(dict(group=gname, score=sc, auc=(wins + 0.5 * ties) / n, n_leaky=n))
    return pd.DataFrame(rows)
# ---------------- Arena A
from analyze_A import load as loadA, series as seriesA, FAM as FAMA, CH as CHA
from common import r2_os
R = loadA(f'{OUT}/arenaA_real.pkl'); r0 = R[(0, 0, 0, 0)]; idx = r0['index']; y, ha = r0['y'], r0['ha']
gw = pd.read_pickle(f'{PROC}/gw_monthly.pkl'); rec = usrec.reindex(idx.to_period('M')).values.astype(bool)
sv = gw.svar.shift(1).reindex(idx).values; q1, q2 = np.nanpercentile(sv, [33.3, 66.7])
partsA = [[rec, ~rec], [sv <= q1, (sv > q1) & (sv <= q2), sv > q2], [idx.year <= 1989, (idx.year >= 1990) & (idx.year <= 2007), idx.year >= 2008]]
rows = []
for bits in itertools.product([0, 1], repeat=5):
    r = R[tuple(bits[:4])]
    for fam in FAMA[:10]:
        f, _ = seriesA(r, fam, bits[4]); s = scores(lambda m: 100 * r2_os(y[m], f[m], ha[m]), partsA)
        rows.append(dict(zip(CHA, bits), fam=fam, full=100 * r2_os(y, f, ha), **s))
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/regime_scores_A.csv', index=False)
on = lambda d, cs: d[cs].sum(1)
gA = {'any channel on': lambda d: on(d, CHA) > 0,
      'only timing/smoothing on (PUB, HP)': lambda d: (on(d, ['PUB', 'HP']) > 0) & (on(d, ['SCALE', 'FSEL', 'TUNE']) == 0),
      'only selection on (FSEL, TUNE)': lambda d: (on(d, ['FSEL', 'TUNE']) > 0) & (on(d, ['SCALE', 'PUB', 'HP']) == 0),
      'HP on': lambda d: d.HP == 1, 'HP off, other on': lambda d: (d.HP == 0) & (on(d, CHA) > 0), 'all five on': lambda d: on(d, CHA) == 5}
TA = auc_table(A, CHA, gA); TA['arena'] = 'A'
A['n_on'] = A[CHA].sum(1); rhoA = {sc: float(A[[sc, 'n_on']].corr(method='spearman').iloc[0, 1]) for sc in ['range', 'minsub', 'allpos']}
A9 = A[A.fam.isin(FAMA[:9])]
desc = {'A_clean_median_range': float(A9[A9.n_on == 0]['range'].median()), 'A_allon_median_range': float(A9[A9.n_on == 5]['range'].median()),
        'A_clean_allpos_fams': int((A9[A9.n_on == 0].allpos == 1).sum()), 'A_allon_allpos_fams': int((A9[A9.n_on == 5].allpos == 1).sum()),
        'A_share_leaky_allpos': float((A9[A9.n_on > 0].allpos == 1).mean()), 'A_spearman_n_on': rhoA}
# ---------------- Arena B
from analyze_B import load as loadB, select, portfolio, sr, CH as CHB, FAM as FAMB
RB, ex = loadB(f'{OUT}/arenaB_real.pkl'); rb0 = RB[(0, 0, 0)]; dates = rb0['dates']
vix = pd.read_pickle(f'{PROC}/fred_VIXCLS.pkl').ffill().reindex(dates, method='ffill').values
recB = usrec.reindex(dates.to_period('M')).fillna(0).values.astype(bool); v1, v2 = np.nanpercentile(vix, [33.3, 66.7])
partsB = [[recB, ~recB], [vix <= v1, (vix > v1) & (vix <= v2), vix > v2], [dates.year <= 2007, dates.year >= 2008]]
rows = []
for key, r in RB.items():
    cache = {i: portfolio(r['preds'][i], ex['fwd_raw'], ex['ok']) for i in range(len(r['grid']))}
    for scheme, (cv, tu) in [('ts', (0, 0)), ('cv', (1, 0)), ('test', (0, 1)), ('test', (1, 1))]:
        for fam in FAMB:
            g, n, _ = portfolio(select(r, fam, scheme, ex, cache), ex['fwd_raw'], ex['ok'])
            rows.append(dict(zip(CHB, list(key) + [cv, tu]), fam=fam, full=sr(g), full_net=sr(n), **scores(lambda m: sr(g[m]), partsB)))
Bd = pd.DataFrame(rows); Bd.to_csv(f'{OUT}/regime_scores_B.csv', index=False)
Bd['relrange'] = Bd['range'] / Bd['full'].abs()
gB = {'any channel on': lambda d: on(d, CHB) > 0, 'ALIGN on (timing)': lambda d: d.ALIGN == 1,
      'ALIGN off, selection/entity on': lambda d: (d.ALIGN == 0) & (on(d, CHB) > 0)}
TB = auc_table(Bd, CHB, gB); TB['arena'] = 'B'
# relative range (range / |full Sharpe|) for Arena B, where levels differ by an order of magnitude
rr = []
for gname, sel in gB.items():
    wins = n = 0
    for fam, d in Bd.groupby('fam'):
        c = d[d[CHB].sum(1) == 0].relrange.iloc[0]; l = d[sel(d)].relrange.values; wins += (l < c).sum(); n += len(l)
    rr.append(dict(group=gname, score='relrange', auc=wins / n, n_leaky=n, arena='B'))
T = pd.concat([TA, TB, pd.DataFrame(rr)]); T.to_csv(f'{OUT}/regime_auc.csv', index=False); print(T.round(3).to_string())
desc.update({'B_clean_range': Bd[Bd[CHB].sum(1) == 0].set_index('fam')['range'].round(3).to_dict(), 'B_align_median_range': float(Bd[Bd.ALIGN == 1]['range'].median()),
             'B_align_median_relrange': float(Bd[Bd.ALIGN == 1].relrange.median()), 'B_clean_relrange': Bd[Bd[CHB].sum(1) == 0].set_index('fam').relrange.round(3).to_dict(),
             'B_noalign_leaky_median_relrange': float(Bd[(Bd.ALIGN == 0) & (Bd[CHB].sum(1) > 0)].relrange.median())})
print(json.dumps(desc, indent=1)); json.dump(desc, open(f'{OUT}/regime_auc.json', 'w'), indent=1)
print(A9.groupby('n_on')[['full', 'range', 'minsub', 'allpos']].median().round(2))
