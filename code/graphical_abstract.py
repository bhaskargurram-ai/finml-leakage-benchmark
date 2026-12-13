import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np, pandas as pd, json
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
C, L, G = '#257de0', '#f47230', '#9aa0a6'
A = pd.read_csv('results/arenaA_real_cells.csv'); CH = ['SCALE', 'PUB', 'HP', 'FSEL', 'TUNE']; A['cfg'] = A[CH].astype(int).astype(str).agg(''.join, axis=1)
B = pd.read_csv('results/arenaB_real_cells.csv'); CB = ['ALIGN', 'ENTITY', 'FSEL', 'CVSHUF', 'TUNE']; B['cfg'] = B[CB].astype(int).astype(str).agg(''.join, axis=1)
P = pd.read_csv('results/arenaB_placebo_summary.csv'); bl = json.load(open('results/arenaB_real_baselines.json'))
rg = pd.read_csv('results/regimeA.csv').query("fam=='comb'").set_index('case')
fig, ax = plt.subplots(1, 3, figsize=(13.28, 5.31), gridspec_kw=dict(width_ratios=[1, 1.15, 1.35]))
a = lambda c, f: A[(A.cfg == c) & (A.fam == f)].r2.iloc[0]
v = [[a('00000', 'comb'), a('11111', 'comb')], [a('00000', 'best'), a('11111', 'best')]]
x = np.arange(2)
ax[0].bar(x - 0.18, [v[0][0], v[1][0]], 0.34, color=C, label='Honest'); ax[0].bar(x + 0.18, [v[0][1], v[1][1]], 0.34, color=L, label='With leaks')
ax[0].set_xticks(x); ax[0].set_xticklabels(['Forecast\ncombination', 'Model picked\nby the researcher']); ax[0].axhline(0, color='#333', lw=0.8)
ax[0].set_ylabel(r'Out-of-sample $R^2$ (%)'); ax[0].set_title('Equity premium, 1957-2024', loc='left', fontweight='bold'); ax[0].legend(frameon=False, loc='lower left')
for i, (h, k) in enumerate(v):
    ax[0].text(i - 0.18, h + 0.15 if h > 0 else h + 0.2, f'{h:.1f}', ha='center', fontsize=10, color='#222' if h > 0 else 'white'); ax[0].text(i + 0.18, k + 0.15, f'{k:.1f}', ha='center', fontsize=10)
V = pd.read_csv('results/arenaB_real_valinflation.csv').iloc[-1]
vals = [V.val_ts, V.val_cv, V.oos_ic]; cols = [C, L, G]
for i, (s, c) in enumerate(zip(vals, cols)):
    ax[1].bar(i, s, 0.6, color=c); ax[1].text(i, s + 0.3, f'{s:.1f}', ha='center', fontsize=10)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(['Purged\nvalidation', 'Shuffled\ncross-validation', 'Realised\nout of sample'], fontsize=10)
ax[1].set_ylabel('Rank IC of LightGBM (%)'); ax[1].set_title('Industry rotation, 1991-2026', loc='left', fontweight='bold')
ax[1].text(1, 16.2, 'shuffled CV overstates skill about 7x', ha='center', fontsize=9.5, color='#555'); ax[1].set_ylim(0, 17.5)
labs = ['Recession', 'Expansion', '1957-89', '1990-07', '2008-24']; keys = ['recession', 'expansion', '1957-1989', '1990-2007', '2008-2024']
x = np.arange(5)
ax[2].bar(x - 0.18, [rg.loc['clean', k] for k in keys], 0.34, color=C, label='Honest: concentrated')
ax[2].bar(x + 0.18, [rg.loc['all_leaks', k] for k in keys], 0.34, color=L, label='Leaky: uniform')
ax[2].set_xticks(x); ax[2].set_xticklabels(labs, fontsize=10); ax[2].axhline(0, color='#333', lw=0.8)
ax[2].set_ylabel(r'$R^2$ of combination forecast (%)'); ax[2].set_title('Regime signature of leakage', loc='left', fontweight='bold'); ax[2].legend(frameon=False, loc='lower left')
fig.suptitle('How much of financial machine learning is leakage?  Five pipeline shortcuts, switched on and off in a full factorial, on real and placebo data', fontsize=12.5, x=0.01, ha='left')
plt.tight_layout(rect=(0, 0, 1, 0.94))
plt.savefig('paper/figs/graphical_abstract.png', dpi=100); plt.savefig('paper/figs/graphical_abstract_hires.png', dpi=300); plt.savefig('paper/figs/graphical_abstract.pdf')
