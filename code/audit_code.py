import json, re, sys, pandas as pd
d = pd.DataFrame(json.load(open(sys.argv[1]))).drop_duplicates('doi')
txt = (d.title.fillna('') + ' . ' + d.abstract.fillna('')).str.lower()
pred = txt.str.contains(r'forecast|predict')
asset = txt.str.contains(r'stock return|equity premium|excess return|asset return|stock price|price movement|price direction|cryptocurrenc|bitcoin|stock market|index return|portfolio|trading strateg|market timing|returns? predict|cross-section of')
d = d[pred & asset & d.abstract.str.len().gt(200) & ~d.title.str.lower().str.contains('editor|erratum|corrigendum|retraction', na=False)].copy(); txt = (d.title + ' . ' + d.abstract).str.lower()
codes = {
 'out_of_sample': r'out-of-sample|out of sample|hold-?out|test (set|period|sample)',
 'rolling_walkforward': r'rolling[- ]window|walk[- ]forward|expanding[- ]window|recursive(ly)? (window|estimat|forecast)|rolling[- ]origin|moving window',
 'stat_test': r'diebold[- –]+mariano|\bdm test|clark[- –]+(and[- ]+)?west|clark[- –]+mccracken|model confidence set|superior predictive ability|reality check|giacomini',
 'economic_eval': r'sharpe|certainty equivalent|utility gain|trading strateg|portfolio|economic (value|significance|gain)|profit',
 'transaction_costs': r'transaction cost|trading cost|turnover|bid-ask|slippage',
 'regime_subperiod': r'regime|subperiod|sub-period|crisis|recession|covid|pandemic|structural break|bull|bear|business cycle',
 'leakage_awareness': r'look-?ahead|leakage|data[- ]snooping|data[- ]mining bias|backtest overfitting|multiple testing|p-hacking|survivorship|selection bias',
 'overfitting_mention': r'overfit',
 'benchmark_ha_rw': r'historical average|random walk|buy[- ]and[- ]hold|naive benchmark',
}
import warnings; warnings.filterwarnings('ignore')
for k, rx in codes.items(): d[k] = txt.str.contains(rx)
d['period'] = pd.cut(d.year, [2014, 2018, 2022, 2026], labels=['2015-18', '2019-22', '2023-26'])
d.to_csv(sys.argv[2], index=False)
print('N =', len(d)); print(d.groupby('journal').size().to_string())
print((100 * d[list(codes)].mean()).round(1).to_string())
print((100 * d.groupby('period')[list(codes)].mean()).round(1).T.to_string())
print(d.groupby('period').size())
