"""Parse raw public data into clean parquet/CSV panels. All sources are first-party:
Kenneth R. French Data Library, Goyal-Welch-Zafirov predictor data (2024 vintage), FRED."""
import pandas as pd, numpy as np, io, sys, hashlib, json, os
RAW = sys.argv[1]; OUT = sys.argv[2]

def french_block(path, header_contains, date_len):
    lines = open(path, encoding='latin-1').read().splitlines()
    start = None
    for i, l in enumerate(lines):
        if header_contains in l:
            start = i + 1; break
    if start is None:  # factor files: first header line starting with ','
        start = next(i for i, l in enumerate(lines) if l.startswith(','))
    hdr = [c.strip() for c in lines[start].split(',')]
    rows = []
    for l in lines[start + 1:]:
        p = l.split(',')
        d = p[0].strip()
        if not (d.isdigit() and len(d) == date_len):
            break
        rows.append([d] + [float(x) for x in p[1:]])
    df = pd.DataFrame(rows, columns=['date'] + hdr[1:])
    fmt = '%Y%m%d' if date_len == 8 else '%Y%m'
    df['date'] = pd.to_datetime(df['date'], format=fmt)
    df = df.set_index('date').replace([-99.99, -999], np.nan) / 100.0
    return df

u = os.path.join(RAW, 'unz')
ind_d = french_block(f'{u}/49_Industry_Portfolios_Daily.csv', 'Average Value Weighted Returns -- Daily', 8)
ind_m = french_block(f'{u}/49_Industry_Portfolios.csv', 'Average Value Weighted Returns -- Monthly', 6)
ff_d = french_block(f'{u}/F-F_Research_Data_Factors_daily.csv', '__none__', 8)
ff_m = french_block(f'{u}/F-F_Research_Data_Factors.csv', '__none__', 6)
p25_d = french_block(f'{u}/25_Portfolios_5x5_Daily.csv', 'Average Value Weighted Returns -- Daily', 8)
for name, df in [('ind49_daily', ind_d), ('ind49_monthly', ind_m), ('ff3_daily', ff_d), ('ff3_monthly', ff_m), ('p25_daily', p25_d)]:
    df.to_pickle(f'{OUT}/{name}.pkl'); print(name, df.shape, df.index.min().date(), df.index.max().date(), 'NaN frac', round(float(df.isna().mean().mean()), 4))

gw = pd.read_csv(f'{RAW}/gw2024.csv', thousands=',', na_values=['NaN'])
gw['date'] = pd.to_datetime(gw['yyyymm'].astype(str), format='%Y%m')
gw = gw.set_index('date').drop(columns='yyyymm')
gw.to_pickle(f'{OUT}/gw_monthly.pkl'); print('gw', gw.shape, gw.index.min().date(), gw.index.max().date())

fred = {}
for s in ['USREC', 'VIXCLS', 'DGS10', 'DTB3']:
    f = pd.read_csv(f'{RAW}/fred_{s}.csv', na_values=['.', ''])
    f['observation_date'] = pd.to_datetime(f['observation_date'])
    fred[s] = f.set_index('observation_date')[s]
    fred[s].to_pickle(f'{OUT}/fred_{s}.pkl')
    print(s, fred[s].index.min().date(), fred[s].index.max().date())

# provenance manifest
man = {}
for fn in sorted(os.listdir(RAW)):
    p = os.path.join(RAW, fn)
    if os.path.isfile(p):
        man[fn] = {'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest(), 'bytes': os.path.getsize(p)}
json.dump(man, open(f'{OUT}/provenance_sha256.json', 'w'), indent=1)
