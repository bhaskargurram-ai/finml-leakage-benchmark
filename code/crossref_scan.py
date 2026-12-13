import requests, json, sys, time
OUT=sys.argv[1]
J={'IRFA':'1057-5219','CompEcon':'0927-7099','QF':'1469-7688','FRL':'1544-6123','JForecast':'0277-6693','IJF':'0169-2070','EJOR':'0377-2217','ESWA':'0957-4174','FinInnov':'2199-4730','JFDS':None}
Q=['machine learning stock return prediction','deep learning forecasting stock','look-ahead bias','walk-forward backtest','out-of-sample predictability equity premium','backtest overfitting','data snooping','regime switching forecasting machine learning']
H={'User-Agent':'research-script/0.1'}
res={}
for jn,issn in J.items():
    if not issn: continue
    for q in Q:
        url='https://api.crossref.org/journals/%s/works'%issn
        try:
            r=requests.get(url,params={'query.bibliographic':q,'rows':40,'filter':'from-pub-date:2015-01-01','select':'DOI,title,author,issued,container-title,is-referenced-by-count,abstract'},headers=H,timeout=60)
            items=r.json()['message']['items']
        except Exception as e:
            print('ERR',jn,q,e); continue
        for it in items:
            d=it['DOI'].lower()
            if d in res: res[d]['queries'].append(q); continue
            res[d]={'doi':d,'journal':jn,'title':(it.get('title') or [''])[0],'year':it.get('issued',{}).get('date-parts',[[None]])[0][0],
                    'cites':it.get('is-referenced-by-count',0),'authors':[a.get('family','') for a in it.get('author',[])][:6],'abstract':it.get('abstract',''),'queries':[q]}
        time.sleep(0.3)
    print(jn,len(res),flush=True)
json.dump(list(res.values()),open(OUT,'w'),indent=0)
