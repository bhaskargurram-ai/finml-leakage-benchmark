import requests, json, sys, time, re
H={'User-Agent':'research-script/0.1'}
J={'IRFA':'1057-5219','CompEcon':'0927-7099','QF':'1469-7688','FRL':'1544-6123','JForecast':'0277-6693','IJF':'0169-2070','FinInnov':'2199-4730','NAJEF':'1062-9408','JEF':'0927-5398'}
def inv(ab):
    if not ab: return ''
    w={}
    for k,v in ab.items():
        for i in v: w[i]=k
    return ' '.join(w[i] for i in sorted(w))
out=[]
for jn,issn in J.items():
    n=0
    for page in range(1,10):
        params={'filter':f'primary_location.source.issn:{issn},publication_year:2015-2026,title_and_abstract.search:machine learning|deep learning|neural network|random forest|gradient boosting|LSTM|XGBoost',
                'per-page':200,'page':page,'select':'id,doi,title,publication_year,abstract_inverted_index,cited_by_count'}
        for k in range(4):
            try: r=requests.get('https://api.openalex.org/works',params=params,headers=H,timeout=60).json(); assert 'results' in r; break
            except Exception: time.sleep(3)
        for w in r.get('results',[]):
            out.append(dict(journal=jn,doi=w['doi'],title=w['title'],year=w['publication_year'],cites=w['cited_by_count'],abstract=inv(w['abstract_inverted_index'])))
            n+=1
        if len(r.get('results',[]))<200: break
    print(jn,n,flush=True)
json.dump(out,open(sys.argv[1],'w'))
