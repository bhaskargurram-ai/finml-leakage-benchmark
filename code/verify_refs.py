import requests, json, sys, time
H={'User-Agent':'research-script/0.1'}
qs=[l.strip() for l in open(sys.argv[1]) if l.strip()]
out=[]
for q in qs:
    for k in range(5):
        try:
            r=requests.get('https://api.crossref.org/works',params={'query.bibliographic':q,'rows':6,'select':'DOI,title,author,issued,container-title,volume,page,issue,type'},headers=H,timeout=60).json(); break
        except Exception: time.sleep(5)
    items=r['message']['items']
    pref=[x for x in items if x.get('type') in ('journal-article','book','book-chapter','proceedings-article')]
    it=(pref or items or [{}])[0]
    rec={'q':q,'doi':it.get('DOI'),'title':(it.get('title') or [''])[0],'journal':(it.get('container-title') or [''])[0],'year':it.get('issued',{}).get('date-parts',[[None]])[0][0],
         'authors':[(a.get('family',''),a.get('given','')) for a in it.get('author',[])],'volume':it.get('volume'),'issue':it.get('issue'),'page':it.get('page'),'type':it.get('type')}
    out.append(rec); print(f"{rec['year']} | {rec['journal'][:35]} | {rec['title'][:80]} | {rec['doi']}",flush=True); time.sleep(0.2)
json.dump(out,open(sys.argv[2],'w'),indent=0)
