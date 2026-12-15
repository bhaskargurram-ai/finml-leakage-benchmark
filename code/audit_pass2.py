"""Test-retest agreement between the two automated full-text coding passes,
audit denominators, Wilson intervals and the composition of the high-risk set."""
import json, csv, math, collections as C
p1={json.loads(l)['key']:json.loads(l) for l in open('lit/fulltext_codes.jsonl')}
p2={json.loads(l)['key']:json.loads(l) for l in open('lit/fulltext_evidence_pass2.jsonl')}
km={r['key']:r for r in csv.DictReader(open('lit/fulltext_keymap.csv'))}
elig=[k for k in km if km[k]['eligible']=='yes']
cat=['eligible','split','preproc_scope','two_sided_transform','tuning_data','purge_or_embargo',
     'execution_lag_or_release_lag_discussed','multiple_testing_or_snooping_adjustment','forecast_comparison_test',
     'transaction_costs','regime_or_subperiod_analysis','benchmark','code_or_data_available']
def wilson(k,n,z=1.959964):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h
def kappa(a,b):
    n=len(a); po=sum(x==y for x,y in zip(a,b))/n
    ca,cb=C.Counter(a),C.Counter(b); pe=sum(ca[c]*cb.get(c,0) for c in ca)/n/n
    return po,(po-pe)/(1-pe) if pe<1 else float('nan')
out=[]
print('n eligible pass1',len(elig),'| pass2 eligible',sum(p2[k]['eligible']=='yes' for k in elig))
tot_a=tot_n=0
for c in cat:
    a=[str(p1[k][c]) for k in elig]; b=[str(p2[k][c]) for k in elig]
    po,ka=kappa(a,b); tot_a+=sum(x==y for x,y in zip(a,b)); tot_n+=len(a)
    out.append((c,round(100*po,1),round(ka,2)))
    print(f'{c:45s} agree {100*po:5.1f}%  kappa(test-retest) {ka:5.2f}')
print('overall agreement %.1f%% (%d/%d)'%(100*tot_a/tot_n,tot_a,tot_n))
csv.writer(open('results/audit_retest.csv','w')).writerows([('item','agree_pct','kappa_retest')]+out+[('overall',round(100*tot_a/tot_n,1),'')])
# counts, both passes
def high(d):
    r=[]
    if d['split'] in('random_or_shuffled_split','kfold_cv_on_time_series'): r.append('shuffled_or_kfold')
    if d['preproc_scope']=='fit_on_full_sample': r.append('full_sample_preproc')
    if d['two_sided_transform']=='yes': r.append('two_sided')
    if d['tuning_data']=='tuned_on_test_or_unclear': r.append('tuning_test_or_unclear')
    return r
for name,P in(('pass1',p1),('pass2',p2)):
    hs={k:high(P[k]) for k in elig}
    n=sum(bool(v) for v in hs.values())
    print(name,'high-risk',n,'/',len(elig),'Wilson',[round(100*x,1) for x in wilson(n,len(elig))])
    print('  composition',C.Counter(x for v in hs.values() for x in v),'| n practices per paper',C.Counter(len(v) for v in hs.values()))
    print('  only tuning_unclear:',sum(v==['tuning_test_or_unclear'] for v in hs.values()))
    for c in ('split','preproc_scope','two_sided_transform','tuning_data','benchmark','transaction_costs'):
        print('  ',c,dict(C.Counter(str(P[k][c]) for k in elig)))
print('pass2 tuning_detail among pass1 tuned_on_test_or_unclear:',C.Counter(p2[k]['tuning_detail'] for k in elig if p1[k]['tuning_data']=='tuned_on_test_or_unclear'))
print('pass2 tuning_detail all:',C.Counter(p2[k]['tuning_detail'] for k in elig))
print('pass2 confirmed:',[k for k in elig if p2[k]['tuning_detail']=='tuned_on_test_confirmed'])
# confirmed-leak set: practices positively described in BOTH passes
def conf(k):
    r=[]
    for nm,f in(('shuffled_or_kfold',lambda d:d['split'] in('random_or_shuffled_split','kfold_cv_on_time_series')),
                ('full_sample_preproc',lambda d:d['preproc_scope']=='fit_on_full_sample'),
                ('two_sided',lambda d:d['two_sided_transform']=='yes')):
        if f(p1[k]) and f(p2[k]): r.append(nm)
    if p2[k]['tuning_detail']=='tuned_on_test_confirmed': r.append('test_tuning_confirmed_pass2')
    return r
cf={k:conf(k) for k in elig}
n=sum(bool(v) for v in cf.values()); print('confirmed in both passes (or test tuning confirmed in pass 2):',n,[round(100*x,1) for x in wilson(n,26)],C.Counter(x for v in cf.values() for x in v))
n2=sum(bool([x for x in v if x!='test_tuning_confirmed_pass2']) for v in cf.values()); print('confirmed in both passes excl. tuning:',n2,[round(100*x,1) for x in wilson(n2,26)])
print('Wilson 14/26',[round(100*x,1) for x in wilson(14,26)],'15/26',[round(100*x,1) for x in wilson(15,26)],'5/17',[round(100*x,1) for x in wilson(5,17)],'6/32',[round(100*x,1) for x in wilson(6,32)])
print('journal of 26',C.Counter(km[k]['journal'] for k in elig))
json.dump({k:{'pass1':high(p1[k]),'both':cf[k]} for k in elig},open('results/audit_highrisk.json','w'),indent=0)
