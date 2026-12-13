import requests, json, re, sys, time
H={'User-Agent':'research-script/0.1'}
# key -> DOI (verified via Crossref; corrected where the bibliographic search matched a working-paper version)
REFS = {
 'welch2008':'10.1093/rfs/hhm014','goyal2024':'10.1093/rfs/hhae044','campbell2008':'10.1093/rfs/hhm055','clark2007':'10.1016/j.jeconom.2006.05.023',
 'diebold1995':'10.1080/07350015.1995.10524599','giacomini2010':'10.1002/jae.1177','rapach2010':'10.1093/rfs/hhp063','gu2020':'10.1093/rfs/hhaa009',
 'kelly2024':'10.1111/jofi.13298','bailey2017pbo':'10.21314/jcf.2016.322','bailey2014dsr':'10.3905/jpm.2014.40.5.094','harvey2016':'10.1093/rfs/hhv059',
 'harvey2015':'10.3905/jpm.2015.42.1.013','hou2020':'10.1093/rfs/hhy131','mclean2016':'10.1111/jofi.12365','jensen2023':'10.1111/jofi.13249',
 'pesaran1995':'10.1111/j.1540-6261.1995.tb04055.x','pesaran2007':'10.1016/j.jeconom.2006.03.010','timmermann2008':'10.1016/j.ijforecast.2007.07.008',
 'paye2006':'10.1016/j.jempfin.2005.11.001','lettau2008':'10.1093/rfs/hhm074','henkel2011':'10.1016/j.jfineco.2010.09.008','dangl2012':'10.1016/j.jfineco.2012.04.003',
 'farmer2023':'10.1111/jofi.13229','kaufman2012':'10.1145/2382577.2382579','kapoor2023':'10.1016/j.patter.2023.100804','cerqueira2020':'10.1007/s10994-020-05910-7',
 'bergmeir2018':'10.1016/j.csda.2017.11.003','bergmeir2012':'10.1016/j.ins.2011.12.028','fischer2018':'10.1016/j.ejor.2017.11.054','krauss2017':'10.1016/j.ejor.2016.10.031',
 'arnott2019':'10.3905/jfds.2019.1.064','avramov2023':'10.1287/mnsc.2022.4449','white2000':'10.1111/1468-0262.00152','hansen2005':'10.1198/073500105000000063',
 'hansen2011':'10.3982/ECTA5771','sullivan1999':'10.1111/0022-1082.00163','lo2002':'10.2469/faj.v58.n4.2453','lo1990':'10.1093/rfs/3.3.431',
 'chen2022':'10.1561/104.00000112','leung2021':'10.3905/jfds.2021.1.062','sezer2020':'10.1016/j.asoc.2020.106181','kumbure2022':'10.1016/j.eswa.2022.116659',
 'henrique2019':'10.1016/j.eswa.2019.01.012','peng2024':'10.1016/j.irfa.2024.103474','xu2024':'10.1080/14697688.2024.2409278','malladi2026':'10.1016/j.irfa.2026.105252',
 'croushore2001':'10.1016/s0304-4076(01)00072-0','hodrick1997':'10.2307/2953682','hamilton2018':'10.1162/rest_a_00706','neely2014':'10.1287/mnsc.2013.1838',
 'ang2007':'10.1093/rfs/hhl021','goyal2003':'10.1287/mnsc.49.5.639.15149','inoue2005':'10.1081/etc-200040785','hansen2015':'10.3982/ecta10581',
 'moskowitz1999':'10.1111/0022-1082.00146','jegadeesh1993':'10.1111/j.1540-6261.1993.tb04702.x','glasserman2023':'10.3905/jfds.2023.1.143',
 'kozak2020':'10.1016/j.jfineco.2019.06.008','bianchi2021':'10.1093/rfs/hhaa062','cakici2023':'10.1093/rof/rfad025','dong2022':'10.1111/jofi.13099',
 'politis1994':'10.1080/01621459.1994.10476870','newey1987':'10.2307/1913610','ledoit2008':'10.1016/j.jempfin.2008.03.002','fama1993':'10.1016/0304-405x(93)90023-5',
 'tashman2000':'10.1016/s0169-2070(00)00065-0','roberts2017':'10.1111/ecog.02881','masum2026':'10.1002/eng2.70893','bouteska2024':'10.1016/j.irfa.2023.103055',
 'cakici2024crypto':'10.1016/j.irfa.2024.103244','cakici2024countries':'10.1016/j.irfa.2024.103569','ouyang2026':'10.1016/j.irfa.2025.104829',
 'yilmaz2022':'10.1007/s10614-022-10338-3','alkhasawneh2024':'10.1007/s10614-024-10714-1','zhang2020compecon':'10.1007/s10614-020-10013-5',
 'chen2019qf':'10.1080/14697688.2019.1622287','kim2022qf':'10.1080/14697688.2022.2041208','sirignano2019':'10.1080/14697688.2019.1622295',
}
MANUAL = r'''
@book{lopezdeprado2018,author={L{\'o}pez de Prado, Marcos},title={Advances in Financial Machine Learning},publisher={Wiley},address={Hoboken, NJ},year={2018}}
@inproceedings{ke2017,author={Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},title={{LightGBM}: A highly efficient gradient boosting decision tree},booktitle={Advances in Neural Information Processing Systems},volume={30},pages={3146--3154},year={2017}}
@incollection{shapley1953,author={Shapley, Lloyd S.},title={A value for n-person games},booktitle={Contributions to the Theory of Games II},editor={Kuhn, H. W. and Tucker, A. W.},publisher={Princeton University Press},pages={307--317},year={1953}}
@article{nagel2025,author={Nagel, Stefan},title={Seemingly virtuous complexity in return prediction},journal={SSRN Working Paper No. 5386615},year={2025},doi={10.2139/ssrn.5386615}}
@article{lopezlira2025,author={Lopez-Lira, Alejandro and Tang, Yuehua and Zhu, Mingyin},title={The memorization problem: Can we trust {LLMs}' economic forecasts?},journal={arXiv preprint arXiv:2504.14765},year={2025}}
@article{zhang2026alpha,author={Zhang, Fan and Li, Zhen and Peng, Sijia and Chen, Yu},title={When alpha disappears: A one-switch benchmark for decision-time leakage in financial backtests},journal={arXiv preprint arXiv:2605.23959},year={2026}}
@article{wiecki2016,author={Wiecki, Thomas and Campbell, Andrew and Lent, Justin and Stauth, Jessica},title={All that glitters is not gold: Comparing backtest and out-of-sample performance on a large cohort of trading algorithms},journal={Journal of Investing},volume={25},number={3},pages={69--80},year={2016}}
@misc{french2026,author={French, Kenneth R.},title={Data Library: 49 Industry Portfolios and {Fama/French} 3 Factors (daily and monthly)},howpublished={\url{https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html}},note={Accessed 12 December 2026},year={2026}}
@misc{fred2026,author={{Federal Reserve Bank of St. Louis}},title={{FRED}, Federal Reserve Economic Data: {USREC}, {VIXCLS}},howpublished={\url{https://fred.stlouisfed.org}},note={Accessed 12 December 2026},year={2026}}
'''
def esc(s): return s.replace('&amp;','\\&').replace('&','\\&').replace('%','\\%').replace('_','\\_')
out=[]
bad=[]
for k,doi in REFS.items():
    for t in range(4):
        try: r=requests.get('https://api.crossref.org/works/'+doi,headers=H,timeout=60); break
        except Exception: time.sleep(3)
    if r.status_code!=200: bad.append((k,doi,r.status_code)); continue
    m=r.json()['message']
    au=' and '.join(f"{a.get('family','')}, {a.get('given','')}".strip(', ') for a in m.get('author',[])) or '{'+(m.get('publisher',''))+'}'
    yr=(m.get('published-print') or m.get('issued'))['date-parts'][0][0]
    title=re.sub('<[^>]+>','',(m.get('title') or [''])[0])
    j=(m.get('container-title') or [''])[0]
    typ='article' if m['type']=='journal-article' else 'misc'
    f=[f"author={{{esc(au)}}}",f"title={{{{{esc(title)}}}}}",f"year={{{yr}}}",f"doi={{{doi}}}"]
    if j: f.append(f"journal={{{esc(j)}}}")
    for a,b in [('volume','volume'),('issue','number'),('page','pages')]:
        if m.get(a): f.append(f"{b}={{{esc(m[a]).replace('-','--')}}}")
    out.append(f"@{typ}{{{k},\n  "+',\n  '.join(f)+"\n}")
    time.sleep(0.15)
open(sys.argv[1],'w').write('\n\n'.join(out)+'\n'+MANUAL)
print('ok',len(out),'bad',bad)
