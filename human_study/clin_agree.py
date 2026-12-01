import csv,collections,statistics as st
from sklearn.metrics import cohen_kappa_score
M=['EG','SWC','IAF','CFR','ABS','SCR_R']
def load(f):
    rows=list(csv.reader(open(f'clinician_ratings/rating_sheet_{f}.csv')))
    out={}
    for r in rows[1:]:
        d={}
        for i,m in enumerate(M):
            v=r[2+i].strip()
            d[m]=None if v in ('','N/A') else float(v.split()[0])
        out[r[0]]=d
    return out
R={k:load(k) for k in ['LLM_gemini','LLM_qwen','rater_A','rater_B']}
key={r['sample_id']:r['model'] for r in csv.DictReader(open('clinician_judge_60_KEY_DO_NOT_SHARE.csv'))}
def clin(s,m):
    v=[R[c][s][m] for c in ('rater_A','rater_B') if R[c][s][m] is not None]
    return sum(v)/len(v) if v else None
R['Clinician']={s:{m:clin(s,m) for m in M} for s in R['rater_A']}
def hu(v): return f"{int(v*10+0.5+1e-9)/10:.1f}"
print('=== TABLE (x100; n = cases scored)')
names={'gpt-6-astra':'GPT-6 Astra$^{*}$','medgemma-27b-it':'MedGemma-27B','qwen3.8-27b':'Qwen3.8-27B'}
for mod,lab in names.items():
    ss=[s for s in key if key[s]==mod]
    cells=[]
    for j in ('LLM_gemini','LLM_qwen','Clinician'):
        for m in M:
            v=[R[j][s][m] for s in ss if R[j][s][m] is not None]
            c=hu(100*sum(v)/len(v)) if v else '--'
            if m in ('ABS','SCR_R') and v: c+=f'\\textsubscript{{{len(v)}}}'
            cells.append(c)
    print(lab+' & '+' & '.join(cells)+r' \\')
anc=lambda x:int(round(x*4))
def agree(a,b,m):
    p=[(R[a][s][m],R[b][s][m]) for s in R['rater_A'] if R[a][s][m] is not None and R[b][s][m] is not None]
    if len(p)<3: return len(p),None,None
    x=[anc(u) for u,_ in p]; y=[anc(v) for _,v in p]
    k=cohen_kappa_score(x,y,weights='quadratic',labels=[0,1,2,3,4]) if len(set(x)|set(y))>1 else float('nan')
    mae=100*sum(abs(u-v) for u,v in p)/len(p)
    return len(p),k,mae
print('\n=== AGREEMENT: quadratic-weighted kappa on anchors (0/.25/.5/.75/1), MAE x100, n pairs')
pairs=[('LLM_gemini','LLM_qwen'),('LLM_gemini','Clinician'),('LLM_qwen','Clinician'),('rater_A','rater_B'),('LLM_gemini','rater_A'),('LLM_gemini','rater_B'),('LLM_qwen','rater_A'),('LLM_qwen','rater_B')]
print('metric  '+'  '.join(f'{a.replace("LLM_","")}-{b.replace("LLM_","")}' for a,b in pairs))
for m in M:
    out=[]
    for a,b in pairs:
        n,k,mae=agree(a,b,m)
        out.append(f'{k:.2f}/{mae:.0f}/{n}' if k is not None else f'-/{n}')
    print(f'{m:6}  '+'  '.join(out))
# mean over the 4 core metrics
