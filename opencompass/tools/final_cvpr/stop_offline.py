"""Stop-sequence control, offline: cut each failed call's raw action input at the first 'Response:' and re-parse it."""
import json,collections,re,os
M=[('gemma-4-31b-it','Gemma-4-31B'),('qwen3.8-27b','Qwen3.8-27B'),('internvl3.5-38b','InternVL3.5-38B'),('llama-4-scout-w4a16','Llama-4-Scout'),
   ('internvl3.5-8b','InternVL3.5-8B'),('lingshu-32b','Lingshu-32B'),('healthgpt-pro-27b','HealthGPT-Pro-27B')]
TM=json.load(open('data/Final_CVPR_clean/all/toolmeta.json'))
REQ={n:[i['name'] for i in (t.get('inputs') or []) if not i.get('optional')] for n,t in TM.items()}
ALLOWED={n:{i['name'] for i in (t.get('inputs') or [])} for n,t in TM.items()}
FILEARGS=('video','image')
st={m:collections.Counter() for m,_ in M}
for l in open('outputs/final_run/_analysis/per_question_v3.jsonl'):
    r=json.loads(l)
    if r['mode']!='end' or r['model'] not in st: continue
    c=st[r['model']]
    for x in r['calls']:
        if x['name']=='NoAction': c['noaction']+=1; continue   # not a tool call (as in the paper's failed-call rate)
        c['calls']+=1
        if not x['failed']: continue
        c['failed']+=1
        msg=x['err_msg'] or ''
        if 'Response:' not in msg: continue
        c['failed_resp']+=1
        if x['err']!='ARGS_ERROR' or not msg.startswith('invalid json format:'): c['resp_other']+=1; continue
        raw=msg[len('invalid json format:'):].split('Response:')[0].strip()
        raw=re.sub(r'(```\w*\s*)+$','',raw).strip()
        try: a=json.loads(raw)
        except Exception: c['still_bad_json']+=1; continue
        if not isinstance(a,dict) or x['name'] not in REQ: c['still_bad_json']+=1; continue
        if any(k not in a for k in REQ[x['name']]) or any(k not in ALLOWED[x['name']] for k in a): c['bad_args']+=1; continue
        if any(isinstance(a.get(k),str) and not os.path.exists(a[k]) for k in FILEARGS if k in a): c['bad_file']+=1; continue
        c['rescued']+=1
print(f"{'model':18}{'calls':>7}{'failed%':>9}{'w/ Resp%':>9}{'rescued':>9}{'stop fail%':>11}   breakdown")
for m,n in M:
    c=st[m]
    print(f"{n:18}{c['calls']:7}{100*c['failed']/c['calls']:9.1f}{100*c['failed_resp']/max(c['failed'],1):9.1f}{c['rescued']:9}{100*(c['failed']-c['rescued'])/c['calls']:11.1f}   "
          f"other-err {c['resp_other']}, bad json {c['still_bad_json']}, bad args {c['bad_args']}, missing file {c['bad_file']}, NoAction {c['noaction']}")
