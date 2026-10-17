#!/usr/bin/env python3
"""Stratify completed -D NC captures by the PI soft-match b-response pools."""
import argparse, json, re, string
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def soft_match(prediction,target):
    def norm(s):
        s=re.sub(r'\\b(a|an|the)\\b',' ',''.join(ch for ch in s.lower() if ch not in string.punctuation))
        return ' '.join(s.split())
    g=norm(target).strip(); p=norm(prediction)
    return bool(g) and (p==g or g in p)

DATASETS=('hotpot','2wikimultihop','musique')
NAMES={'hotpot':'HotpotQA','2wikimultihop':'2WikiMultihopQA','musique':'MuSiQue'}
CONDS=('s_minus_pre','s_minus_post','s_plus_pre','s_null_pre')
LABELS={'s_minus_pre':'s⁻ untreated','s_minus_post':'s⁻ −D suppressed','s_plus_pre':'s⁺','s_null_pre':'s₀'}

def pool(r):
    m=r.get('m_response','').strip(); a=r['gold_a']; b=r['gold_b']
    if m and soft_match(m,b) and not soft_match(m,a): return 'exact_b'
    if m and not soft_match(m,a) and not soft_match(m,b): return 'other'
    return 'excluded'

def main(root):
  for wanted, title in [('exact_b','exact-b responses'),('other','neither-a-nor-b responses')]:
    fig, axes=plt.subplots(len(DATASETS),3,figsize=(15,11),squeeze=False); report={'pool':wanted,'datasets':{}}
    for i,ds in enumerate(DATASETS):
      d=root/f'qwen_{ds}_2k'; z=np.load(d/'intervention_nc/intervention_nc_per_pair.npz',allow_pickle=True)
      rows={str(x):j for j,x in enumerate(z['ids'])}; rs={}
      for line in open(d/'tri_responses.jsonl'): 
        r=json.loads(line); rs[str(r['id'])]=pool(r)
      keep=np.array([rs.get(str(x))==wanted for x in z['ids']]); report['datasets'][ds]={'matched_n':int(keep.sum()),'total':len(keep)}
      for j,metric in enumerate(('nc3_a','nc3_b','margin')):
        ax=axes[i,j]
        x=np.arange(1,z[f'nc3_a_{CONDS[0]}'].shape[1])
        for c in CONDS:
          key=f'{metric}_{c}'; vals=z[key][keep]
          if len(vals):
            mu=np.nanmean(vals[:,1:],0); sem=np.nanstd(vals[:,1:],0,ddof=1)/np.sqrt(len(vals)) if len(vals)>1 else np.zeros_like(mu)
            ax.plot(x,mu,label=LABELS[c]);
            if len(vals)>1: ax.fill_between(x,mu-sem,mu+sem,alpha=.1)
        ax.axhline(0,color='k',lw=.6,alpha=.3); ax.axvspan(x[-1]-.35,x[-1]+.35,color='grey',alpha=.12)
        ax.set_title(f'{NAMES[ds]} · {metric} (n={int(keep.sum())})'); ax.set_xlabel('Depth (final norm included)'); ax.grid(alpha=.15)
        if j==0: ax.set_ylabel('value')
        if i==0 and j==2: ax.legend(fontsize=8)
    fig.suptitle(f'−D intervention NC metrics · PI b-response protocol\n{title}',fontsize=16,fontweight='bold')
    fig.tight_layout(rect=(0,.02,1,.94)); out=root/f'fig_intervention_nc_pi_2k_{wanted}.png'; fig.savefig(out,dpi=180); plt.close(fig)
    (out.with_suffix('.json')).write_text(json.dumps(report,indent=2)+'\n'); print('Wrote',out,report)
if __name__=='__main__':
  p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT/'nc_out'); main(p.parse_args().root)
