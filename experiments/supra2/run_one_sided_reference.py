import os,json,math,torch
from raw_qwen3 import *
from run_extended_reference import make_probes,nll_from_hidden,wiki_hidden
MODEL='/mnt/data/model(20260810-205626).safetensors'; TOK='/mnt/data/research_model/tokenizer (3)(8).json'
torch.set_num_threads(max(1,min(16,os.cpu_count() or 4)))
tok=ByteLevelBPETokenizer(TOK); m=Qwen3Raw(MODEL); E=m.embed.float(); base=m.final_norm.float(); r=E.pow(2).mean(0).sqrt(); g=r.log().mean().exp()
probes=make_probes(tok); h=batch_last_hidden(m,[tok.encode(p) for _,p,_ in probes],24); y=torch.tensor([tok.encode(t)[0] for _,_,t in probes])
hw,yw,_=wiki_hidden(m,tok,max_tokens=512,block=256)
def make(kind,beta):
 mult=(g/r).pow(beta)
 if kind=='high_only': mult=torch.where(r>g,mult,torch.ones_like(mult))
 if kind=='low_only': mult=torch.where(r<g,mult,torch.ones_like(mult))
 if kind=='top_quartile':
  q=torch.quantile(r,.75); mult=torch.where(r>q,mult,torch.ones_like(mult))
 if kind=='bottom_quartile':
  q=torch.quantile(r,.25); mult=torch.where(r<q,mult,torch.ones_like(mult))
 w=base*mult; w=w*(base.pow(2).mean().sqrt()/w.pow(2).mean().sqrt()); return w
def pm(w):
 lg=m.rms(h,w)@E.T; tgt=lg[torch.arange(len(y)),y]; rank=1+(lg>tgt[:,None]).sum(-1); lp=tgt-torch.logsumexp(lg,-1)
 return {'top1':float((rank==1).float().mean()),'top10':float((rank<=10).float().mean()),'mean_rank':float(rank.float().mean()),'mean_logp':float(lp.mean())}
out={'baseline':{'probe':pm(base),'wiki':nll_from_hidden(m,hw,yw,base)}}
for kind in ['full','high_only','low_only','top_quartile','bottom_quartile']:
 for b in [.025,.05,.075,.1,.15]:
  w=make(kind,b) if kind!='full' else aarr_weight(E,base,b,1.0)[0]
  out[f'{kind}_{b}']={'probe':pm(w),'wiki':nll_from_hidden(m,hw,yw,w)}
json.dump(out,open('/mnt/data/aarr_one_sided_results.json','w'),indent=2)
for k,v in sorted(out.items(), key=lambda kv:(kv[1]['wiki']['ppl'],kv[1]['probe']['mean_rank'])):
 print(k,'PPL',round(v['wiki']['ppl'],4),'rank',round(v['probe']['mean_rank'],3),'top1',round(v['probe']['top1'],4),'logp',round(v['probe']['mean_logp'],4))
