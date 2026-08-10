import os,torch,json
from raw_qwen3 import *
from run_extended_reference import make_probes,nll_from_hidden,wiki_hidden
MODEL='/mnt/data/model(20260810-205626).safetensors'; TOK='/mnt/data/research_model/tokenizer (3)(8).json'
torch.set_num_threads(16); tok=ByteLevelBPETokenizer(TOK); m=Qwen3Raw(MODEL); E=m.embed.float(); base=m.final_norm.float(); r=E.pow(2).mean(0).sqrt(); g=r.log().mean().exp()
P=make_probes(tok); h=batch_last_hidden(m,[tok.encode(p) for _,p,_ in P],24); y=torch.tensor([tok.encode(t)[0] for _,_,t in P]); hw,yw,_=wiki_hidden(m,tok,max_tokens=512,block=256)
def met(w):
 lg=m.rms(h,w)@E.T; t=lg[torch.arange(len(y)),y]; rk=1+(lg>t[:,None]).sum(-1); lp=t-torch.logsumexp(lg,-1); return {'rank':float(rk.float().mean()),'top1':float((rk==1).float().mean()),'logp':float(lp.mean())}
def wq(q,b):
 th=torch.quantile(r,q); mult=torch.where(r>th,(g/r).pow(b),torch.ones_like(r)); w=base*mult; return w*(base.pow(2).mean().sqrt()/w.pow(2).mean().sqrt())
res={}
for q,b in [(0.8,.05),(0.85,.05),(0.88,.05),(0.9,.05),(0.925,.05),(0.95,.05),(0.9,.075),(0.9,.1),(0.95,.075),(0.95,.1)]:
 w=wq(q,b); res[f'q{q}_b{b}']={'probe':met(w),'wiki':nll_from_hidden(m,hw,yw,w),'dims':int((r>torch.quantile(r,q)).sum())}
json.dump(res,open('/mnt/data/aarr_threshold_results.json','w'),indent=2)
for k,v in sorted(res.items(),key=lambda kv:kv[1]['wiki']['ppl']): print(k,v)
