import json, math, os, time, torch, copy
from raw_qwen3 import *
from run_extended_reference import make_probes, probe_eval, pearson, nll_from_hidden
MODEL='/mnt/data/model(20260810-205626).safetensors'; TOK='/mnt/data/research_model/tokenizer (3)(8).json'; WIKI='/mnt/data/wikitext2_test.txt'
torch.set_num_threads(max(1,min(16,os.cpu_count() or 4)))
tok=ByteLevelBPETokenizer(TOK); m=Qwen3Raw(MODEL); E=m.embed.float(); base=m.final_norm.float(); w_geo,r=aarr_weight(E,base,.05,1.0)
g=r.log().mean().exp(); mult=(g/r).pow(.05)
# same RMS normalization factor used by AARR, represented as positive multiplier
wm=base*mult; mult=mult*(base.pow(2).mean().sqrt()/wm.pow(2).mean().sqrt())
# Fresh probe cache
probes=make_probes(tok); seqs=[tok.encode(p) for _,p,_ in probes]; h=batch_last_hidden(m,seqs,batch_size=24); y=torch.tensor([tok.encode(t)[0] for _,_,t in probes])
def probe_metric(w):
 lg=m.rms(h,w)@E.T; tgt=lg[torch.arange(len(y)),y]; rank=1+(lg>tgt[:,None]).sum(-1); lp=tgt-torch.logsumexp(lg,-1)
 return {'top1':float((rank==1).float().mean()),'top10':float((rank<=10).float().mean()),'mean_rank':float(rank.float().mean()),'mean_logp':float(lp.mean())}
# Proper matched random/permutation controls
G=torch.Generator().manual_seed(8112026); controls=[]
logmult=mult.log(); target_std=logmult.std(unbiased=False)
for kind in ['permuted','random']:
 for i in range(24):
  if kind=='permuted': mm=mult[torch.randperm(len(mult),generator=G)]
  else:
   z=torch.randn(len(mult),generator=G); z=(z-z.mean())/(z.std(unbiased=False)+1e-12)*target_std; mm=z.exp()
  ww=base*mm; ww=ww*(base.pow(2).mean().sqrt()/ww.pow(2).mean().sqrt())
  controls.append({'kind':kind,**probe_metric(ww)})
# Activation geometry across depth on WikiText first 256 tokens
text=open(WIKI,encoding='utf-8').read(); ids=tok.encode(text)[:256]
hlast,layers=m.hidden(torch.tensor(ids),return_layers=True)
act=[]
for i,z in enumerate(layers):
 rms=z[0].float().pow(2).mean(0).sqrt(); act.append({'stage':i,'corr_activation_rms_vs_embed_rms':pearson(rms,r),'act_rms_cv':float(rms.std(unbiased=False)/rms.mean())})
# Effective readout anisotropy
def anis(w):
 e=r*w.abs(); return {'max_min':float(e.max()/e[e>0].min()),'cv':float(e.std(unbiased=False)/e.mean())}
# Internal norm edit intervention on a 64-probe fixed subset and Wiki first 256.
subset=probes[:64]
def eval_model_current():
 hh=batch_last_hidden(m,[tok.encode(p) for _,p,_ in subset],batch_size=16); yy=torch.tensor([tok.encode(t)[0] for _,_,t in subset]); lg=m.logits_from_hidden(hh); tgt=lg[torch.arange(len(yy)),yy]; rank=1+(lg>tgt[:,None]).sum(-1); lp=tgt-torch.logsumexp(lg,-1); return {'top1':float((rank==1).float().mean()),'mean_rank':float(rank.float().mean()),'mean_logp':float(lp.mean())}
base_sub=eval_model_current(); interventions={'baseline':base_sub}
for key in ['model.layers.0.input_layernorm.weight','model.layers.11.post_attention_layernorm.weight']:
 orig=m.w[key].clone(); candidate=orig*mult; candidate=candidate*(orig.float().pow(2).mean().sqrt()/candidate.float().pow(2).mean().sqrt()); m.w[key]=candidate
 interventions[key]=eval_model_current(); m.w[key]=orig
# combo late post+final
key='model.layers.11.post_attention_layernorm.weight'; orig=m.w[key].clone(); cand=orig*mult; cand=cand*(orig.float().pow(2).mean().sqrt()/cand.float().pow(2).mean().sqrt()); m.w[key]=cand; origfn=m.final_norm; m.final_norm=w_geo
interventions['L11.post_attention + final']=eval_model_current(); m.w[key]=orig; m.final_norm=origfn
out={'aarr_probe':probe_metric(w_geo),'controls':controls,'activation_geometry':act,'effective_readout_anisotropy':{'baseline':anis(base),'AARR_beta0.05':anis(w_geo)},'internal_interventions_64probe':interventions}
json.dump(out,open('/mnt/data/aarr_followup_results.json','w'),indent=2)
print(json.dumps(out,indent=2))
