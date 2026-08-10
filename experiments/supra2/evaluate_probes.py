#!/usr/bin/env python
import argparse,json,sys,torch
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from raw_qwen3 import ByteLevelBPETokenizer,Qwen3Raw,batch_last_hidden
sys.path.insert(0,str(HERE.parents[1]/'src'))
from aarr.core import make_aarr_weight

p=argparse.ArgumentParser()
p.add_argument('--model',required=True); p.add_argument('--tokenizer',required=True); p.add_argument('--probes',default=str(HERE/'probes_frozen_80.json'))
p.add_argument('--mode',choices=['baseline','full','sparse-high'],default='sparse-high'); p.add_argument('--beta',type=float,default=.05); p.add_argument('--quantile',type=float,default=.95)
a=p.parse_args()
tok=ByteLevelBPETokenizer(a.tokenizer); model=Qwen3Raw(a.model); E=model.embed.float(); w=model.final_norm
if a.mode!='baseline':w=make_aarr_weight(E,w,beta=a.beta,mode=a.mode,quantile=a.quantile,preserve_rms=False)[0]
P=json.load(open(a.probes)); seqs=[tok.encode(x['prompt']) for x in P]; h=batch_last_hidden(model,seqs,24); y=torch.tensor([tok.encode(x['target'])[0] for x in P])
lg=model.rms(h,w)@E.T; tgt=lg[torch.arange(len(y)),y]; rank=1+(lg>tgt[:,None]).sum(-1); lp=tgt-torch.logsumexp(lg,-1)
print(json.dumps({'n':len(P),'top1':float((rank==1).float().mean()),'top10':float((rank<=10).float().mean()),'mean_rank':float(rank.float().mean()),'mean_logp':float(lp.mean())},indent=2))
