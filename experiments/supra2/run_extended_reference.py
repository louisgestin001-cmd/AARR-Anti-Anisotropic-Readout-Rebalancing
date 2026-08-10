import os, json, math, random, time, statistics
import torch
from raw_qwen3 import ByteLevelBPETokenizer,Qwen3Raw,aarr_weight,batch_last_hidden

MODEL='/mnt/data/model(20260810-205626).safetensors'
TOK='/mnt/data/research_model/tokenizer (3)(8).json'
WIKI='/mnt/data/wikitext2_test.txt'
OUT='/mnt/data/aarr_extended_results.json'

def pearson(a,b):
    a=a.float(); b=b.float(); a=a-a.mean(); b=b-b.mean();
    return float((a*b).mean()/(a.std(unbiased=False)*b.std(unbiased=False)+1e-12))

def gini(x):
    x=x.abs().float().sort().values
    n=x.numel(); idx=torch.arange(1,n+1,dtype=torch.float32)
    return float((2*(idx*x).sum()/(n*x.sum()))-(n+1)/n)

def make_probes(tok):
    P=[]
    def add(cat,p,t):
        if len(tok.encode(t))==1: P.append((cat,p,t))
    # Fresh arithmetic patterns, not the initial tiny probe set.
    for a in range(0,10):
      for b in range(0,10):
        s=a+b
        if s<10: add('arithmetic_add',f'{a}+{b}=',str(s))
    for a in range(2,10):
      for b in range(0,a+1): add('arithmetic_sub',f'{a}-{b}=',str(a-b))
    for a in range(1,6):
      for b in range(1,6):
        p=a*b
        if p<10: add('arithmetic_mul',f'{a}*{b}=',str(p))
    facts=[
      ('capital','The capital of Germany is',' Berlin'),('capital','The capital of Italy is',' Rome'),('capital','The capital of Spain is',' Madrid'),
      ('capital','The capital of Portugal is',' Lisbon'),('capital','The capital of Japan is',' Tokyo'),('capital','The capital of China is',' Beijing'),
      ('capital','The capital of Russia is',' Moscow'),('capital','The capital of Canada is',' Ottawa'),('capital','The capital of Australia is',' Canberra'),
      ('capital','The capital of India is',' Delhi'),('capital','The capital of Egypt is',' Cairo'),('capital','The capital of Greece is',' Athens'),
      ('capital','The capital of Austria is',' Vienna'),('capital','The capital of Belgium is',' Brussels'),('capital','The capital of Ireland is',' Dublin'),
      ('capital','The capital of Norway is',' Oslo'),('capital','The capital of Denmark is',' Copenhagen'),('capital','The capital of Finland is',' Helsinki'),
      ('capital','The capital of Poland is',' Warsaw'),('capital','The capital of Hungary is',' Budapest'),('capital','The capital of Turkey is',' Ankara'),
      ('science','Water freezes at zero degrees',' Celsius'),('science','The planet closest to the Sun is',' Mercury'),('science','The largest planet is',' Jupiter'),
      ('science','Humans breathe in',' oxygen'),('science','Plants absorb carbon',' dioxide'),('science','The chemical symbol for gold is',' Au'),
      ('science','The center of an atom is the',' nucleus'),('science','Earth has one natural',' moon'),('science','A triangle has three',' sides'),
      ('semantic','The opposite of hot is',' cold'),('semantic','The opposite of old is',' young'),('semantic','The opposite of fast is',' slow'),
      ('semantic','The opposite of light is',' dark'),('semantic','A dog is an',' animal'),('semantic','A rose is a',' flower'),
      ('semantic','An apple is a',' fruit'),('semantic','A violin is a musical',' instrument'),('semantic','A doctor works in a',' hospital'),
      ('semantic','A teacher works in a',' school'),('semantic','Birds can',' fly'),('semantic','Fish can',' swim'),
      ('grammar','One cat, two',' cats'),('grammar','One dog, two',' dogs'),('grammar','One book, two',' books'),
      ('grammar','Past tense of walk is',' walked'),('grammar','Past tense of play is',' played'),('grammar','Past tense of jump is',' jumped'),
      ('grammar','She is a woman. He is a',' man'),('grammar','He is tall. She is',' tall'),
      ('code','In Python, a function begins with',' def'),('code','In Python, true is written',' True'),('code','In Python, false is written',' False'),
      ('code','In Python, a list starts with',' ['),('code','In Python, a dictionary starts with',' {'),
      ('common','Monday comes before',' Tuesday'),('common','January comes before',' February'),('common','The day after Friday is',' Saturday'),
      ('common','There are seven days in a',' week'),('common','There are twelve months in a',' year'),('common','A century has one hundred',' years'),
    ]
    for x in facts:add(*x)
    # Cloze language items.
    cloze=[
      ('cloze','The cat sat on the',' mat'),('cloze','He opened the door with a',' key'),('cloze','She drank a glass of',' water'),
      ('cloze','The sun rises in the',' east'),('cloze','The sun sets in the',' west'),('cloze','Snow is usually',' white'),
      ('cloze','Grass is usually',' green'),('cloze','A clear daytime sky is',' blue'),('cloze','Fire is',' hot'),
      ('cloze','Ice is',' cold'),('cloze','Birds build',' nests'),('cloze','Bees make',' honey'),('cloze','Cows produce',' milk'),
      ('cloze','A knife is used to',' cut'),('cloze','A pen is used to',' write'),('cloze','We hear with our',' ears'),('cloze','We see with our',' eyes'),
    ]
    for x in cloze:add(*x)
    return P

def probe_eval(model,tok,probes,norm_weights):
    seqs=[tok.encode(p) for _,p,_ in probes]
    h=batch_last_hidden(model,seqs,batch_size=24)
    target_ids=torch.tensor([tok.encode(t)[0] for _,_,t in probes])
    out={}
    E=model.embed
    for name,w in norm_weights.items():
        y=model.rms(h,w); logits=y@E.T
        tgt=logits[torch.arange(len(probes)),target_ids]
        rank=1+(logits>tgt[:,None]).sum(-1)
        lp=tgt-torch.logsumexp(logits,dim=-1)
        top1=(rank==1).float(); top10=(rank<=10).float()
        cats={}
        for cat in sorted(set(c for c,_,_ in probes)):
            ix=torch.tensor([i for i,(c,_,_) in enumerate(probes) if c==cat])
            cats[cat]={'n':len(ix),'top1':float(top1[ix].mean()),'top10':float(top10[ix].mean()),'mean_rank':float(rank[ix].float().mean()),'mean_logp':float(lp[ix].mean())}
        out[name]={'n':len(probes),'top1':float(top1.mean()),'top10':float(top10.mean()),'mean_rank':float(rank.float().mean()),'median_rank':float(rank.float().median()),'mean_logp':float(lp.mean()),'categories':cats,'ranks':rank.tolist()}
    return out,h,target_ids

def wiki_hidden(model,tok,max_tokens=4096,block=256):
    text=open(WIKI,encoding='utf-8').read()
    ids=tok.encode(text)[:max_tokens+1]
    hs=[]; ys=[]
    for i in range(0,len(ids)-1,block):
        seq=ids[i:min(i+block+1,len(ids))]
        if len(seq)<2:continue
        x=torch.tensor(seq[:-1]); target=torch.tensor(seq[1:])
        h=model.hidden(x)[0]
        hs.append(h.cpu()); ys.append(target)
    return torch.cat(hs),torch.cat(ys),len(ids)-1

def nll_from_hidden(model,h,y,w,chunk=512):
    total=0.; correct=0; n=0
    for i in range(0,len(y),chunk):
        hh=h[i:i+chunk]; yy=y[i:i+chunk]
        lg=model.rms(hh,w)@model.embed.T
        total+=float(torch.nn.functional.cross_entropy(lg,yy,reduction='sum'))
        correct+=int((lg.argmax(-1)==yy).sum()); n+=len(yy)
    mean=total/n
    return {'tokens':n,'nll':mean,'ppl':math.exp(mean),'next_token_top1':correct/n}

def main():
    torch.set_num_threads(max(1,min(16,os.cpu_count() or 4)))
    tok=ByteLevelBPETokenizer(TOK); model=Qwen3Raw(MODEL)
    base=model.final_norm.float(); E=model.embed.float()
    w_geo,r=aarr_weight(E,base,beta=.05,scale=1.0)
    w_comb,_=aarr_weight(E,base,beta=.05,scale=.95)
    result={'meta':{'model':MODEL,'wikitext_source':'PyTorch examples WikiText-2 test.txt','timestamp':time.time()}}
    # Geometry and layernorm correlations.
    norms={'final':base}
    for i in range(12):
        norms[f'L{i}.input']=model.w[f'model.layers.{i}.input_layernorm.weight']
        norms[f'L{i}.post_attn']=model.w[f'model.layers.{i}.post_attention_layernorm.weight']
    result['geometry']={
      'embedding_dim_rms':{'max_min':float(r.max()/r.min()),'cv':float(r.std(unbiased=False)/r.mean()),'gini':gini(r)},
      'norm_vs_embedding_rms_corr':{k:pearson(v,r) for k,v in norms.items()},
      'final_norm_cv':float(base.std(unbiased=False)/base.mean()),
      'changed_parameters':768,
    }
    # Fresh probes
    probes=make_probes(tok); result['fresh_probes_count']=len(probes)
    weights={'baseline':base,'AARR_geometry_beta0.05':w_geo,'AARR_combined_beta0.05_scale0.95':w_comb}
    pe,h_probe,y_probe=probe_eval(model,tok,probes,weights); result['fresh_probes']=pe
    # Beta sweep after frozen candidate, exploratory only.
    sweep={}
    for beta in [-.20,-.10,-.05,0,.025,.05,.075,.10,.15,.20]:
        w,_=aarr_weight(E,base,beta=beta,scale=1.0)
        yy=model.rms(h_probe,w)@E.T; tgt=yy[torch.arange(len(y_probe)),y_probe]; rank=1+(yy>tgt[:,None]).sum(-1); lp=tgt-torch.logsumexp(yy,-1)
        sweep[str(beta)]={'top1':float((rank==1).float().mean()),'top10':float((rank<=10).float().mean()),'mean_rank':float(rank.float().mean()),'mean_logp':float(lp.mean())}
    result['beta_sweep_fresh_probes_exploratory']=sweep
    # Random matched controls: shuffle correction vector and random log-space directions with same std.
    corr=(w_geo/base.clamp_min(1e-20)).log(); gen=torch.Generator().manual_seed(20260811)
    controls=[]
    for s in range(12):
        perm=torch.randperm(len(corr),generator=gen); mult=corr[perm].exp(); w=base*mult; w=w*(base.pow(2).mean().sqrt()/w.pow(2).mean().sqrt())
        lg=model.rms(h_probe,w)@E.T; tgt=lg[torch.arange(len(y_probe)),y_probe]; rank=1+(lg>tgt[:,None]).sum(-1); lp=tgt-torch.logsumexp(lg,-1)
        controls.append({'kind':'permuted','top1':float((rank==1).float().mean()),'mean_rank':float(rank.float().mean()),'mean_logp':float(lp.mean())})
    for s in range(12):
        z=torch.randn(len(corr),generator=gen); z=z/z.std(unbiased=False)*corr.std(unbiased=False); mult=z.exp(); w=base*mult; w=w*(base.pow(2).mean().sqrt()/w.pow(2).mean().sqrt())
        lg=model.rms(h_probe,w)@E.T; tgt=lg[torch.arange(len(y_probe)),y_probe]; rank=1+(lg>tgt[:,None]).sum(-1); lp=tgt-torch.logsumexp(lg,-1)
        controls.append({'kind':'random','top1':float((rank==1).float().mean()),'mean_rank':float(rank.float().mean()),'mean_logp':float(lp.mean())})
    result['matched_random_controls']=controls
    # WikiText-2 4096 token fixed subset.
    h,y,n=wiki_hidden(model,tok,max_tokens=1024,block=256)
    wiki={}
    for name,w in weights.items(): wiki[name]=nll_from_hidden(model,h,y,w)
    # Scalar calibration ablation.
    for scale in [.90,.95,1.0,1.05]: wiki[f'scalar_only_{scale}']=nll_from_hidden(model,h,y,base*scale)
    result['wikitext2_first1024']=wiki
    # Beta sweep on same WikiText subset, exploratory robustness map.
    ws={}
    for beta in [-.20,-.10,-.05,0,.025,.05,.075,.10,.15,.20]:
        w,_=aarr_weight(E,base,beta=beta,scale=1.0); ws[str(beta)]=nll_from_hidden(model,h[:256],y[:256],w)
    result['wikitext_beta_sweep_exploratory']=ws
    # Wiki random controls subset: 8 representative controls, to keep compute bounded.
    # Rank-change counts for frozen geometry.
    rb=torch.tensor(pe['baseline']['ranks']); ra=torch.tensor(pe['AARR_geometry_beta0.05']['ranks'])
    result['fresh_probe_rank_changes_geometry']={'improved':int((ra<rb).sum()),'worsened':int((ra>rb).sum()),'same':int((ra==rb).sum())}
    json.dump(result,open(OUT,'w'),indent=2)
    print(json.dumps({
      'n_probes':len(probes),
      'probe_baseline':pe['baseline'],
      'probe_aarr':pe['AARR_geometry_beta0.05'],
      'rank_changes':result['fresh_probe_rank_changes_geometry'],
      'wiki_baseline':wiki['baseline'],
      'wiki_geo':wiki['AARR_geometry_beta0.05'],
      'wiki_combined':wiki['AARR_combined_beta0.05_scale0.95'],
      'final_corr':result['geometry']['norm_vs_embedding_rms_corr']['final'],
    },indent=2))

if __name__=='__main__':main()
