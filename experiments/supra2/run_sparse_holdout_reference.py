import os,math,json,torch,time
from raw_qwen3 import *
from run_extended_reference import nll_from_hidden
MODEL='/mnt/data/model(20260810-205626).safetensors'; TOK='/mnt/data/research_model/tokenizer (3)(8).json'; WIKI='/mnt/data/wikitext2_test.txt'
torch.set_num_threads(16)
tok=ByteLevelBPETokenizer(TOK); m=Qwen3Raw(MODEL); E=m.embed.float(); base=m.final_norm.float(); r=E.pow(2).mean(0).sqrt(); g=r.log().mean().exp()
# FROZEN before this holdout: top 5% dimensions, beta=.05, no global renormalization.
th=torch.quantile(r,.95); smask=r>th; sparse=base.clone(); sparse[smask]=base[smask]*(g/r[smask]).pow(.05)
full,_=aarr_weight(E,base,.05,1.0)

def make_new_probes():
 P=[]
 def add(cat,p,t):
  if len(tok.encode(t))==1:P.append((cat,p,t))
 facts=[
 ('geo','The capital of Switzerland is',' Bern'),('geo','The capital of the Netherlands is',' Amsterdam'),('geo','The capital of South Korea is',' Seoul'),
 ('geo','The capital of Thailand is',' Bangkok'),('geo','The capital of Mexico is',' Mexico'),('geo','The capital of Cuba is',' Havana'),
 ('geo','Japan is in',' Asia'),('geo','Brazil is in South',' America'),('geo','France is in',' Europe'),('geo','Egypt is in',' Africa'),
 ('sequence','March comes before',' April'),('sequence','April comes before',' May'),('sequence','June comes before',' July'),('sequence','August comes before',' September'),
 ('sequence','October comes before',' November'),('sequence','Saturday comes before',' Sunday'),('sequence','Wednesday comes before',' Thursday'),
 ('world','A lemon is usually',' yellow'),('world','Coal is usually',' black'),('world','Blood is usually',' red'),('world','Milk is usually',' white'),
 ('world','We smell with our',' nose'),('world','We taste with our',' tongue'),('world','We walk with our',' legs'),('world','We clap with our',' hands'),
 ('world','A baby cat is a',' kitten'),('world','A baby dog is a',' puppy'),('world','A male parent is a',' father'),('world','A female parent is a',' mother'),
 ('science2','H2O is',' water'),('science2','The Earth orbits the',' Sun'),('science2','The Moon orbits the',' Earth'),('science2','Sound travels through',' air'),
 ('science2','A square has four',' sides'),('science2','A pentagon has five',' sides'),('science2','A hexagon has six',' sides'),('science2','A cube is three',' dimensional'),
 ('language','The plural of child is',' children'),('language','The plural of man is',' men'),('language','The plural of woman is',' women'),('language','The past tense of talk is',' talked'),
 ('language','The past tense of look is',' looked'),('language','The opposite of up is',' down'),('language','The opposite of left is',' right'),('language','The opposite of open is',' closed'),
 ('language','The opposite of big is',' small'),('language','The opposite of happy is',' sad'),('language','The opposite of early is',' late'),
 ('tech','CPU stands for central processing',' unit'),('tech','HTML is used for web',' pages'),('tech','Python is a programming',' language'),
 ('tech','A keyboard is an input',' device'),('tech','A monitor is an output',' device'),('tech','Binary uses zero and',' one'),
 ('common2','A week has seven',' days'),('common2','A year has twelve',' months'),('common2','A minute has sixty',' seconds'),('common2','An hour has sixty',' minutes'),
 ('common2','A dozen means',' twelve'),('common2','A pair means',' two'),('common2','A bicycle has two',' wheels'),('common2','A tricycle has three',' wheels'),
 ('cloze2','He brushed his',' teeth'),('cloze2','She tied her',' shoes'),('cloze2','They went to',' sleep'),('cloze2','The phone began to',' ring'),
 ('cloze2','The audience began to',' clap'),('cloze2','He turned on the',' light'),('cloze2','She read a',' book'),('cloze2','He drove the',' car'),
 ]
 for x in facts:add(*x)
 # Word-form arithmetic distinct from symbolic training probes.
 nums=[(1,2,' three'),(2,2,' four'),(3,2,' five'),(4,2,' six'),(5,2,' seven'),(6,2,' eight'),(7,2,' nine'),
       (1,3,' four'),(2,3,' five'),(3,3,' six'),(4,3,' seven'),(5,3,' eight'),(6,3,' nine')]
 names={1:'One',2:'Two',3:'Three',4:'Four',5:'Five',6:'Six',7:'Seven'}; names2={2:'two',3:'three'}
 for a,b,t in nums:add('word_math',f'{names[a]} plus {names2[b]} equals',t)
 return P

def metrics(h,y,w):
 lg=m.rms(h,w)@E.T; tgt=lg[torch.arange(len(y)),y]; rank=1+(lg>tgt[:,None]).sum(-1); lp=tgt-torch.logsumexp(lg,-1)
 return {'n':len(y),'top1':float((rank==1).float().mean()),'top10':float((rank<=10).float().mean()),'mean_rank':float(rank.float().mean()),'median_rank':float(rank.float().median()),'mean_logp':float(lp.mean()),'ranks':rank.tolist()}
P=make_new_probes(); h=batch_last_hidden(m,[tok.encode(p) for _,p,_ in P],24); y=torch.tensor([tok.encode(t)[0] for _,_,t in P])
probe={k:metrics(h,y,w) for k,w in [('baseline',base),('AARR_full',full),('AARR_sparse95',sparse)]}
# Categories
for k,w in [('baseline',base),('AARR_sparse95',sparse)]:
 probe[k]['categories']={}
 for cat in sorted(set(c for c,_,_ in P)):
  ix=torch.tensor([i for i,(c,_,_) in enumerate(P) if c==cat]); mm=metrics(h[ix],y[ix],w); mm.pop('ranks',None); probe[k]['categories'][cat]=mm
# Paired changes
rb=torch.tensor(probe['baseline']['ranks']); rs=torch.tensor(probe['AARR_sparse95']['ranks']); changes={'improved':int((rs<rb).sum()),'worsened':int((rs>rb).sum()),'same':int((rs==rb).sum())}
# Exact two-sided-ish directional binomial tail for improvements among changed
n=changes['improved']+changes['worsened']; k=changes['improved']; p_tail=sum(math.comb(n,j) for j in range(k,n+1))/(2**n) if n else 1.0
# Disjoint WikiText character slices not seen in threshold selection.
raw_text=open(WIKI,encoding='utf-8').read()
def text_hidden(char_start,N=256,block=256):
    # encode a local region only; grow if needed
    seg=raw_text[char_start:char_start+8000]
    ids=tok.encode(seg)[:N+1]
    if len(ids)<N+1: raise RuntimeError('slice too short')
    x=torch.tensor(ids[:-1]); yy=torch.tensor(ids[1:]); hh=m.hidden(x)[0]
    return hh,yy
wiki={}
for start in [150000,500000,900000]:
    hh,yy=text_hidden(start)
    wiki[str(start)]={
      'baseline':nll_from_hidden(m,hh,yy,base),
      'AARR_full':nll_from_hidden(m,hh,yy,full),
      'AARR_sparse95':nll_from_hidden(m,hh,yy,sparse),
    }
gen={}
out={'frozen_sparse_rule':{'quantile':0.95,'beta':0.05,'global_renorm':False,'changed_parameters':int(smask.sum()),'fraction_of_model':int(smask.sum())/100684032},'new_probe_count':len(P),'new_probes':probe,'rank_changes':changes,'binomial_one_sided_p':p_tail,'wikitext_disjoint_slices':wiki,'generations':gen}
json.dump(out,open('/mnt/data/aarr_sparse_holdout_results.json','w'),indent=2)
print(json.dumps(out,indent=2))
