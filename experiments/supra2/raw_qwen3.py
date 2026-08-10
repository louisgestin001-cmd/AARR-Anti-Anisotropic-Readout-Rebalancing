import json, math, regex as re, torch
from functools import lru_cache
from safetensors import safe_open

# Minimal GPT-2/ByteLevel BPE tokenizer compatible with the supplied tokenizer.json.
def bytes_to_unicode():
    bs = list(range(ord('!'), ord('~')+1)) + list(range(ord('¡'), ord('¬')+1)) + list(range(ord('®'), ord('ÿ')+1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256+n); n += 1
    return dict(zip(bs, map(chr, cs)))

class ByteLevelBPETokenizer:
    def __init__(self, tokenizer_json):
        d=json.load(open(tokenizer_json,encoding='utf-8'))
        self.vocab=d['model']['vocab']; self.id_to_token={v:k for k,v in self.vocab.items()}
        self.bpe_ranks={tuple(m):i for i,m in enumerate(d['model']['merges'])}
        self.byte_encoder=bytes_to_unicode(); self.byte_decoder={v:k for k,v in self.byte_encoder.items()}
        self.special={x['content']:x['id'] for x in d.get('added_tokens',[]) if x.get('special')}
        # ByteLevel default GPT-2 regex; digit branch made individual to match preceding Digits(individual_digits=True).
        self.pat=re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")
    @lru_cache(maxsize=100000)
    def bpe(self, token):
        word=tuple(token)
        if len(word)<2: return word
        while True:
            pairs=set(zip(word,word[1:]))
            best=min(pairs,key=lambda p:self.bpe_ranks.get(p,10**18))
            if best not in self.bpe_ranks: break
            first,second=best; new=[]; i=0
            while i<len(word):
                try:j=word.index(first,i)
                except ValueError:
                    new.extend(word[i:]); break
                new.extend(word[i:j]); i=j
                if i<len(word)-1 and word[i]==first and word[i+1]==second:
                    new.append(first+second); i+=2
                else:
                    new.append(word[i]); i+=1
            word=tuple(new)
            if len(word)==1: break
        return word
    def encode(self,text,add_special_tokens=False):
        # Explicitly recognize special tokens so chat template works.
        if self.special:
            sp_pat='('+'|'.join(re.escape(s) for s in sorted(self.special,key=len,reverse=True))+')'
            chunks=re.split(sp_pat,text)
        else: chunks=[text]
        ids=[]
        for chunk in chunks:
            if not chunk: continue
            if chunk in self.special:
                ids.append(self.special[chunk]); continue
            for tok in self.pat.findall(chunk):
                bt=''.join(self.byte_encoder[b] for b in tok.encode('utf-8'))
                for piece in self.bpe(bt):
                    ids.append(self.vocab.get(piece,self.vocab.get('<unk>',3)))
        return ids
    def decode(self,ids,skip_special_tokens=True):
        toks=[]
        for i in ids:
            t=self.id_to_token[int(i)]
            if skip_special_tokens and t in self.special: continue
            toks.append(t)
        s=''.join(toks)
        out=bytearray()
        for c in s:
            if c in self.byte_decoder: out.append(self.byte_decoder[c])
            else: out.extend(c.encode('utf-8','replace'))
        return out.decode('utf-8','replace')

class Qwen3Raw:
    def __init__(self, model_path, eps=1e-6, theta=10000.0):
        with safe_open(model_path,framework='pt',device='cpu') as f:
            self.w={k:f.get_tensor(k) for k in f.keys()}
        self.n_layers=12; self.hidden_size=768; self.n_heads=12; self.n_kv=4; self.head_dim=64
        self.eps=eps; self.theta=theta
        self.embed=self.w['model.embed_tokens.weight']
        self.final_norm=self.w['model.norm.weight']
    def rms(self,x,w):
        return x*torch.rsqrt(x.float().pow(2).mean(-1,keepdim=True)+self.eps).to(x.dtype)*w
    def rope(self,q,k,positions):
        # Hugging Face Llama/Qwen rotary convention: frequencies are duplicated
        # across the two halves, then rotate_half([-x2, x1]).
        inv=1.0/(self.theta**(torch.arange(0,self.head_dim,2,dtype=torch.float32)/self.head_dim))
        freqs=torch.outer(positions.float(),inv)
        emb=torch.cat((freqs,freqs),dim=-1)
        cos=emb.cos()[None,None,:,:]; sin=emb.sin()[None,None,:,:]
        def rot(x):
            x1=x[...,:self.head_dim//2]; x2=x[...,self.head_dim//2:]
            return x*cos + torch.cat((-x2,x1),dim=-1)*sin
        return rot(q),rot(k)
    @torch.inference_mode()
    def hidden(self,input_ids,attention_mask=None,return_layers=False):
        if input_ids.ndim==1: input_ids=input_ids[None,:]
        B,L=input_ids.shape
        if attention_mask is None: attention_mask=torch.ones((B,L),dtype=torch.bool)
        x=self.embed[input_ids]
        layers=[x.clone()] if return_layers else None
        pos=torch.arange(L)
        causal=torch.triu(torch.ones(L,L,dtype=torch.bool),diagonal=1)
        # True positions are masked out
        mask=causal[None,None,:,:] | (~attention_mask[:,None,None,:])
        for li in range(self.n_layers):
            p=f'model.layers.{li}.'
            h=self.rms(x,self.w[p+'input_layernorm.weight'])
            q=torch.nn.functional.linear(h,self.w[p+'self_attn.q_proj.weight']).view(B,L,self.n_heads,self.head_dim)
            k=torch.nn.functional.linear(h,self.w[p+'self_attn.k_proj.weight']).view(B,L,self.n_kv,self.head_dim)
            v=torch.nn.functional.linear(h,self.w[p+'self_attn.v_proj.weight']).view(B,L,self.n_kv,self.head_dim)
            q=self.rms(q,self.w[p+'self_attn.q_norm.weight']).transpose(1,2)
            k=self.rms(k,self.w[p+'self_attn.k_norm.weight']).transpose(1,2)
            v=v.transpose(1,2)
            q,k=self.rope(q,k,pos)
            rep=self.n_heads//self.n_kv
            k=k.repeat_interleave(rep,dim=1); v=v.repeat_interleave(rep,dim=1)
            scores=torch.matmul(q,k.transpose(-2,-1))/math.sqrt(self.head_dim)
            scores=scores.masked_fill(mask,float('-inf'))
            a=torch.softmax(scores.float(),dim=-1).to(q.dtype)
            o=torch.matmul(a,v).transpose(1,2).contiguous().view(B,L,self.hidden_size)
            x=x+torch.nn.functional.linear(o,self.w[p+'self_attn.o_proj.weight'])
            h=self.rms(x,self.w[p+'post_attention_layernorm.weight'])
            gate=torch.nn.functional.linear(h,self.w[p+'mlp.gate_proj.weight'])
            up=torch.nn.functional.linear(h,self.w[p+'mlp.up_proj.weight'])
            mlp=torch.nn.functional.silu(gate)*up
            x=x+torch.nn.functional.linear(mlp,self.w[p+'mlp.down_proj.weight'])
            if return_layers: layers.append(x.clone())
        return (x,layers) if return_layers else x
    def logits_from_hidden(self,h,norm_weight=None):
        if norm_weight is None: norm_weight=self.final_norm
        y=self.rms(h,norm_weight)
        return torch.matmul(y,self.embed.T)
    @torch.inference_mode()
    def logits(self,input_ids,attention_mask=None,norm_weight=None):
        return self.logits_from_hidden(self.hidden(input_ids,attention_mask),norm_weight)

def aarr_weight(embed, norm, beta=0.05, scale=0.95, preserve_rms=True, eps=1e-12):
    r=embed.float().pow(2).mean(0).sqrt().clamp_min(eps)
    g=r.log().mean().exp()
    w=norm.float()*(g/r).pow(beta)
    if preserve_rms:
        w=w*(norm.float().pow(2).mean().sqrt()/w.pow(2).mean().sqrt())
    return w*scale, r

def batch_last_hidden(model, seqs, batch_size=16):
    outs=[]
    for s0 in range(0,len(seqs),batch_size):
        chunk=seqs[s0:s0+batch_size]; lens=[len(x) for x in chunk]; L=max(lens)
        ids=torch.ones((len(chunk),L),dtype=torch.long); mask=torch.zeros((len(chunk),L),dtype=torch.bool)
        for i,s in enumerate(chunk): ids[i,:len(s)]=torch.tensor(s); mask[i,:len(s)]=1
        h=model.hidden(ids,mask)
        outs.extend(h[i,l-1].cpu() for i,l in enumerate(lens))
    return torch.stack(outs)
