from __future__ import annotations
import argparse,json
from .core import profile_geometry,make_aarr_weight
from .io import load_safetensors,detect_key,save_patch,apply_patch,EMBED_CANDIDATES,NORM_CANDIDATES

def main(argv=None):
    ap=argparse.ArgumentParser(prog="aarr",description="Anti-Anisotropic Readout Rebalancing")
    sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("analyze",help="profile embedding/readout anisotropy")
    p.add_argument("model"); p.add_argument("--embedding-key"); p.add_argument("--norm-key"); p.add_argument("--quantile",type=float,default=.95); p.add_argument("--json")
    p=sub.add_parser("patch",help="create a final-norm AARR patch")
    p.add_argument("model"); p.add_argument("output"); p.add_argument("--embedding-key"); p.add_argument("--norm-key"); p.add_argument("--mode",choices=["full","sparse-high"],default="sparse-high"); p.add_argument("--beta",type=float,default=.05); p.add_argument("--quantile",type=float,default=.95); p.add_argument("--scale",type=float,default=1.0); p.add_argument("--preserve-rms",action="store_true"); p.add_argument("--manifest")
    p=sub.add_parser("apply",help="apply a safetensors patch")
    p.add_argument("model"); p.add_argument("patch"); p.add_argument("output")
    a=ap.parse_args(argv)
    if a.cmd=="apply":
        apply_patch(a.model,a.patch,a.output); print(a.output); return
    tensors,_=load_safetensors(a.model)
    ek=detect_key(tensors,EMBED_CANDIDATES,a.embedding_key); nk=detect_key(tensors,NORM_CANDIDATES,a.norm_key)
    prof=profile_geometry(tensors[ek],tensors[nk],a.quantile)
    if a.cmd=="analyze":
        d={"embedding_key":ek,"norm_key":nk,**prof.to_dict()}; txt=json.dumps(d,indent=2); print(txt)
        if a.json:open(a.json,"w").write(txt+"\n")
        return
    w,mask,r=make_aarr_weight(tensors[ek],tensors[nk],beta=a.beta,mode=a.mode,quantile=a.quantile,scale=a.scale,preserve_rms=a.preserve_rms)
    md={"aarr_method":"AARR","aarr_mode":a.mode,"aarr_beta":a.beta,"aarr_quantile":a.quantile,"aarr_scale":a.scale,"aarr_preserve_rms":a.preserve_rms,"embedding_key":ek,"changed_coordinates":int(mask.sum())}
    save_patch(a.output,nk,w,md)
    manifest={**md,"norm_key":nk,"profile":prof.to_dict(),"changed_indices":mask.nonzero(as_tuple=False).flatten().tolist()}
    print(json.dumps(manifest,indent=2))
    if a.manifest:json.dump(manifest,open(a.manifest,"w"),indent=2)

if __name__ == "__main__":
    main()
