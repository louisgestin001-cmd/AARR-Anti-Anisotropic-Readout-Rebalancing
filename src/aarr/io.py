"""Safetensors I/O and common tensor-name auto-detection."""
from __future__ import annotations
from safetensors import safe_open
from safetensors.torch import save_file

EMBED_CANDIDATES=[
    "model.embed_tokens.weight",
    "transformer.wte.weight",
    "gpt_neox.embed_in.weight",
]
NORM_CANDIDATES=[
    "model.norm.weight",
    "transformer.ln_f.weight",
    "gpt_neox.final_layer_norm.weight",
]

def load_safetensors(path):
    with safe_open(path,framework="pt",device="cpu") as f:
        tensors={k:f.get_tensor(k) for k in f.keys()}
        metadata=f.metadata() or {}
    return tensors,metadata

def detect_key(tensors,candidates,explicit=None):
    if explicit:
        if explicit not in tensors: raise KeyError(f"tensor not found: {explicit}")
        return explicit
    for k in candidates:
        if k in tensors:return k
    raise KeyError(f"could not auto-detect tensor; tried {candidates}")

def save_patch(path,norm_key,norm_tensor,metadata=None):
    md={str(k):str(v) for k,v in (metadata or {}).items()}
    md["aarr_target_tensor"]=norm_key
    save_file({norm_key:norm_tensor.contiguous()},path,metadata=md)

def apply_patch(model_path,patch_path,output_path):
    tensors,metadata=load_safetensors(model_path)
    with safe_open(patch_path,framework="pt",device="cpu") as f:
        patch_keys=list(f.keys())
        for k in patch_keys:tensors[k]=f.get_tensor(k)
        pmeta=f.metadata() or {}
    metadata=dict(metadata); metadata["aarr_patch"]="applied"
    if pmeta.get("aarr_method"):metadata["aarr_method"]=pmeta["aarr_method"]
    save_file(tensors,output_path,metadata={str(k):str(v) for k,v in metadata.items()})
