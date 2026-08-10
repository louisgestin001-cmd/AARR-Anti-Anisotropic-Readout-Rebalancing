"""Core AARR geometry utilities."""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict
import torch

@dataclass
class GeometryProfile:
    hidden_size: int
    max_min_rms: float
    rms_cv: float
    top_fraction: float
    top_energy_fraction: float
    threshold: float
    geometric_mean: float
    corr_embedding_rms_final_norm: float

    def to_dict(self):
        return asdict(self)

def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a=a.float(); b=b.float(); a=a-a.mean(); b=b-b.mean()
    return float((a*b).mean()/(a.std(unbiased=False)*b.std(unbiased=False)+1e-12))

def embedding_dimension_rms(embedding: torch.Tensor) -> torch.Tensor:
    if embedding.ndim != 2:
        raise ValueError("embedding must have shape [vocab, hidden]")
    return embedding.float().pow(2).mean(dim=0).sqrt()

def profile_geometry(embedding: torch.Tensor, final_norm: torch.Tensor, quantile: float=0.95) -> GeometryProfile:
    r=embedding_dimension_rms(embedding)
    if final_norm.numel() != r.numel():
        raise ValueError("final norm size must match embedding hidden size")
    threshold=torch.quantile(r,quantile)
    mask=r>threshold
    energy=embedding.float().pow(2).sum(dim=0)
    return GeometryProfile(
        hidden_size=r.numel(),
        max_min_rms=float(r.max()/r.min().clamp_min(1e-12)),
        rms_cv=float(r.std(unbiased=False)/r.mean()),
        top_fraction=float(mask.float().mean()),
        top_energy_fraction=float(energy[mask].sum()/energy.sum()),
        threshold=float(threshold),
        geometric_mean=float(r.clamp_min(1e-12).log().mean().exp()),
        corr_embedding_rms_final_norm=_pearson(r,final_norm),
    )

def make_aarr_weight(
    embedding: torch.Tensor,
    final_norm: torch.Tensor,
    *,
    beta: float=0.05,
    mode: str="sparse-high",
    quantile: float=0.95,
    scale: float=1.0,
    preserve_rms: bool=False,
):
    """Return edited final-norm weights, changed mask, and per-dimension RMS.

    mode='full' applies the power-law compensation to every dimension.
    mode='sparse-high' applies it only above the requested embedding-energy quantile.
    """
    r=embedding_dimension_rms(embedding).clamp_min(1e-12)
    g=r.log().mean().exp()
    mult=(g/r).pow(beta)
    if mode == "full":
        mask=torch.ones_like(r,dtype=torch.bool)
    elif mode == "sparse-high":
        threshold=torch.quantile(r,quantile)
        mask=r>threshold
        mult=torch.where(mask,mult,torch.ones_like(mult))
    else:
        raise ValueError("mode must be 'full' or 'sparse-high'")
    out=final_norm.float()*mult
    if preserve_rms:
        old=final_norm.float().pow(2).mean().sqrt()
        new=out.pow(2).mean().sqrt().clamp_min(1e-12)
        out=out*(old/new)
    out=out*scale
    return out.to(final_norm.dtype),mask,r
