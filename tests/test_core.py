import torch
from aarr.core import embedding_dimension_rms,profile_geometry,make_aarr_weight

def test_rms_shape():
    E=torch.tensor([[1.,2.],[3.,4.]])
    r=embedding_dimension_rms(E)
    assert r.shape==(2,)
    assert torch.all(r>0)

def test_sparse_changes_only_tail_without_global_rescale():
    torch.manual_seed(0)
    E=torch.randn(100,20)
    E[:,0]*=10
    w=torch.ones(20)
    out,mask,_=make_aarr_weight(E,w,beta=.05,mode='sparse-high',quantile=.95,preserve_rms=False)
    assert int(mask.sum())==1
    assert torch.equal(out[~mask],w[~mask])
    assert out[mask].item()<w[mask].item()

def test_full_beta_zero_identity():
    E=torch.randn(50,8); w=torch.randn(8)
    out,_,_=make_aarr_weight(E,w,beta=0,mode='full')
    assert torch.allclose(out,w)
