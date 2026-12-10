"""PyTorch port of the official SimbaV2 hyperspherical layers.

Adapted from DAVIAN-Robotics/SimbaV2, commit 86899c277cdc697b2b02d827243de1ea93f20a1d,
scale_rl/agents/simbaV2/{simbaV2_layer,simbaV2_network,simbaV2_update}.py.
Original source is Apache-2.0; see reference/SimbaV2_LICENSE and provenance.md.
SAC distributional heads are replaced by native SAPG-compatible scalar/Gaussian heads.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from rl_games.algos_torch.network_builder import A2CBuilder


def unit(x):
    # Normalize in FP32 under actor autocast, including near-zero activations.
    return F.normalize(x.float(),p=2,dim=-1,eps=1e-8)


class HyperDense(nn.Linear):
    def __init__(self,inp,out):
        super().__init__(inp,out,bias=False)
        nn.init.orthogonal_(self.weight)
        with torch.no_grad():self.weight.copy_(unit(self.weight))


class Scaler(nn.Module):
    def __init__(self,dim,init,scale):
        super().__init__()
        self.weight=nn.Parameter(torch.full((dim,),float(scale)))
        self.multiplier=init/scale

    def forward(self,x):return x*self.weight*self.multiplier


class HyperEmbedder(nn.Module):
    def __init__(self,inp,width):
        super().__init__()
        self.projection=HyperDense(inp+1,width)
        s=math.sqrt(2/width)
        self.scaler=Scaler(width,s,s)

    def forward(self,x):
        # Appending c_shift=3 retains input magnitude information after normalization.
        x=torch.cat([x,x.new_full((*x.shape[:-1],1),3.)],-1)
        return unit(self.scaler(self.projection(unit(x))))


class HyperLERPBlock(nn.Module):
    def __init__(self,width,blocks):
        super().__init__()
        self.w1=HyperDense(width,4*width)
        s=math.sqrt(2/width)/2
        self.scaler=Scaler(4*width,s,s)
        self.w2=HyperDense(4*width,width)
        self.alpha=Scaler(width,1/(blocks+1),1/math.sqrt(width))

    def forward(self,x):
        y=self.w1(x)
        y=F.relu(self.scaler(y))+1e-8
        y=unit(self.w2(y))
        return unit(x+self.alpha(y-x))


class Backbone(nn.Sequential):
    def __init__(self,inp,width,blocks):
        super().__init__(HyperEmbedder(inp,width),*[HyperLERPBlock(width,blocks) for _ in range(blocks)])


class HyperPredictor(nn.Module):
    def __init__(self,width,out):
        super().__init__()
        self.w1=HyperDense(width,width)
        self.scaler=Scaler(width,1.,1.)
        self.w2=HyperDense(width,out)
        self.bias=nn.Parameter(torch.zeros(out))

    def forward(self,x):return self.w2(self.scaler(self.w1(x)))+self.bias


@torch.no_grad()
def project_weights(model):
    # Official JAX kernel axis=0 corresponds to output rows in nn.Linear.
    for m in model.modules():
        if isinstance(m,HyperDense):m.weight.copy_(unit(m.weight))


class SimbaNetwork(A2CBuilder.Network):
    def __init__(self,params,**kwargs):
        shape=kwargs['input_shape']
        super().__init__(params,**kwargs)
        assert not self.has_rnn and not self.separate and not self.has_cnn
        inp=self.pid_idx+self.extra_params.shape[1] if self.net_type=='extra_param' else shape[0]
        # Official default widths/block counts; do not claim parameter matching.
        width,blocks=(512,2) if self.central_value else (128,1)
        self.actor_mlp=Backbone(inp,width,blocks)
        self.value=HyperPredictor(width,self.value_size)
        if not self.central_value:self.mu=HyperPredictor(width,kwargs['actions_num'])
        project_weights(self)


class SimbaBuilder(A2CBuilder):
    def build(self,name,**kwargs):return SimbaNetwork(self.params,**kwargs)
