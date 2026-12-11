"""Categorical V(s) on a symlog support, with scalar shaped-return bootstraps."""
import torch
from torch import nn
from torch.nn import functional as F
from rl_games.algos_torch.network_builder import A2CBuilder
from rl_games.algos_torch import models


def symlog(x):return x.sign()*torch.log1p(x.abs())
def symexp(x):return x.sign()*torch.expm1(x.abs())


class TwoHot(nn.Module):
    def __init__(self,bins=255,low=-20.,high=20.):
        super().__init__()
        self.register_buffer('support',torch.linspace(low,high,bins))

    def encode(self,returns):
        z=symlog(returns.detach().float().reshape(-1))
        z=z.clamp(self.support[0],self.support[-1])
        pos=(z-self.support[0])/(self.support[-1]-self.support[0])*(len(self.support)-1)
        lower=pos.floor().long().clamp(0,len(self.support)-1)
        upper=(lower+1).clamp(max=len(self.support)-1)
        w=(pos-lower).clamp(0,1)
        probs=torch.zeros(len(z),len(self.support),device=z.device)
        probs.scatter_add_(1,lower[:,None],(1-w)[:,None])
        probs.scatter_add_(1,upper[:,None],w[:,None])
        return probs

    def decode(self,logits):
        # Decode the expectation in transformed space, then invert symlog.
        expectation=(logits.float().softmax(-1)*self.support).sum(-1,keepdim=True)
        return symexp(expectation)

    def loss(self,logits,returns):
        return -(self.encode(returns)*logits.float().log_softmax(-1)).sum(-1,keepdim=True)


class TwoHotNetwork(A2CBuilder.Network):
    def __init__(self,params,**kwargs):
        super().__init__(params,**kwargs)
        assert self.central_value and not self.has_rnn
        self.value=nn.Linear(params['mlp']['units'][-1],255)
        nn.init.zeros_(self.value.weight);nn.init.zeros_(self.value.bias)


class TwoHotBuilder(A2CBuilder):
    def build(self,name,**kwargs):return TwoHotNetwork(self.params,**kwargs)


class TwoHotModel(models.ModelCentralValue):
    class Network(models.ModelCentralValue.Network):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.codec=TwoHot()

        def forward(self,input_dict):
            args=dict(input_dict)
            args['obs']=self.norm_obs(args['obs'])
            logits,states=self.a2c_network(args)
            # GAE and time-limit bootstrapping always receive values in the
            # same (reward_scale=.01) scalar-return units as the native agent.
            return dict(values=self.codec.decode(logits),logits=logits,rnn_states=states)
class TwoHotModel10(TwoHotModel):
    class Network(TwoHotModel.Network):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.codec=TwoHot(bins=255,low=-10.,high=10.)
