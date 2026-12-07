"""Small CPU checks of both tasks, federated methods, limits and accounting."""
from types import SimpleNamespace
from contextlib import nullcontext
import copy
import numpy as np
import torch
from transformers import RobertaConfig, RobertaForMaskedLM
from federated import FederatedModel, METHODS
from workloads import eval_ranges
from models import AdaptiveLM, PromptClassifier


class Toy:
    def __init__(self,task): self.task=task

    def batches(self,c,r):
        gen=torch.Generator().manual_seed(100*r+c)
        for _ in range(2):
            ids=torch.randint(4,78,(2,9),generator=gen)
            if self.task=="sst2":
                yield dict(input_ids=ids,attention_mask=torch.ones_like(ids),mask_pos=torch.tensor([4,4]),
                           labels=torch.tensor([0,1]))
            else:
                yield dict(input_ids=ids,labels=ids.roll(-1,1))


def build(a):
    torch.manual_seed(a.seed)
    if a.task=="wiki": return AdaptiveLM(80,dim=32,heads=4,layers=1,cutoffs=(16,48),length=12)
    c=RobertaConfig(vocab_size=80,hidden_size=32,intermediate_size=64,num_attention_heads=4,num_hidden_layers=1,
                    max_position_embeddings=64)
    return PromptClassifier(RobertaForMaskedLM(c),[8,12])


def main():
    torch.set_num_threads(1)
    for task in ("sst2","wiki"):
        data=Toy(task)
        args=SimpleNamespace(task=task,seed=42,clients=2,local_steps=2,rank=8,precision="fp32",
                             client_momentum=.8,server_momentum=.8,clip=1.)
        for m in METHODS:
            a=copy.copy(args);a.method=m
            trainer=FederatedModel(a,torch.device("cpu"),build)
            for t in range(2):
                loss,sent=trainer.round(data,t,.002)
                assert np.isfinite(loss) and sent==2*trainer.uplink
            if m!="FedAvg-M": assert trainer.uplink<trainer.full_bytes
        def full(method):
            a=copy.copy(args);a.rank=100;a.method=method;a.client_momentum=0.
            f=FederatedModel(a,torch.device("cpu"),build)
            for t in range(2):f.round(data,t,.002)
            return f
        dense,projected=full("FedAvg-M"),full("FedSLoP")
        for x,y in zip(dense.model.parameters(),projected.model.parameters()):
            torch.testing.assert_close(x,y,rtol=1e-5,atol=5e-7)
    edges=np.array([0,1,100,513,2300,2677])
    ranges=list(eval_ranges(edges))
    assert ranges[0][0]==0 and ranges[-1][1]==edges[-1]
    assert all(0<b-a<=512 for a,b in ranges)
    assert all(b==c for (_,b),(c,_) in zip(ranges,ranges[1:]))
    # A full projected upload reconstructs the dense increment; tied adaptive
    # loss agrees with the explicit normalized leaf probabilities on a tiny tree.
    m=AdaptiveLM(80,32,4,1,(16,48),12).eval()
    ids=torch.tensor([[4,19,66,7,17]])
    captured=[]
    hook=m.adaptive_dropout.register_forward_pre_hook(lambda module,args: captured.append(args[0]))
    with torch.no_grad():
        out=m(ids,ids)
        h=captured[0]
        head=torch.cat([h@m.emb[0].weight.T,m.clusters(h)],-1).softmax(-1)
        tails=[(h@m.proj[i].weight@m.emb[i].weight.T).softmax(-1)*head[:,15+i:16+i] for i in (1,2)]
        prob=torch.cat([head[:,:16],*tails],-1)
        torch.testing.assert_close(prob.sum(-1),torch.ones(5))
        torch.testing.assert_close(out.loss,-prob[torch.arange(5),ids.flatten()].log().mean())
    hook.remove()
    print("PASS: both tasks, four federated methods, full-rank limit, adaptive word loss, payloads and evaluation coverage.")


if __name__=="__main__":
    main()
