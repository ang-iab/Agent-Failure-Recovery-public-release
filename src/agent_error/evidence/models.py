"""Small role-separated evidence attention and optional gated history correction."""
from __future__ import annotations
import math
import torch
from torch import nn

class EvidenceModel(nn.Module):
    def __init__(self,variant='Wg',hidden=64,dropout=.2):
        super().__init__();self.variant=variant;self.hidden=hidden
        self.query=nn.Sequential(nn.Linear(1536,hidden),nn.LayerNorm(hidden),nn.ReLU())
        self.chunk=nn.Sequential(nn.Linear(768,hidden),nn.LayerNorm(hidden),nn.ReLU())
        self.role=nn.Embedding(3,hidden)
        self.current_head=nn.Sequential(nn.Linear(2*hidden+3,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,3))
        if variant in ['Wh','Wg']:
            self.age_change=nn.Linear(2,hidden,bias=False)
            self.history_query=nn.Linear(2*hidden,hidden)
            self.null=nn.Parameter(torch.zeros(hidden))
            self.correction=nn.Sequential(nn.Linear(3*hidden,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,3))
            if variant=='Wg':self.gate=nn.Linear(3*hidden,1)

    @staticmethod
    def attend(query,values,mask):
        logits=(query[:,None]*values).sum(-1)/math.sqrt(query.shape[-1])
        # Null/zero slot for all-empty rows; masked values contribute exactly zero.
        safe=mask.clone();empty=~safe.any(1);safe[empty,0]=True
        weights=logits.masked_fill(~safe,-1e4).softmax(-1)*mask
        summary=(weights[:,:,None]*values).sum(1)
        return summary,weights

    def forward(self,qa,chunks,roles,mask,ages,changes,presence):
        q=self.query(qa);v=self.chunk(chunks)+self.role(roles)
        cur=v[:,:24];cm=mask[:,:24]
        if self.variant=='W0':
            cw=cm/cm.sum(1,keepdim=True).clamp(min=1);e=(cw[:,:,None]*cur).sum(1)
        else:e,cw=self.attend(q,cur,cm)
        features=torch.cat([q,e],-1);zc=self.current_head(torch.cat([features,presence],-1))
        gate=torch.zeros(len(q),device=q.device);hw=torch.zeros((len(q),8),device=q.device)
        if self.variant in ['Wh','Wg']:
            hm=mask[:,24:];nonempty=hm.any(1)
            h=v[:,24:]+self.age_change(torch.stack([ages[:,24:].log1p(),changes[:,24:]],-1))
            h=torch.cat([self.null[None,None].expand(len(q),1,-1),h],1)
            hmask=torch.cat([torch.ones(len(q),1,dtype=torch.bool,device=q.device),hm],1)
            summary,hw=self.attend(self.history_query(features),h,hmask)
            total=torch.cat([features,summary],-1)
            gate=self.gate(total).sigmoid().squeeze(-1) if self.variant=='Wg' else torch.ones(len(q),device=q.device)
            gate=gate*nonempty
            logits=zc+gate[:,None]*self.correction(total)
        else:logits=zc
        return logits,{'gate':gate,'current_weights':cw,'history_weights':hw,'current_logits':zc}
