"""Minimal offline CSD visual encoder, adapted from MIT-licensed CSD/OpenAI CLIP.

Sources: https://github.com/learn2phoenix/CSD/blob/main/CSD/model.py and
https://github.com/learn2phoenix/CSD/blob/main/models/clip/model.py
Only the visual ViT and style projection are implemented; no pretrained initialization download.
"""
from collections import OrderedDict
import argparse
import numpy as np
import torch
from torch import nn


class QuickGELU(nn.Module):
    def forward(self,x):return x*torch.sigmoid(1.702*x)


class ResidualBlock(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.attn=nn.MultiheadAttention(width,heads)
        self.ln_1=nn.LayerNorm(width)
        self.mlp=nn.Sequential(OrderedDict(c_fc=nn.Linear(width,width*4),gelu=QuickGELU(),c_proj=nn.Linear(width*4,width)))
        self.ln_2=nn.LayerNorm(width)

    def forward(self,x):
        n=self.ln_1(x);x=x+self.attn(n,n,n,need_weights=False)[0]
        return x+self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self,width,layers,heads):
        super().__init__();self.resblocks=nn.Sequential(*[ResidualBlock(width,heads) for _ in range(layers)])
    def forward(self,x):return self.resblocks(x)


class Visual(nn.Module):
    def __init__(self,width=1024,layers=24,heads=16,patch=14,resolution=224):
        super().__init__()
        self.conv1=nn.Conv2d(3,width,patch,stride=patch,bias=False)
        self.class_embedding=nn.Parameter(torch.zeros(width))
        self.positional_embedding=nn.Parameter(torch.zeros((resolution//patch)**2+1,width))
        self.ln_pre=nn.LayerNorm(width);self.transformer=Transformer(width,layers,heads);self.ln_post=nn.LayerNorm(width)
    def forward(self,x):
        x=self.conv1(x).flatten(2).transpose(1,2)
        cls=self.class_embedding.expand(x.shape[0],1,-1)
        x=self.ln_pre(torch.cat([cls,x],dim=1)+self.positional_embedding)
        x=self.transformer(x.transpose(0,1)).transpose(0,1)
        return self.ln_post(x[:,0])


class CSD(nn.Module):
    def __init__(self,width=1024,layers=24,heads=16,patch=14,resolution=224,output=768):
        super().__init__();self.backbone=Visual(width,layers,heads,patch,resolution)
        self.last_layer_style=nn.Parameter(torch.zeros(width,output))
        self.last_layer_content=nn.Parameter(torch.zeros(width,output))
    def forward(self,x):
        return nn.functional.normalize(self.backbone(x)@self.last_layer_style,dim=1)


def load_model(path,device='cuda'):
    # Official checkpoint includes inert training metadata; keep the restricted loader
    # and allow only the container/numeric types observed in its pickle metadata.
    with torch.serialization.safe_globals([argparse.Namespace,np.core.multiarray.scalar,np.dtype,
            type(np.dtype('float64')),type(np.dtype('float32'))]):
        raw=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    state=raw.get('model_state_dict',raw)
    state={k.removeprefix('module.'):v for k,v in state.items()}
    # Strict loading is intentional: no missing tensor is silently initialized.
    model=CSD();model.load_state_dict(state,strict=True)
    return model.eval().to(device)
