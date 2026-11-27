"""Small RGB+coordinate CNN, trained from scratch, no third-party weights."""
import torch
from torch import nn
import torch.nn.functional as F

class AttentionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(5,12,5,stride=2,padding=2),nn.ReLU(),
            nn.Conv2d(12,24,3,stride=2,padding=1),nn.ReLU(),nn.Conv2d(24,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,1,1))
    def forward(self,rgb):
        b,_,h,w=rgb.shape
        y,x=torch.meshgrid(torch.linspace(-1,1,h,device=rgb.device),torch.linspace(-1,1,w,device=rgb.device),indexing='ij')
        coordinates=torch.stack([x,y]).unsqueeze(0).expand(b,-1,-1,-1)
        logits=self.encoder(torch.cat([rgb,coordinates],1))
        return F.interpolate(logits,size=(h,w),mode='bilinear',align_corners=False).flatten(1).log_softmax(1).reshape(b,h,w)
