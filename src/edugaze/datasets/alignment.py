"""Explicit canvas-to-image registration, shared by natural and diagram adapters."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ContentRectangle:
    left: float
    top: float
    width: float
    height: float

    def __post_init__(self):
        values=(self.left,self.top,self.width,self.height)
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
            raise ValueError('Content rectangle must contain finite numbers')
        if self.left < 0 or self.top < 0 or self.width <= 0 or self.height <= 0:
            raise ValueError('Content rectangle origin must be nonnegative and size positive')


def align_coordinates(x, y, *, image_size, canvas_size, rectangle):
    """Map measured canvas pixels to image pixels; retain and flag outliers."""
    for size in [image_size,canvas_size]:
        if len(size)!=2 or any(type(v) is not int or v<=0 for v in size):
            raise ValueError('Image/canvas dimensions must be positive integers')
    w,h=image_size;cw,ch=canvas_size;r=rectangle
    if r.left+r.width>cw or r.top+r.height>ch:
        raise ValueError('Rendered content rectangle lies outside the declared canvas')
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if x.shape!=y.shape:
        raise ValueError('Coordinate array shapes differ')
    valid=np.isfinite(x)&np.isfinite(y)&(x>=0)&(x<cw)&(y>=0)&(y<ch)
    if (w,h)==(cw,ch) and (r.left,r.top,r.width,r.height)==(0,0,w,h):
        xi,yi=x.copy(),y.copy()
    else:
        xi=(x-r.left)*w/r.width;yi=(y-r.top)*h/r.height
    inside=valid&(xi>=0)&(xi<w)&(yi>=0)&(yi<h)
    return xi,yi,valid,inside
