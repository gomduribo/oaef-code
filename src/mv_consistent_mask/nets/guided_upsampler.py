# coding=utf-8
"""RGB-guided upsampling of the mask head's logits.

The mask head emits one logit per 16x16 patch ([S/16, S/16]) and bilinear x16
stretches it to the image, so inside a patch the boundary can only be a smooth
blend: it cannot follow the object's actual outline. The view encoder cannot
help -- it is a ViT with 16-pixel patches, so every layer is at S/16 as well --
and the only finer signal is the image itself.

This module keeps the bilinear result and adds a learned correction computed
from it and from a shallow encoding of the RGB at S/4:

    guide = rgb_enc(rgb)                                    [V, ch, S/4, S/4]
    up    = bilinear_x16(head(F))                           [V, 1, S, S]
    out   = up + refine([sigmoid(up), up4(guide)])          [V, 1, S, S]

The last layer of refine starts at zero, so at step 0 the model is exactly the
bilinear one. sigmoid(up) rather than up goes in, because logit magnitudes vary
widely between objects and runs while the boundary is wherever p crosses 0.5.
The guide is computed once per view and shared by every object's mask.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GuidedUpsampler(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.ch = ch
        self.rgb_enc = nn.Sequential(
            nn.Conv2d(3, ch // 2, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch // 2, ch, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.refine = nn.Sequential(
            nn.Conv2d(ch + 1, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 1, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def encode(self, rgb):
        """rgb [V,3,S,S] (the normalised view images) -> guide [V,ch,S/4,S/4]."""
        return self.rgb_enc(rgb)

    def forward(self, up, guide):
        """up [V,1,S,S] bilinear-upsampled logits, guide from encode() -> [V,1,S,S]."""
        g = F.interpolate(guide, size=up.shape[-2:], mode='bilinear', align_corners=False)
        return up + self.refine(torch.cat([torch.sigmoid(up), g.to(up.dtype)], 1))


if __name__ == '__main__':
    torch.manual_seed(0)
    m = GuidedUpsampler(32)
    rgb = torch.randn(2, 3, 64, 64)
    up = torch.randn(2, 1, 64, 64, requires_grad=True)
    out = m(up, m.encode(rgb))
    print('out', tuple(out.shape), '| identity at init:', torch.equal(out, up))
    out.square().mean().backward()
    print('grad reaches rgb_enc:', m.rgb_enc[0].weight.grad is not None,
          '| last layer:', m.refine[-1].weight.grad.abs().sum().item() > 0)
    print(f'params: {sum(p.numel() for p in m.parameters()) / 1e3:.1f}K')
