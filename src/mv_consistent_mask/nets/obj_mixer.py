# coding=utf-8
"""Cross-object decoder: let the objects' features see each other before the head.

In forward_multiobj every object's fused features go through the mask head on
their own, and the M objects meet only in the per-pixel softmax at the end. Two
look-alike objects (DexYCB's coffee can and tuna can, both blue cylinders) then
get logits that differ by noise, and the label flips pixel by pixel across both
objects. This layer sits between the fused features and the head:

    F [V, M, C, h, w]  --proj C->d-->  tokens, one per (pixel, object) + a learned
                                       background token per pixel
    block x n:  self-attention over the object axis at each pixel
                (+ the background token) -- "which of us is this pixel"
                depthwise 3x3 over space, per object -- neighbours of the same
                object agree, which is what the speckle lacks
                MLP
    --proj d->C (zero-init)-->  delta;  F + delta goes to the head

The output projection starts at zero, so step 0 is the model it was put into.
It is permutation-equivariant over objects and takes any M. Unlike the dropped
object-token path it keeps the dense per-pixel features and only mixes them
across objects.
"""
import torch
import torch.nn as nn


class _Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.ln3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, V, h, w):
        """x [V*h*w, T, d] (T = objects + background)."""
        y = self.ln1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        T, d = x.shape[1], x.shape[2]
        y = self.ln2(x).view(V, h, w, T, d).permute(0, 3, 4, 1, 2).reshape(V * T, d, h, w)
        y = self.dw(y).view(V, T, d, h, w).permute(0, 3, 4, 1, 2).reshape(V * h * w, T, d)
        x = x + y
        return x + self.mlp(self.ln3(x))


class ObjMixer(nn.Module):
    def __init__(self, in_dim, dim=256, n_blocks=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(in_dim, dim)
        self.bg = nn.Parameter(torch.randn(dim) * 0.02)
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(n_blocks))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, in_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, F):
        """F [V, M, C, h, w] -> delta of the same shape."""
        V, M, C, h, w = F.shape
        x = self.inp(F.permute(0, 3, 4, 1, 2).reshape(V * h * w, M, C))      # [N,M,d]
        x = torch.cat([x, self.bg.view(1, 1, -1).expand(x.shape[0], 1, -1)], 1)
        for blk in self.blocks:
            x = blk(x, V, h, w)
        d = self.out(self.norm(x[:, :M]))                                     # [N,M,C]
        return d.view(V, h, w, M, C).permute(0, 3, 4, 1, 2)


if __name__ == '__main__':
    torch.manual_seed(0)
    m = ObjMixer(64, dim=32, n_blocks=2, heads=4)
    F = torch.randn(3, 4, 64, 8, 8)
    print('zero at init:', m(F).abs().max().item() == 0.0)
    nn.init.normal_(m.out.weight, std=0.1)
    perm = torch.tensor([2, 0, 3, 1])
    print('equivariant over objects:',
          torch.allclose(m(F)[:, perm], m(F[:, perm]), atol=1e-5))
    print('any M:', tuple(m(torch.randn(2, 6, 64, 8, 8)).shape))
