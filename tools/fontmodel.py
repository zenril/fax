"""The font-space decoder: (2D point, glyph) -> signed-distance cell + spacing.

trunk:  z -> Fourier features -> fc1 -> fc2            (once per point)
glyph:  a = silu(fa([trunk, emb[g]]))                  (per glyph)
        met = met(a)                                   (left/right edge of the advance)
        h = silu(fb(a)); x = silu(fc3(h) + gmap[g])    (C0 x 7 x 6 feature map)
        four 4x4 stride-2 transposed convs -> tanh     (1 x 112 x 96)

Everything after the trunk is shared by all glyphs: a glyph costs one
embedding row and one small bias map, so the character set can grow
without the model growing much.
"""
import torch, torch.nn as nn, torch.nn.functional as F

NG = 95                 # 94 printable glyphs + space (metrics only)
NS = 94                 # glyphs with shapes
C0, C1, C2, C3 = 256, 256, 128, 64
NF, FS = 48, 3.0
E, HZ, HA = 64, 512, 768
BH, BW = 7, 6


class Dec(nn.Module):
    def __init__(s):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        s.register_buffer('B', torch.randn(2, NF, generator=g) * FS)
        s.fc1 = nn.Linear(2 + 2 * NF, HZ)
        s.fc2 = nn.Linear(HZ, HZ)
        s.emb = nn.Embedding(NG, E)
        s.fa = nn.Linear(HZ + E, HA)
        s.met = nn.Linear(HA, 2)
        s.fb = nn.Linear(HA, HA)
        s.fc3 = nn.Linear(HA, C0 * BH * BW)
        s.gmap = nn.Parameter(torch.zeros(NG, C0, BH, BW))
        s.c1 = nn.ConvTranspose2d(C0, C1, 4, 2, 1)
        s.c2 = nn.ConvTranspose2d(C1, C2, 4, 2, 1)
        s.c3 = nn.ConvTranspose2d(C2, C3, 4, 2, 1)
        s.c4 = nn.ConvTranspose2d(C3, 1, 4, 2, 1)

    def trunk(s, z):
        p = z @ s.B
        h = torch.cat([z, torch.sin(p), torch.cos(p)], 1)
        return F.silu(s.fc2(F.silu(s.fc1(h))))

    def head(s, hz, g):
        a = F.silu(s.fa(torch.cat([hz, s.emb(g)], 1)))
        return a, s.met(a)

    def shape(s, a, g):
        h = F.silu(s.fb(a))
        x = F.silu(s.fc3(h).view(-1, C0, BH, BW) + s.gmap[g])
        x = F.silu(s.c1(x))
        x = F.silu(s.c2(x))
        x = F.silu(s.c3(x))
        return torch.tanh(s.c4(x))[:, 0]

    def forward(s, z, g):
        a, m = s.head(s.trunk(z), g)
        return s.shape(a, g), m
