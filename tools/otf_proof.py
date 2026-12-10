"""Proof sheet of a compiled .otf: python tools/otf_proof.py font.otf out.png"""
import sys
import numpy as np
from fontTools.ttLib import TTFont
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
sys.path.insert(0, __import__('os').path.dirname(__file__))
from fonts_sdf import MplPen

f = TTFont(sys.argv[1]); gs = f.getGlyphSet(); cm = f.getBestCmap()
lines = ['ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz', '0123456789 !"#$%&\'()*+,-./', ':;<=>?@[\\]^_`{|}~ fax Fax!']
k, lh, Wd = 0.06, 1000 * 0.06 * 1.25, 1800
fig = Figure(figsize=(Wd / 100, (len(lines) * lh + 40) / 100), dpi=100); cv = FigureCanvasAgg(fig)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, Wd); ax.set_ylim(0, len(lines) * lh + 40)
for li, s in enumerate(lines):
    x, y = 20, len(lines) * lh + 40 - (li + 1) * lh + 15
    for ch in s:
        gn = cm.get(ord(ch))
        if gn is None:
            continue
        pen = MplPen(gs, k, x, y); gs[gn].draw(pen)
        if pen.v:
            ax.add_patch(PathPatch(MPath(pen.v, pen.c), fc='k', ec='none', lw=0))
        x += f['hmtx'][gn][0] * k
fig.savefig(sys.argv[2], facecolor='w')
