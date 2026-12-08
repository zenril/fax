"""Render f, a, x from every font into signed-distance cells.

Each glyph is scaled so the font's x-height is U output pixels, its baseline
sits at a fixed row and it is centred on its ink box. Output: tools/fontdata.npz
with sdf (N,3,H,W) in [-1,1] (positive inside ink), metrics (N,3,2) giving the
advance's left and right edge relative to the ink centre, in x-heights, and
tools/fontdata.json with the names.
"""
import glob, json, os, sys
import numpy as np
from PIL import ImageFont
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from scipy.ndimage import distance_transform_edt
from fontTools.ttLib import TTFont, TTCollection
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
H, W = 96, 64           # output cell
U = 30.0                # output px per x-height
TOP = 2.3               # x-heights above the baseline at the top row
SS = 4                  # supersampling
CLAMP = 8.0             # sdf clamp in output px
LET = 'fax'


def has_glyphs(path, index=0):
    try:
        if path.lower().endswith('.ttc'):
            f = TTCollection(path, lazy=True).fonts[index]
        else:
            f = TTFont(path, lazy=True, fontNumber=index)
        cm = f.getBestCmap() or {}
        ok = all(ord(c) in cm for c in LET)
        return ok
    except Exception:
        return False


class MplPen(BasePen):
    def __init__(self, gs, k, ox, oy):
        super().__init__(gs)
        self.v, self.c, self.k, self.ox, self.oy = [], [], k, ox, oy

    def P(self, p):
        return (self.ox + p[0] * self.k, self.oy + p[1] * self.k)

    def _moveTo(self, p):
        self.v.append(self.P(p)); self.c.append(MPath.MOVETO)

    def _lineTo(self, p):
        self.v.append(self.P(p)); self.c.append(MPath.LINETO)

    def _qCurveToOne(self, p1, p2):
        self.v += [self.P(p1), self.P(p2)]; self.c += [MPath.CURVE3] * 2

    def _curveToOne(self, p1, p2, p3):
        self.v += [self.P(p1), self.P(p2), self.P(p3)]; self.c += [MPath.CURVE4] * 3

    def _closePath(self):
        self.v.append((0, 0)); self.c.append(MPath.CLOSEPOLY)


def raster(gs, name, k, ox, oy, WW, HH):
    pen = MplPen(gs, k, ox, oy)
    gs[name].draw(pen)
    if not pen.v:
        return np.zeros((HH, WW), bool)
    fig = Figure(figsize=(WW / 100, HH / 100), dpi=100)
    cv = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.set_xlim(0, WW); ax.set_ylim(0, HH)
    ax.add_patch(PathPatch(MPath(pen.v, pen.c), fc='k', ec='none', lw=0))
    cv.draw()
    return np.asarray(cv.buffer_rgba())[:, :, 0] < 128   # top row first


def render(path, index=0):
    """Return (sdf (3,H,W), metrics (3,2), info) or None."""
    if path.lower().endswith('.ttc'):
        f = TTCollection(path).fonts[index]
    else:
        f = TTFont(path, fontNumber=index)
    cm = f.getBestCmap() or {}
    if not all(ord(c) in cm for c in LET):
        return None
    gs = f.getGlyphSet()
    names = [cm[ord(c)] for c in LET]
    bp = BoundsPen(gs)
    gs[names[2]].draw(bp)
    if not bp.bounds:
        return None
    xh = bp.bounds[3]
    upm = f['head'].unitsPerEm
    if xh < upm * 0.15:
        return None
    k = U * SS / xh
    HH, WW = H * SS, W * SS
    hmtx = f['hmtx']
    sdfs, mets, border = [], [], 0.0
    for gn in names:
        bp = BoundsPen(gs); gs[gn].draw(bp)
        if not bp.bounds:
            return None
        x0, y0, x1, y1 = bp.bounds
        cx = (x0 + x1) / 2
        adv = hmtx[gn][0]
        ox = WW / 2 - cx * k
        oy = HH - TOP * U * SS          # baseline, measured from the bottom
        ink = raster(gs, gn, k, ox, oy, WW, HH)
        if ink.sum() < 20:
            return None
        edge = np.concatenate([ink[0], ink[-1], ink[:, 0], ink[:, -1]]).mean()
        border = max(border, edge)
        din = distance_transform_edt(ink)
        dout = distance_transform_edt(~ink)
        sd = (din - dout) / SS
        sd = sd.reshape(H, SS, W, SS)[:, 1:3, :, 1:3].mean(axis=(1, 3))   # sample at pixel centres
        sdfs.append(np.clip(sd / CLAMP, -1, 1))
        mets.append([(0 - cx) / xh, (adv - cx) / xh])
    info = {'border': float(border), 'ink': [float((s > 0).mean()) for s in sdfs]}
    return np.stack(sdfs).astype(np.float16), np.array(mets, np.float32), info


def job(item):
    try:
        out = render(item['path'])
    except Exception as e:
        return item, None
    return item, out


def items():
    its = []
    gf = json.load(open(os.path.join(ROOT, 'fontsrc', 'gf', 'index.json')))
    for x in gf:
        p = os.path.join(ROOT, 'fontsrc', 'gf', x['file'])
        name = x['family'] + ('' if x['weight'] == 400 else ' %d' % x['weight']) + (' Italic' if x['italic'] else '')
        its.append({'path': p, 'name': name, 'family': x['family'], 'category': x['category'],
                    'weight': x['weight'], 'italic': x['italic'], 'src': 'google'})
    local = glob.glob('C:/Windows/Fonts/*.tt[fc]') + glob.glob('C:/Windows/Fonts/*.otf') + \
        glob.glob(os.path.expandvars('%LOCALAPPDATA%/Microsoft/Windows/Fonts/*.ttf'))
    seen = set(x['family'] for x in its)
    for p in sorted(local):
        if not has_glyphs(p):
            continue
        try:
            fam, sty = ImageFont.truetype(p, 20).getname()
        except Exception:
            continue
        if fam in seen and 'arial' not in p.lower():
            continue
        name = fam if sty in ('Regular', 'Normal') else '%s %s' % (fam, sty)
        its.append({'path': p, 'name': name, 'family': fam, 'category': 'Local',
                    'weight': 0, 'italic': 'Italic' in sty, 'src': 'local'})
    # dedupe by name
    out, names = [], set()
    for it in its:
        if it['name'] in names:
            continue
        names.add(it['name'])
        out.append(it)
    return out


if __name__ == '__main__':
    its = items()
    if len(sys.argv) > 1:
        its = [i for i in its if sys.argv[1].lower() in i['name'].lower()]
    print('fonts', len(its), flush=True)
    sdf, met, meta = [], [], []
    with ProcessPoolExecutor(12) as ex:
        for n, (it, out) in enumerate(ex.map(job, its, chunksize=8)):
            if out is None:
                continue
            s, m, info = out
            if info['border'] > 0.04:
                continue
            sdf.append(s); met.append(m)
            meta.append({k: it[k] for k in ('name', 'family', 'category', 'weight', 'italic', 'src')})
            if n % 400 == 0:
                print(n, len(meta), flush=True)
    np.savez_compressed(os.path.join(HERE, 'fontdata.npz'), sdf=np.stack(sdf), met=np.stack(met))
    json.dump({'H': H, 'W': W, 'U': U, 'TOP': TOP, 'CLAMP': CLAMP, 'fonts': meta},
              open(os.path.join(HERE, 'fontdata.json'), 'w'))
    print('kept', len(meta), 'of', len(its))
