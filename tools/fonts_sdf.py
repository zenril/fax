"""Render every printable ASCII glyph of every font into signed-distance cells.

Each glyph is scaled so the font's x-height is U output pixels, its baseline
sits at a fixed row and it is centred horizontally on its ink box.

Outputs
  tools/fontdata_sdf.npy  uint8 (N, 94, H, W): signed distance, 0..255 maps to
                          -CLAMP..+CLAMP px, positive inside ink
  tools/fontdata.npz      met (N, 95, 2): left and right edge of the advance
                          relative to the ink centre, in x-heights (index 94 is
                          the space); ok (N, 95): glyph present and usable
  tools/fontdata.json     settings and font names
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
H, W = 112, 96          # output cell
U = 28.0                # output px per x-height
TOP = 2.6               # x-heights above the baseline at the top row
SS = 4                  # supersampling
CLAMP = 8.0             # sdf clamp in output px
CHARS = ''.join(chr(c) for c in range(33, 127))     # 94 glyphs; index 94 = space (metrics only)
ALNUM = [i for i, c in enumerate(CHARS) if c.isalnum()]
OVER = 3.0              # glyphs reaching further than this many px past the cell are dropped


def open_font(path, index=0):
    if path.lower().endswith('.ttc'):
        return TTCollection(path, lazy=True).fonts[index]
    return TTFont(path, lazy=True, fontNumber=index)


def has_glyphs(path):
    try:
        cm = open_font(path).getBestCmap() or {}
        return all(ord(c) in cm for c in 'abcxyzABCXYZ')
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


class Raster:
    """One reusable Agg figure the size of a supersampled cell."""
    def __init__(self, WW, HH):
        self.fig = Figure(figsize=(WW / 100, HH / 100), dpi=100)
        self.cv = FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1]); self.ax.axis('off')
        self.ax.set_xlim(0, WW); self.ax.set_ylim(0, HH)
        self.patch = None

    def __call__(self, pen):
        if self.patch is not None:
            self.patch.remove()
        self.patch = PathPatch(MPath(pen.v, pen.c), fc='k', ec='none', lw=0)
        self.ax.add_patch(self.patch)
        self.cv.draw()
        return np.asarray(self.cv.buffer_rgba())[:, :, 0] < 128   # top row first


def render(path):
    """Return (sdf uint8 (94,H,W), met (95,2), ok (95,)) or None."""
    f = open_font(path)
    cm = f.getBestCmap() or {}
    if ord('x') not in cm:
        return None
    gs = f.getGlyphSet()
    bp = BoundsPen(gs); gs[cm[ord('x')]].draw(bp)
    if not bp.bounds:
        return None
    xh = bp.bounds[3]
    upm = f['head'].unitsPerEm
    if xh < upm * 0.15:
        return None
    k = U * SS / xh
    HH, WW = H * SS, W * SS
    hmtx = f['hmtx']
    ras = Raster(WW, HH)
    sdf = np.zeros((len(CHARS), H, W), np.uint8)
    sdf[:] = 0                                     # -CLAMP: empty
    met = np.zeros((len(CHARS) + 1, 2), np.float32)
    ok = np.zeros(len(CHARS) + 1, bool)
    oy = HH - TOP * U * SS                         # baseline, measured from the bottom
    for gi, ch in enumerate(CHARS):
        gn = cm.get(ord(ch))
        if gn is None or gn not in gs:
            continue
        bp = BoundsPen(gs); gs[gn].draw(bp)
        if not bp.bounds:
            continue
        x0, y0, x1, y1 = bp.bounds
        cx = (x0 + x1) / 2
        adv = hmtx[gn][0]
        met[gi] = [(0 - cx) / xh, (adv - cx) / xh]
        # how far the ink reaches past the cell, in output px
        over = max((x1 - x0) / 2 * k / SS - W / 2,
                   y1 * k / SS - TOP * U, -y0 * k / SS - (H - TOP * U))
        ox = WW / 2 - cx * k
        pen = MplPen(gs, k, ox, oy)
        gs[gn].draw(pen)
        if not pen.v:
            continue
        ink = ras(pen)
        if ink.sum() < 4:
            continue
        din = distance_transform_edt(ink)
        dout = distance_transform_edt(~ink)
        sd = (din - dout) / SS
        sd = sd.reshape(H, SS, W, SS)[:, 1:3, :, 1:3].mean(axis=(1, 3))   # sample at pixel centres
        sdf[gi] = np.round((np.clip(sd / CLAMP, -1, 1) + 1) * 127.5).astype(np.uint8)
        ok[gi] = over <= OVER
    gn = cm.get(32)
    if gn is not None and gn in hmtx.metrics:
        adv = hmtx[gn][0]
        met[-1] = [-adv / 2 / xh, adv / 2 / xh]
        ok[-1] = adv > 0
    return sdf, met, ok


def job(item):
    try:
        return item, render(item['path'])
    except Exception:
        return item, None


def items():
    its = []
    gf = json.load(open(os.path.join(ROOT, 'fontsrc', 'ascii', 'index.json')))
    for x in gf:
        p = os.path.join(ROOT, 'fontsrc', 'ascii', x['file'])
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
    sdf, met, ok, meta = [], [], [], []
    with ProcessPoolExecutor(20) as ex:
        for n, (it, out) in enumerate(ex.map(job, its, chunksize=4)):
            if n % 200 == 0:
                print(n, len(meta), flush=True)
            if out is None:
                continue
            s, m, o = out
            if o[ALNUM].sum() < 50 or not o[[CHARS.index(c) for c in 'fax']].all():
                continue
            sdf.append(s); met.append(m); ok.append(o)
            meta.append({k: it[k] for k in ('name', 'family', 'category', 'weight', 'italic', 'src')})
    np.save(os.path.join(HERE, 'fontdata_sdf.npy'), np.stack(sdf))
    np.savez(os.path.join(HERE, 'fontdata.npz'), met=np.stack(met), ok=np.stack(ok))
    json.dump({'H': H, 'W': W, 'U': U, 'TOP': TOP, 'CLAMP': CLAMP, 'chars': CHARS, 'fonts': meta},
              open(os.path.join(HERE, 'fontdata.json'), 'w'))
    print('kept', len(meta), 'of', len(its))
