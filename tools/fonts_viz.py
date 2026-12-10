"""Contact sheets from a trained font space.

python tools/fonts_viz.py OUT_PREFIX [ckpt]
  OUT_PREFIX_grid.png   "Hamburgefonstiv 0123" decoded on a grid across the space
  OUT_PREFIX_chars.png  the whole character set at a few points
  OUT_PREFIX_rec.png    real fonts (top of each pair) against their decoded code
"""
import json, os, sys
import numpy as np, torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fontmodel import Dec, NS

meta = json.load(open(os.path.join(HERE, 'fontdata.json')))
CH, H, W, U, TOP = meta['chars'], meta['H'], meta['W'], meta['U'], meta['TOP']
out = sys.argv[1]
ck = torch.load(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'fontspace.pt'), weights_only=False)
dec = Dec(); dec.load_state_dict(ck['dec']); dec.eval()
codes = ck['codes']
mm, ms = ck.get('mmean'), ck.get('mstd')
R = float(np.percentile(np.linalg.norm(codes, axis=1), 99))


@torch.no_grad()
def decode(z, ids):
    zt = torch.tensor([z] * len(ids), dtype=torch.float32)
    g = torch.tensor(ids)
    y, m = dec(zt, g.clamp(max=NS))
    m = m * ms[g] + mm[g] if mm is not None else torch.zeros(len(ids), 2)
    return y.numpy(), m.numpy()


def word(s, z, ux=U):
    ids = [CH.index(c) if c != ' ' else NS for c in s]
    y, m = decode(z, ids)
    pen, cx = 0, []
    for i in range(len(s)):
        c = pen - m[i, 0]; cx.append(c); pen = c + m[i, 1]
    Wt = int(pen * ux + W) + 4
    img = np.full((H, Wt), -1.0)
    for i, ch in enumerate(s):
        if ch == ' ':
            continue
        x0 = int(round(cx[i] * ux + W / 2 - W / 2)) + 2
        img[:, x0:x0 + W] = np.maximum(img[:, x0:x0 + W], y[i])
    return img


def tile(rows, pad=6):
    w = max(r.shape[1] for r in rows)
    out = [np.pad(r, ((0, pad), (0, w - r.shape[1])), constant_values=-1) for r in rows]
    a = np.concatenate(out, 0)
    return Image.fromarray(np.where(a > 0, 0, 255).astype(np.uint8))


if __name__ == '__main__':
    rows = []
    for t in np.linspace(-1, 1, 5):
        rows.append(np.concatenate([word('Hamburgefonstiv 0123', [s * R, -t * R])[:, :900] for s in (-1, 0, 1)], 1))
    tile(rows).save(out + '_grid.png')
    rows = []
    for z in ([0, 0], [0.6 * R, 0.2 * R], [-0.5 * R, -0.6 * R], [0.1 * R, 0.95 * R]):
        rows.append(word(CH[:47], z)); rows.append(word(CH[47:], z))
    tile(rows).save(out + '_chars.png')
    S = np.load(os.path.join(HERE, 'fontdata_sdf.npy'), mmap_mode='r')
    names = [f['name'] for f in meta['fonts']]
    rows = []
    rng = np.random.default_rng(3)
    for i in rng.choice(len(codes), 6, replace=False):
        j = names.index(ck['names'][i]) if 'names' in ck else i
        s = 'Rafg&@?5'
        ids = [CH.index(c) for c in s]
        real = np.concatenate([S[j, g].astype(np.float32) / 127.5 - 1 for g in ids], 1)
        y, _ = decode(codes[i], ids)
        rows.append(real); rows.append(np.concatenate(list(y), 1))
    tile(rows).save(out + '_rec.png')
    print('ok')
