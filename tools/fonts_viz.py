"""Visualise the trained font space: reconstructions and a latent grid."""
import json, os, sys
import numpy as np, torch
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '_space')
src = open(os.path.join(HERE, 'fonts_train.py')).read()
ns = {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}
exec(src[src.index('C0, C1') if 'C0, C1' in src else src.index('class Dec'):src.index('dec = Dec()')], ns)
ck = torch.load(os.path.join(HERE, 'fontspace.pt'), weights_only=False)
dec = ns['Dec'](); dec.load_state_dict(ck['dec']); dec.eval()
codes = ck['codes']
D = np.load(os.path.join(HERE, 'fontdata.npz'))['sdf'].astype(np.float32)
mmean, mstd = ck['mmean'].numpy(), ck['mstd'].numpy()


def word(s, m):
    """Lay out the three cells with predicted spacing: (3,H,W) -> image."""
    m = m.reshape(3, 2)
    H, W = s.shape[1:]
    pen, xs = 0.0, []
    for i in range(3):
        c = pen - m[i, 0]
        xs.append(c); pen = c + m[i, 1]
    U = 30.0
    lefts = [int(round(x * U - W / 2)) for x in xs]
    base = min(lefts)
    width = max(lefts) - base + W
    img = np.full((H, width), -1.0, np.float32)
    for i in range(3):
        x0 = lefts[i] - base
        img[:, x0:x0 + W] = np.maximum(img[:, x0:x0 + W], s[i])
    return img


def dec_np(z):
    with torch.no_grad():
        y, m = dec(torch.tensor(z, dtype=torch.float32))
    return y.numpy(), m.numpy() * mstd + mmean


def tile(imgs, cols, w=230):
    out = []
    for im in imgs:
        a = (im > 0).astype(np.float32)
        t = np.ones((96, w), np.float32)
        ww = min(w, a.shape[1]); x0 = (w - ww) // 2
        t[:, x0:x0 + ww] = 1 - a[:, :ww]
        out.append(t)
    rows = [np.concatenate(out[r * cols:(r + 1) * cols], 1) for r in range(len(out) // cols)]
    return np.concatenate(rows, 0)


if __name__ == '__main__':
    rng = np.random.default_rng(3)
    # reconstructions only line up with the data when no fonts were filtered
    idx = rng.choice(min(len(codes), len(D)), 12, replace=False)
    y, m = dec_np(codes[idx])
    met = np.load(os.path.join(HERE, 'fontdata.npz'))['met']
    pairs = []
    for k, i in enumerate(idx):
        pairs += [word(D[i], met[i].reshape(-1)), word(y[k], m[k])]
    Image.fromarray((tile(pairs, 6) * 255).astype(np.uint8)).save(OUT + '_rec.png')
    R = float(np.percentile(np.linalg.norm(codes, axis=1), 99)) * 1.15
    n = 9
    g = np.linspace(-R, R, n)
    zz = np.array([[x, -yv] for yv in g for x in g], np.float32)
    y, m = dec_np(zz)
    Image.fromarray((tile([word(y[k], m[k]) for k in range(len(zz))], n, 200) * 255).astype(np.uint8)).save(OUT + '_grid.png')
    print('R', R)
