"""Train a 2D font space for the word "fax".

A variational auto-decoder: every font owns a learned 2D code; a decoder maps
a 2D point to signed-distance cells for f, a, x plus their spacing. Arial
(the Helvetica stand-in) is pinned at the origin, and each font's distance
from the origin is tied to how different it looks from Arial, so the centre
of the space is plain and the edges are strange. Points between and beyond
the fonts decode to letterforms that don't exist.

Writes tools/fontspace.pt, tools/fontspace_codes.json and site/model.js.
"""
import base64, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(1); np.random.seed(1)

D = np.load(os.path.join(HERE, 'fontdata.npz'))
meta = json.load(open(os.path.join(HERE, 'fontdata.json')))
fonts = meta['fonts']
S = torch.tensor(D['sdf'].astype(np.float32))          # N,3,96,64
M = torch.tensor(D['met'].astype(np.float32))          # N,3,2
# drop fonts that are textures, patterns or hairlines too thin for the grid:
# they fall apart into many specks and turn their part of the space to noise
import re
from scipy.ndimage import label
BAD = re.compile(r'Barcode|^Flow |Redacted|Yarndings|Bitcount|Charted|Wavefont|Linefont|Rubik (80s|Broken|Burned|Dirt|Distressed|Doodle|Glitch|Lines|Maps|Marker|Maze|Microbe|Moonrocks|Pixels|Puddles|Scribble|Spray|Storm|Vinyl|Wet|Gemstones)')
Sn = D['sdf']
keep = []
for i, f in enumerate(fonts):
    if f['name'] == 'Arial':
        keep.append(i); continue
    if BAD.search(f['name']):
        continue
    parts = max(label(Sn[i, k] > 0)[1] for k in range(3))
    holes = max(label(Sn[i, k] <= 0)[1] for k in range(3))
    if parts > 4 or holes > 6:
        continue
    keep.append(i)
keep = np.array(keep)
fonts = [fonts[i] for i in keep]
S, M = S[keep], M[keep]
N = len(fonts)
anchor = next(i for i, f in enumerate(fonts) if f['name'] == 'Arial')
print('fonts', N, 'anchor', anchor, fonts[anchor]['name'])

# ---- initial layout: radius = rank of distance from Arial, angle = PCA of the difference
small = F.avg_pool2d(S, 2).reshape(N, -1)
R = small - small[anchor]
dist = R.abs().mean(1)
rank = dist.argsort().argsort().float()
q = (rank + 0.5) / N
rad = torch.sqrt(q)                                   # even spread over a unit disc
rad[anchor] = 0
dirs = R / (R.norm(dim=1, keepdim=True) + 1e-6)
U_, S_, V_ = torch.pca_lowrank(dirs, q=4, center=True)
pc = dirs @ V_[:, :2]
ang = torch.atan2(pc[:, 1], pc[:, 0])
init = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], 1)
mstd = M.reshape(N, -1).std(0) + 1e-3
mmean = M.reshape(N, -1).mean(0)


C0, C1, C2, C3 = 384, 192, 96, 48
NF, FS = 32, 3.0          # Fourier features of the 2D point: count, frequency scale


class Dec(nn.Module):
    def __init__(s):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        s.register_buffer('B', torch.randn(2, NF, generator=g) * FS)
        s.fc1 = nn.Linear(2 + 2 * NF, 256)
        s.fc2 = nn.Linear(256, 512)
        s.fc2b = nn.Linear(512, 256)
        s.fc3 = nn.Linear(256, C0 * 6 * 4)
        s.met = nn.Linear(256, 6)
        s.c1 = nn.ConvTranspose2d(C0, C1, 4, 2, 1)
        s.c2 = nn.ConvTranspose2d(C1, C2, 4, 2, 1)
        s.c3 = nn.ConvTranspose2d(C2, C3, 4, 2, 1)
        s.c4 = nn.ConvTranspose2d(C3, 3, 4, 2, 1)

    def forward(s, z):
        p = z @ s.B
        h = torch.cat([z, torch.sin(p), torch.cos(p)], 1)
        h = F.silu(s.fc1(h))
        h = F.silu(s.fc2(h))
        h = F.silu(s.fc2b(h))
        m = s.met(h)
        x = F.silu(s.fc3(h)).view(-1, C0, 6, 4)
        x = F.silu(s.c1(x))
        x = F.silu(s.c2(x))
        x = F.silu(s.c3(x))
        x = torch.tanh(s.c4(x))
        return x, m


dec = Dec().to(dev)
codes = nn.Parameter(init.clone().to(dev))
S, M, rad = S.to(dev), M.to(dev), rad.to(dev)
mstd, mmean = mstd.to(dev), mmean.to(dev)
Mn = (M.reshape(N, -1) - mmean) / mstd

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
SIG = 0.045
SIG_END = 0.015
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 5e-4
opt = torch.optim.Adam([{'params': dec.parameters(), 'lr': 1e-3},
                        {'params': [codes], 'lr': 3e-3}])
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR, 3*LR], total_steps=STEPS, pct_start=0.05)
B = 256
import copy
ema = copy.deepcopy(dec); EMA = 0.999
t0 = time.time()
for step in range(STEPS):
    idx = torch.randint(0, N, (B,), device=dev)
    idx[:4] = anchor                                   # keep the centre sharp
    c = codes[idx]
    c = torch.where((idx == anchor)[:, None], torch.zeros_like(c), c)
    sig = SIG_END + (SIG - SIG_END) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
    z = c + sig * torch.randn_like(c)
    y, m = dec(z)
    t = S[idx]
    w = 1 + 3 * (t.abs() < 0.4).float()
    rec = (w * (y - t).abs()).mean()
    gx = ((y[..., 1:] - y[..., :-1]) - (t[..., 1:] - t[..., :-1])).abs().mean()
    gy = ((y[..., 1:, :] - y[..., :-1, :]) - (t[..., 1:, :] - t[..., :-1, :])).abs().mean()
    rec = rec + 4 * (gx + gy)
    lm = F.mse_loss(m, Mn[idx])
    lr_ = ((c.norm(dim=1) - rad[idx]) ** 2).mean()
    loss = rec + 0.05 * lm + 0.5 * lr_
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), dec.parameters()):
            pe.lerp_(p, 1 - EMA)
    if step % (STEPS // 10) == 0 or step == STEPS - 1:
        print('%6d rec %.4f met %.4f rad %.4f  %.0fs' % (step, rec.item(), lm.item(), lr_.item(), time.time() - t0), flush=True)

with torch.no_grad():
    codes.data[anchor] = 0
cz = codes.detach().cpu().numpy()
dec = ema
torch.save({'dec': dec.state_dict(), 'codes': cz, 'mmean': mmean.cpu(), 'mstd': mstd.cpu()},
           os.path.join(HERE, 'fontspace.pt'))

# ---- export
def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, np.float16).tobytes()).decode()


def q8(W, axis):
    """int8 with one scale per slice along axis (output units)."""
    red = tuple(i for i in range(W.ndim) if i != axis)
    sc = np.abs(W).max(axis=red, keepdims=True) / 127 + 1e-12
    q = np.clip(np.round(W / sc), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode(), b64(sc.reshape(-1))

sd = {k: v.detach().cpu().numpy() for k, v in dec.state_dict().items()}
layers = {}
for k in ('fc1', 'fc2', 'fc2b', 'fc3', 'met'):
    W = sd[k + '.weight']
    q, sc = q8(W, 0)
    layers[k] = {'out': W.shape[0], 'inp': W.shape[1], 'W': q, 's': sc, 'b': b64(sd[k + '.bias'])}
for k in ('c1', 'c2', 'c3', 'c4'):
    W = sd[k + '.weight']                     # Cin, Cout, 4, 4
    q, sc = q8(W, 1)
    layers[k] = {'cin': W.shape[0], 'cout': W.shape[1], 'W': q, 's': sc, 'b': b64(sd[k + '.bias'])}
pts = [[round(float(a), 3), round(float(b), 3)] for a, b in cz]
names = [f['name'] for f in fonts]
cats = [f['category'] for f in fonts]
model = {
    'about': 'fax font space: 2D latent -> SDF cells for f, a, x (%d fonts)' % N,
    'H': meta['H'], 'W': meta['W'], 'U': meta['U'], 'TOP': meta['TOP'], 'CLAMP': meta['CLAMP'],
    'anchor': anchor, 'mmean': mmean.cpu().numpy().round(5).tolist(), 'mstd': mstd.cpu().numpy().round(5).tolist(),
    'radius': float(np.percentile(np.linalg.norm(cz, axis=1), 99)),
    'layers': layers, 'fourier': sd['B'].round(5).tolist(), 'codes': pts, 'names': names, 'cats': cats,
}
os.makedirs(os.path.join(HERE, '..', 'site'), exist_ok=True)
with open(os.path.join(HERE, '..', 'site', 'model.js'), 'w') as f:
    f.write('window.FAX_FONTSPACE=' + json.dumps(model, separators=(',', ':')) + ';\n')
print('exported', os.path.getsize(os.path.join(HERE, '..', 'site', 'model.js')) // 1024, 'KB')
