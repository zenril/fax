"""Train a 2D font space over printable ASCII.

A variational auto-decoder: every font owns a learned 2D code; a decoder maps
a 2D point and a glyph to that glyph's signed-distance cell and spacing.
Arial (the Helvetica stand-in) is pinned at the origin, and each font's
distance from the origin is tied to how different it looks from Arial, so the
centre of the space is plain and the edges are strange. Points between and
beyond the fonts decode to letterforms that don't exist.

usage: python tools/fonts_train.py STEPS LR
Writes tools/fontspace.pt, site/model.json and site/model.bin.
"""
import json, math, os, re, sys, time, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import label

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fontmodel import Dec, NG, NS, HZ, C0, BH, BW

dev = 'cuda'
torch.manual_seed(1); np.random.seed(1)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

meta = json.load(open(os.path.join(HERE, 'fontdata.json')))
CH = meta['chars']
fonts = meta['fonts']
Su8 = np.load(os.path.join(HERE, 'fontdata_sdf.npy'), mmap_mode='r')     # N,94,H,W uint8
Dz = np.load(os.path.join(HERE, 'fontdata.npz'))
MET, OK = Dz['met'], Dz['ok']                                             # N,95,2 / N,95

# ---- drop fonts that are textures, patterns or hairlines too thin for the grid:
# they fall apart into specks and turn their part of the space to noise
BAD = re.compile(r'Barcode|^Flow |Redacted|Yarndings|Bitcount|Charted|Wavefont|Linefont|Rubik (80s|Broken|Burned|Dirt|Distressed|Doodle|Glitch|Lines|Maps|Marker|Maze|Microbe|Moonrocks|Pixels|Puddles|Scribble|Spray|Storm|Vinyl|Wet|Gemstones)')
TEST = [CH.index(c) for c in 'acemnosxz']
keep = []
for i, f in enumerate(fonts):
    if f['name'] == 'Arial':
        keep.append(i); continue
    if BAD.search(f['name']):
        continue
    parts = holes = 0
    for g in TEST:
        if not OK[i, g]:
            continue
        s = Su8[i, g] > 127
        parts = max(parts, label(s)[1]); holes = max(holes, label(~s)[1])
    if parts > 4 or holes > 6:
        continue
    keep.append(i)
keep = np.array(keep)
fonts = [fonts[i] for i in keep]
N = len(fonts)
anchor = next(i for i, f in enumerate(fonts) if f['name'] == 'Arial')
print('fonts', N, 'anchor', anchor, flush=True)
S = torch.empty((N,) + Su8.shape[1:], dtype=torch.uint8, device=dev)
for j in range(0, N, 200):
    S[j:j + 200] = torch.from_numpy(np.ascontiguousarray(Su8[keep[j:j + 200]])).to(dev)
M = torch.tensor(MET[keep], device=dev)
OKt = torch.tensor(OK[keep], device=dev)
OKt[anchor] = True

# ---- initial layout: radius = rank of distance from Arial, angle = PCA of the difference
ALN = [i for i, c in enumerate(CH) if c.isalnum()]
with torch.no_grad():
    small = torch.stack([F.avg_pool2d(S[j:j + 1, ALN].float() / 127.5 - 1, 4).reshape(-1)
                         for j in range(N)])                                   # N, 62*28*24
    okA = OKt[:, ALN].float().repeat_interleave(28 * 24, 1)
    Rd = (small - small[anchor]) * okA
    dist = Rd.abs().sum(1) / okA.sum(1)
    rank = dist.argsort().argsort().float()
    q = (rank + 0.5) / N
    rad = torch.sqrt(q)                                # even spread over a unit disc
    rad[anchor] = 0
    dirs = Rd / (Rd.norm(dim=1, keepdim=True) + 1e-6)
    _, _, V_ = torch.pca_lowrank(dirs, q=4, center=True)
    pc = dirs @ V_[:, :2]
    ang = torch.atan2(pc[:, 1], pc[:, 0])
    init = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], 1)
    del small, okA, Rd, dirs

okf = OKt.float()
mmean = (M * okf[..., None]).sum(0) / okf.sum(0)[:, None]
mstd = (((M - mmean) ** 2 * okf[..., None]).sum(0) / okf.sum(0)[:, None]).sqrt() + 1e-3
Mn = (M - mmean) / mstd
pairs = OKt.nonzero()                                  # (font, glyph) with data
apairs = pairs[pairs[:, 0] == anchor]
print('pairs', len(pairs), flush=True)

dec = Dec().to(dev)
codes = nn.Parameter(init.clone())

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 4e-4
SIG, SIG_END = 0.045, 0.012
B, BA = 384, 24
opt = torch.optim.Adam([{'params': dec.parameters()}, {'params': [codes]}], lr=LR)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR, 3 * LR], total_steps=STEPS, pct_start=0.04)
ema = copy.deepcopy(dec); EMA = float(os.environ.get('FAX_EMA', 0.9995))
t0 = time.time()
for step in range(STEPS):
    pi = torch.cat([pairs[torch.randint(0, len(pairs), (B - BA,), device=dev)],
                    apairs[torch.randint(0, len(apairs), (BA,), device=dev)]])
    fi, gi = pi[:, 0], pi[:, 1]
    c = codes[fi]
    c = torch.where((fi == anchor)[:, None], torch.zeros_like(c), c)
    sig = SIG_END + (SIG - SIG_END) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
    z = c + sig * torch.randn_like(c)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y, m = dec(z, gi)
    y, m = y.float(), m.float()
    shp = gi < NS
    t = S[fi, gi.clamp(max=NS - 1)].float() / 127.5 - 1
    w = (1 + 3 * (t.abs() < 0.4).float()) * shp[:, None, None]
    rec = (w * (y - t).abs()).mean()
    gx = (((y[..., 1:] - y[..., :-1]) - (t[..., 1:] - t[..., :-1])).abs() * shp[:, None, None]).mean()
    gy = (((y[:, 1:] - y[:, :-1]) - (t[:, 1:] - t[:, :-1])).abs() * shp[:, None, None]).mean()
    rec = rec + 4 * (gx + gy)
    lm = F.mse_loss(m, Mn[fi, gi])
    lr_ = ((c.norm(dim=1) - rad[fi]) ** 2).mean()
    loss = rec + 0.05 * lm + 0.5 * lr_
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), dec.parameters()):
            pe.lerp_(p, 1 - EMA)
    if step % max(1, STEPS // 20) == 0 or step == STEPS - 1:
        print('%6d rec %.4f met %.4f rad %.4f  %.0fs' % (step, rec.item(), lm.item(), lr_.item(), time.time() - t0), flush=True)
    if step and step % 25000 == 0:
        torch.save({'dec': ema.state_dict(), 'codes': codes.detach().cpu().numpy(), 'step': step},
                   os.path.join(HERE, 'fontspace_ckpt.pt'))

with torch.no_grad():
    codes.data[anchor] = 0
cz = codes.detach().cpu().numpy()
dec = ema.float().eval()
torch.save({'dec': dec.state_dict(), 'codes': cz, 'mmean': mmean.cpu(), 'mstd': mstd.cpu(),
            'names': [f['name'] for f in fonts], 'cats': [f['category'] for f in fonts], 'anchor': anchor},
           os.path.join(HERE, 'fontspace.pt'))

# ---- export: site/model.bin holds the weights, site/model.json the rest
sd = {k: v.detach().cpu().float().numpy() for k, v in dec.state_dict().items()}
blob, tensors = bytearray(), {}


def put(name, a, dtype):
    a = np.ascontiguousarray(a, dtype)
    while len(blob) % 4:
        blob.append(0)
    tensors[name] = {'dtype': np.dtype(dtype).name, 'offset': len(blob), 'shape': list(a.shape)}
    blob.extend(a.tobytes())


def q8(name, W, axis):
    """int8 with one float16 scale per slice along axis."""
    red = tuple(i for i in range(W.ndim) if i != axis)
    sc = np.abs(W).max(axis=red, keepdims=True) / 127 + 1e-12
    put(name + '.W', np.clip(np.round(W / sc), -127, 127), np.int8)
    put(name + '.s', sc.reshape(-1), np.float16)


for k in ('fc1', 'fc2', 'fb', 'fc3'):
    q8(k, sd[k + '.weight'], 0)
    put(k + '.b', sd[k + '.bias'], np.float16)
Wa = sd['fa.weight']
q8('fa', Wa[:, :HZ], 0)                                  # trunk part
put('fa.pe', sd['emb.weight'] @ Wa[:, HZ:].T + sd['fa.bias'], np.float16)   # glyph part + bias, per glyph
put('met.W', sd['met.weight'], np.float16)
put('met.b', sd['met.bias'], np.float16)
q8('gmap', sd['gmap'][:NS].reshape(NS * C0, BH * BW), 0)
for k in ('c1', 'c2', 'c3', 'c4'):
    q8(k, sd[k + '.weight'], 1)                          # Cin, Cout, 4, 4: scale per Cout
    put(k + '.b', sd[k + '.bias'], np.float16)

model = {
    'about': 'fax font space: (2D point, glyph) -> SDF cell + spacing, %d fonts' % N,
    'H': meta['H'], 'W': meta['W'], 'U': meta['U'], 'TOP': meta['TOP'], 'CLAMP': meta['CLAMP'],
    'chars': CH, 'C0': C0, 'BH': BH, 'BW': BW,
    'anchor': anchor, 'mmean': mmean.cpu().numpy().round(5).tolist(), 'mstd': mstd.cpu().numpy().round(5).tolist(),
    'radius': float(np.percentile(np.linalg.norm(cz, axis=1), 99)),
    'fourier': sd['B'].round(5).tolist(), 'tensors': tensors,
    'codes': [[round(float(a), 3), round(float(b), 3)] for a, b in cz],
    'names': [f['name'] for f in fonts], 'cats': [f['category'] for f in fonts],
}
SITE = os.path.join(HERE, '..', 'site')
open(os.path.join(SITE, 'model.bin'), 'wb').write(bytes(blob))
with open(os.path.join(SITE, 'model.json'), 'w') as f:
    json.dump(model, f, separators=(',', ':'))
print('exported', len(blob) // 1024, 'KB weights')
