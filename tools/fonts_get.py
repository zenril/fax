"""Download Google Fonts families subset to printable ASCII (! to ~).

For each Latin family: the regular weight, the lightest and heaviest weights,
and the regular italic, when they exist. Fonts land in fontsrc/ascii/ and an
index in fontsrc/ascii/index.json.
"""
import json, os, re, sys, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(__file__), '..', 'fontsrc')
OUT = os.path.join(ROOT, 'ascii')
TEXT = urllib.parse.quote(''.join(chr(c) for c in range(33, 127)), safe='')
os.makedirs(OUT, exist_ok=True)
META = os.path.join(ROOT, 'meta.json')
if not os.path.exists(META):
    req = urllib.request.Request('https://fonts.google.com/metadata/fonts', headers={'User-Agent': 'curl/8'})
    open(META, 'wb').write(urllib.request.urlopen(req, timeout=60).read())
meta = json.load(open(META, encoding='utf-8'))
fams = [f for f in meta['familyMetadataList']
        if not f.get('primaryScript') and 'latin' in f.get('subsets', [])
        and not f.get('colorCapabilities')]

UA = 'curl/8'


def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def styles(f):
    keys = list(f['fonts'].keys())
    up = sorted(int(k) for k in keys if k.isdigit())
    want = []
    if up:
        reg = min(up, key=lambda w: abs(w - 400))
        want.append(str(reg))
        for w in (up[0], up[-1]):
            if str(w) not in want and abs(w - reg) >= 200:
                want.append(str(w))
    if '400i' in keys:
        want.append('400i')
    elif not up and keys:
        want.append(keys[0])
    return want


def slug(s):
    return re.sub(r'[^A-Za-z0-9]+', '_', s).strip('_')


def one(f):
    fam = f['family']
    st = styles(f)
    if not st:
        return []
    q = urllib.parse.quote(fam) + ':' + ','.join(st)
    try:
        css = get('https://fonts.googleapis.com/css?family=%s&text=%s' % (q, TEXT)).decode()
    except Exception as e:
        return [{'family': fam, 'error': str(e)}]
    res = []
    for blk in css.split('@font-face')[1:]:
        style = re.search(r"font-style:\s*(\w+)", blk).group(1)
        weight = int(re.search(r"font-weight:\s*(\d+)", blk).group(1))
        url = re.search(r"url\((https://[^)]+)\)", blk).group(1)
        name = '%s_%d%s.ttf' % (slug(fam), weight, 'i' if style == 'italic' else '')
        path = os.path.join(OUT, name)
        try:
            if not os.path.exists(path):
                data = get(url)
                open(path, 'wb').write(data)
            res.append({'family': fam, 'file': name, 'weight': weight,
                        'italic': style == 'italic', 'category': f['category'],
                        'popularity': f.get('popularity')})
        except Exception as e:
            res.append({'family': fam, 'error': str(e)})
    return res


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(fams)
    out, errs = [], []
    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(one, fams[:n])):
            for x in r:
                (errs if 'error' in x else out).append(x)
            if i % 100 == 0:
                print(i, len(out), len(errs), flush=True)
    json.dump(out, open(os.path.join(OUT, 'index.json'), 'w'), indent=0)
    print('families', n, 'fonts', len(out), 'errors', len(errs))
    for e in errs[:10]:
        print(e)
