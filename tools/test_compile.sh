#!/bin/sh
# Compile fonts headlessly and save them: tools/test_compile.sh OUTDIR "x,y;x,y"
CHROME=${CHROME:-"/c/Program Files/Google/Chrome/Application/chrome.exe"}
DIR=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
mkdir -p "$1"
"$CHROME" --headless=new --use-angle=d3d11 --enable-unsafe-swiftshader --allow-file-access-from-files \
  --user-data-dir="${TMPDIR:-/tmp}/fax-chrome" --virtual-time-budget=60000 --dump-dom \
  "file:///$DIR/tools/test_compile.html?z=${2:-0,0}" 2>/dev/null > "$1/dom.html"
python - "$1" <<'EOF'
import base64, html, json, re, sys
d = sys.argv[1]
s = open(d + '/dom.html', encoding='utf-8').read()
m = re.search(r'<pre id="out">(.*?)</pre>', s, re.S)
t = html.unescape(m.group(1)) if m else 'no output'
if not t.startswith('['):
    print(t[:2000]); sys.exit(1)
for i, r in enumerate(json.loads(t)):
    open('%s/font%d.otf' % (d, i), 'wb').write(base64.b64decode(r['b64']))
    print('font%d.otf' % i, r['z'], r['ms'], 'ms')
EOF
