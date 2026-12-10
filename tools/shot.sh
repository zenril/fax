#!/bin/sh
# Headless screenshot of the site: tools/shot.sh out.png "query" [w h]
# e.g. tools/shot.sh /tmp/a.png "z=0.3,-0.5&ui=0"
CHROME=${CHROME:-"/c/Program Files/Google/Chrome/Application/chrome.exe"}
DIR=$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)
"$CHROME" --headless=new --use-angle=d3d11 --enable-unsafe-swiftshader \
  --user-data-dir="${TMPDIR:-/tmp}/fax-chrome" --window-size=${3:-1400},${4:-900} \
  --virtual-time-budget=8000 --allow-file-access-from-files --screenshot="$1" "file:///$DIR/site/index.html?$2" >/dev/null 2>&1
