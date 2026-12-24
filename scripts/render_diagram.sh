#!/bin/bash
# The how-it-works diagram (images/how-it-works.png, 1600 x 1200, in the README and on Hackster)
# and its phone variant (images/how-it-works-phone.png, 1080 x 1350), from
# images/src/how-it-works*.html: the brand's grounds, a headless Chrome shot of each page, then
# the corner mark. The two photos in images/src/assets come from
# ./venv/bin/python scripts/render_media.py diagram (the explainer's frame and nearness map).
set -euo pipefail
cd "$(dirname "$0")/.."
STUDIO=${STUDIO:?set STUDIO to the folder that holds the brand kit (brand/tools); the kit is not in this repository}
NODE=${NODE:-/opt/homebrew/bin/node}
mkdir -p masters/diagram
"$STUDIO/brand/tools/render.py" images/src/brand.json
"$NODE" "$STUDIO/brand/tools/shoot.mjs" images/src/shots.json
"$STUDIO/brand/tools/render.py" images/src/marks.json
