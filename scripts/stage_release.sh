#!/usr/bin/env bash
# Collect the v1.0 release assets into dist/ with their checksums. The release
# itself is created by hand, once, with `gh release create v1.0 dist/*`.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf dist && mkdir -p dist
cp models/*.tflite dist/
for f in models/mixedcalib/*.tflite; do cp "$f" "dist/$(basename "${f%.tflite}")_mixedcalib.tflite"; done
# Only footage we made: the Pexels clips download from Pexels and the NYU frames are
# rebuilt from the dataset's mirror (scripts/fetch_assets.sh), never re-hosted here.
cp test-data/{room-desk,room-empty-static}.mp4 dist/
for f in media/*.mp4 images/*.mp4; do [[ -f $f ]] && cp "$f" dist/; done
# license texts: the YOLO26-depth files are AGPL-3.0, everything else Apache-2.0
cp LICENSE dist/LICENSE-Apache-2.0.txt
curl -fsSL -o dist/LICENSE-AGPL-3.0.txt https://www.gnu.org/licenses/agpl-3.0.txt
cat > dist/LICENSES.md <<'TXT'
# Licenses of the files in this release

| Files | License | Source |
|---|---|---|
| dav2s_*.tflite | Apache-2.0 (LICENSE-Apache-2.0.txt) | Depth Anything V2 Small, through the Qualcomm AI Hub model zoo |
| da3_*.tflite | Apache-2.0 (LICENSE-Apache-2.0.txt) | Depth Anything 3 Small, ByteDance Seed |
| yolo26n-depth_*.tflite, yolo26m-depth_*.tflite | AGPL-3.0 (LICENSE-AGPL-3.0.txt) | Ultralytics yolo26n-depth.pt and yolo26m-depth.pt, https://github.com/ultralytics/ultralytics; built with the export, scripts/fix_onnx.py and scripts/aihub_onnx.py steps in the repository's README |
| room-desk.mp4, room-empty-static.mp4 | Apache-2.0 (LICENSE-Apache-2.0.txt) | our own office recordings |
| the other .mp4 files | Apache-2.0 (LICENSE-Apache-2.0.txt) for the rendering; the Pexels clips and NYU Depth V2 frames shown in them keep their own terms | rendered for this guide |

If you modify the YOLO26-depth files, or ship or serve a product built on them, AGPL-3.0's
terms apply, including offering the corresponding source to its users.
TXT
(cd dist && shasum -a 256 *.tflite *.mp4 > SHA256SUMS)
du -sh dist && wc -l < dist/SHA256SUMS
