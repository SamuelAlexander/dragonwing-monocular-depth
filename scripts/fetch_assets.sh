#!/usr/bin/env bash
# Download what git does not carry into the paths the scripts expect. Safe to re-run:
# files already present and correct are skipped.
#   - the compiled models and the two office clips: this repository's v1.0 release
#   - the three street clips: Pexels, the original files, never re-hosted here
#   - the 24 NYU Depth V2 frames: rebuilt from the first 200 MB of the Hugging Face
#     mirror's validation tar with scripts/prep_nyu.py
#   - the mixed calibration set: built from those with scripts/make_calib_mixed.py
# Every file is checked against the copy this guide was measured with.
#
#   ./scripts/fetch_assets.sh            everything (about 1 GB of downloads)
#   ./scripts/fetch_assets.sh models     only the .tflite files
#   ./scripts/fetch_assets.sh data       only footage and ground truth (needs ./venv)
#   ./scripts/fetch_assets.sh nyu        only the NYU slice, all 135 readable .h5 frames, kept in
#                                        test-data/nyu-src/h5 for scripts/mine_nyu.py
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${ASSET_BASE:-https://github.com/SamuelAlexander/dragonwing-monocular-depth/releases/download/v1.0}
what=${1:-all}
NYU_FRAMES=00009,00015,00016,00017,00018,00021,00028,00029,00030,00031,00032,00035,00036,00037,00038,00039,00041,00047,00056,00076,00079,00084,00085,00086

sum_of() { shasum -a 256 "$1" | cut -d' ' -f1; }
want() { grep "  $1\$" SHA256SUMS | cut -d' ' -f1; }

fetch() {    # fetch <release asset> <destination>; every file is checked against SHA256SUMS
    local name=$1 dest=$2
    if [[ -f "$dest" && "$(sum_of "$dest")" == "$(want "$name")" ]]; then
        echo "ok    $dest"
        return
    fi
    mkdir -p "$(dirname "$dest")"
    echo "get   $dest"
    curl -fL --progress-bar -o "$dest.part" "$BASE/$name"
    if [[ "$(sum_of "$dest.part")" != "$(want "$name")" ]]; then
        echo "checksum mismatch for $name; try again" >&2
        rm -f "$dest.part"
        exit 1
    fi
    mv "$dest.part" "$dest"
}

NYU_SRC=test-data/nyu-src
nyu_slice() {    # the first 200 MB of the validation tar: 135 readable frames, which include the 24
    # NYU Depth V2 (Silberman et al., ECCV 2012) via the sayakpaul/nyu_depth_v2 mirror.
    # h5/ appears only once the slice is complete, so an interrupted download is fetched again.
    rm -rf "$NYU_SRC/h5.part" && mkdir -p "$NYU_SRC/h5.part"
    echo "get   $NYU_SRC  (first 200 MB of the NYU Depth V2 validation tar, Hugging Face)"
    curl -fL --progress-bar -r 0-209715199 -o "$NYU_SRC/val-head.tar" \
        https://huggingface.co/datasets/sayakpaul/nyu_depth_v2/resolve/main/data/val-000000.tar
    ./venv/bin/python -c "
import sys, tarfile, os
t = tarfile.open(sys.argv[1])
try:
    for m in t:
        if m.name.endswith('.h5'):
            open(os.path.join(sys.argv[2], os.path.basename(m.name)), 'wb').write(t.extractfile(m).read())
except (tarfile.ReadError, EOFError, OSError):
    pass    # the range ends mid-file; that last file is skipped
" "$NYU_SRC/val-head.tar" "$NYU_SRC/h5.part"
    rm -f "$NYU_SRC/val-head.tar"
    rm -rf "$NYU_SRC/h5" && mv "$NYU_SRC/h5.part" "$NYU_SRC/h5"
}

if [[ $what == nyu ]]; then
    nyu_slice
    echo "kept  $NYU_SRC/h5"
    exit 0
fi

curl -fsL -o SHA256SUMS "$BASE/SHA256SUMS"

if [[ $what == all || $what == models ]]; then
    for m in dav2s_518x392_float dav2s_518x392_w8a8 dav2s_518x392_w8a8_mixedcalib \
             dav2s_518x518_float dav2s_518x518_w8a8 da3_518x518_float da3_518x518_w8a8 \
             yolo26n-depth_576x768_float yolo26n-depth_576x768_w8a8 \
             yolo26m-depth_576x768_float yolo26m-depth_576x768_w8a8; do
        fetch "$m.tflite" "models/$m.tflite"
    done
    for m in yolo26n-depth_576x768_w8a8 yolo26m-depth_576x768_w8a8; do   # quantized on calib-mixed
        fetch "${m}_mixedcalib.tflite" "models/mixedcalib/$m.tflite"
    done
fi

if [[ $what == all || $what == data ]]; then
    for c in room-desk room-empty-static; do      # our own office recordings
        fetch "$c.mp4" "test-data/$c.mp4"
    done

    # Pexels clips, from Pexels (license: pexels.com/license), checked against our copies
    pexels() {    # pexels <file> <url> <sha256>
        local dest=test-data/$1
        if [[ -f "$dest" && "$(sum_of "$dest")" == "$3" ]]; then echo "ok    $dest"; return; fi
        echo "get   $dest  (Pexels)"
        curl -fL --progress-bar -A "Mozilla/5.0" -o "$dest.part" "$2"
        [[ "$(sum_of "$dest.part")" == "$3" ]] || { rm -f "$dest.part"; echo "$1 from Pexels differs from the guide's copy" >&2; exit 1; }
        mv "$dest.part" "$dest"
    }
    V=https://videos.pexels.com/video-files
    pexels market-crowd.mp4        $V/2881984/2881984-hd_1920_1080_24fps.mp4 7ca7bde88feb75e99349a343f6d5d2c4453548dddeaa7f4820d53064f9eaf3c0
    pexels road-traffic-lights.mp4 $V/1388383/1388383-hd_1920_1080_30fps.mp4 f26f7cbfdb6678231b64e29da1751bb36216803bd602080fe19d49103c7c413b
    pexels night-market.mp4        $V/4122942/4122942-hd_1920_1080_24fps.mp4 9600d9a938cc76543cc6b825e708bee8c0fa7221d609b5599a1cc1d5d6e65aa2

    if ! ./venv/bin/python scripts/check_data.py > /dev/null 2>&1; then
        had_slice=$([[ -d $NYU_SRC/h5 ]] && echo yes || echo no)
        [[ $had_slice == yes ]] || nyu_slice
        ./venv/bin/python scripts/prep_nyu.py --src "$NYU_SRC/h5" --frames "$NYU_FRAMES" > /dev/null
        ./venv/bin/python scripts/make_calib_mixed.py > /dev/null
        [[ $had_slice == yes ]] || rm -rf "$NYU_SRC"     # keep it with: fetch_assets.sh nyu
        ./venv/bin/python scripts/check_data.py
    else
        echo "ok    test-data/nyu-rgb, nyu-gt, calib-mixed"
    fi
fi

echo "all files match the copies this guide was measured with"
