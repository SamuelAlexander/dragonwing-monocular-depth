# Test media sources

## Video clips

From [Pexels](https://www.pexels.com), under the
[Pexels license](https://www.pexels.com/license/): free for personal and commercial use,
no attribution required, modification permitted. Each clip's Pexels page, linked below,
names the person who filmed it. Downloaded at 1920x1080 and used unmodified. The license does not
allow redistributing them unaltered, so apart from the frames shown in the figures this
repository does not: `scripts/fetch_assets.sh`
downloads each one from Pexels and checks it against the copy the guide was measured on.

| File | Pexels ID | What it exercises for depth |
|---|---|---|
| `market-crowd.mp4` | [2881984](https://www.pexels.com/video/2881984/) | A crowd receding from arm's length to the end of a street. The clearest test of whether a model separates people at different distances, or merges them into one warm blob |
| `road-traffic-lights.mp4` | [1388383](https://www.pexels.com/video/1388383/) | Thin structures against sky: signal poles, wires, bare branches. Sky has no depth cue at all, so how a model handles it is revealing |
| `night-market.mp4` | [4122942](https://www.pexels.com/video/4122942/), by Shrijana Shrestha | The same crowd-depth problem in low light, with string lights adding bright point sources that are genuinely close but read as small |


## Office footage

Our own recordings of the same office, 1280x720:

| File | What it is |
|---|---|
| `room-desk.mp4` | A person seated side-on, looking at a phone, with a chair, shelves and a desk behind. 12 seconds, recorded on a Mac and scaled down from 1920x1080 |
| `room-empty-static.mp4` | The same room with nobody in it, from a locked-off camera: the IQ-9075's own USB webcam (Logitech MX Brio), recorded with `scripts/record_clip.py`. Used for the temporal stability measurement: with the scene still, whatever changes between frames is sensor noise, so what the depth map does with it is the model's own instability |
| `bench-frame.png` | One frame from `room-desk.mp4`, used as the fixed input for timing runs |

## Ground truth

`nyu-rgb/` and `nyu-gt/` are 24 frames from the **NYU Depth V2** official validation
split (the 654-frame Eigen test split), chosen for the widest depth spread: mean p5-p95
spread 3.78 m. `nyu-gt/*.npy` holds dense Kinect depth in meters.

Prepared with `scripts/prep_nyu.py` from the first 200 MB of the validation tar of the
[sayakpaul/nyu_depth_v2](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2) mirror
(the mirror is tagged apache-2.0; the original dataset page states no license). This
repository does not re-host the frames, apart from those shown in the figures: `scripts/fetch_assets.sh` rebuilds the same 24
from the mirror and checks them pixel for pixel against `scripts/data_hashes.txt`.

`calib-mixed/` is the mixed calibration set of Step 3, built by
`scripts/make_calib_mixed.py`: the first 12 NYU frames, 4 evenly spaced frames of
`market-crowd.mp4` and 8 of `night-market.mp4`. The dataset itself is from
[Silberman et al., ECCV 2012](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html);
cite that if you build on these numbers.

It is also the benchmark Ultralytics quotes YOLO26-depth's delta1 on, so the venue
belongs to the model under test rather than to us.

> One caveat that cuts both ways: NYU is not strictly held out for any of these models.
> Depth Anything's pseudo-labeled training mix and YOLO26-depth's indoor+outdoor mix
> both plausibly contain NYU-like scenes. Trust the ordering here more than the absolute
> values.
