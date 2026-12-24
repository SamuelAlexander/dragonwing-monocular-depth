# Monocular depth: four models side by side on one NPU

Depth Anything V2 and V3 and YOLO26-depth, float and quantized, run on the same footage: from 7.5 to 107.3 FPS, and where each one breaks.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** LiteRT with the QNN TFLite delegate (QAIRT 2.46) on the board, Qualcomm AI Hub for compiling  
**Models:** Depth Anything V2-S and V3-S (Apache-2.0), YOLO26n-depth and YOLO26m-depth (Ultralytics, AGPL-3.0)  
**Difficulty:** Intermediate. Assumes you have run a model on this board before, as in [YOLO26 on the Dragonwing IQ-9075](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu)  
**Time:** About 3 hours, most of it cloud compile jobs; 30 minutes with the prebuilt models  
**Repository:** https://github.com/SamuelAlexander/dragonwing-monocular-depth

![Four panes from the IQ-9075: a camera view, then Depth Anything V2-S, YOLO26m-depth and YOLO26n-depth depth maps of the same frame, each labeled with its NPU latency. The clip moves from a market street to a night market to a road](images/hero.gif)

An ordinary camera can now give you a distance for every pixel, with no stereo pair, projector or time-of-flight sensor, and four current models will do it on the Dragonwing IQ-9075's NPU. On real footage they behave very differently. Quantized, one smears a night market into fog and two go blind past about ten meters outdoors, and the newer Depth Anything, V3, is the slowest and loses the most rank correlation to quantization. This guide runs all four on the same NPU over the same footage, scores them against ground truth, and shows you every output, so you can choose by looking.

## What happens to one frame

![Four numbered panels on one NYU Depth V2 frame of a shelf and a corridor: 1 the camera frame, 2 the raw NPU output of Depth Anything V2-S w8a8 in gray, 3 the same map stretched to nearness in the inferno colormap with a marker on a color bar, 4 a thin slice of nearness lit, sweeping from near to far, with the ground truth for the same slice outlined in blue](images/pipeline.gif)

1. **Camera frame.** Resized straight to the model's input, 518x392 for Depth Anything V2. No letterbox: these models judge depth from the whole frame's layout, and black bars are part of what they would see.
2. **NPU output.** A map in the model's own units. Depth Anything V2 emits relative inverse depth, so bigger is nearer. The quantized model never outputs more than 4.80, which is why the wall on the right is one flat white; see [traps](https://github.com/SamuelAlexander/dragonwing-monocular-depth#traps-that-cost-me-time).
3. **Stretch to nearness.** Depth outputs are inverted first, then the 2nd to 98th percentile is mapped to 0-1. Every model goes through this same stretch, and nothing is clipped before it, which is what lets a relative model and a metric one share a colormap and a score.
4. **Use it.** The slicer lights one thin band of nearness. The blue outline is where NYU Depth V2's ground truth puts the same band, and the gap between the two is what the accuracy numbers below measure.

## See it for yourself

Every depth map below is the board's NPU output. The camera is top left, then five models in the same colormap, each labeled with its invoke time from [the benchmark table](https://github.com/SamuelAlexander/dragonwing-monocular-depth#what-it-costs). Bright means near.

### A crowd, which is what depth is for

![Six panes: the camera view of a crowded market street, then depth maps from Depth Anything V2-S float and w8a8, Depth Anything V3-S float, YOLO26n-depth w8a8 and YOLO26m-depth w8a8](images/scene-market.jpg)

This is the clearest test in the set. People stand at a dozen different distances, so a model either separates them or it does not.

Depth Anything V2-S float gives each head its own depth and keeps the awning, the signage and the shopfronts on separate planes. YOLO26n-depth quantized finds the same people but renders them in visible steps, like a gradient posterized to a few levels. Depth Anything V3-S flattens the middle distance into haze. The quantized V2 is close to its float version, with a brighter middle distance and one real loss: the nearest head has gone flat yellow where the float model still has shape in it. That is a real defect and it has a cause, covered under [traps](https://github.com/SamuelAlexander/dragonwing-monocular-depth#traps-that-cost-me-time).

### Outdoors, where two quantized models stop working

![Six panes: a suburban intersection, with the YOLO26 panes almost entirely black](images/scene-traffic.jpg)

The YOLO26-depth panes are nearly black, and that is not a rendering bug.

YOLO26-depth emits meters, and its quantized builds have a ceiling. On this scene the w8a8 nano returns 13.09 m for **92.9%** of the frame and the w8a8 medium returns 10.62 m for **99.2%** of it, so the whole street collapses onto one wrong distance. The float models do not. On the same frames, also on the NPU, their per-frame maxima average 47.97 m and 44.75 m, with nothing pinned ([`results/range_check.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/range_check.log), [`results/range_check_float.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/range_check_float.log)).

So the ceiling comes from quantization: it is exactly the largest value the 8-bit output tensor can hold, and you can read it out of the file with [`scripts/output_range.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/output_range.py). My first guess was the calibration, since both models were quantized on NYU Depth V2 frames, which never go past 10 m. That guess was wrong, or at least not enough. Re-quantized on the mixed set from [Step 3](https://github.com/SamuelAlexander/dragonwing-monocular-depth#step-3-quantize-to-w8a8), with 4 daylight market-street frames (where the float models reach 16 to 23 m) and 8 night-market frames among its 24, the ceilings moved only to 13.08 m and 11.22 m, while the same set lifted Depth Anything's ceiling from 4.802 to 9.977 ([`results/output_range.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/output_range.log)). On the NPU the mixed builds still return their ceiling for 96.6% and 99.9% of the street frame ([`results/range_check_mixedcalib.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/range_check_mixedcalib.log)). Whether a set of mostly outdoor frames would lift it further I have not tested, and w8a16 does not compile for YOLO26-depth (see [Going further](https://github.com/SamuelAlexander/dragonwing-monocular-depth#going-further)).

Depth Anything saturates too, but differently, and the difference is the whole point. It emits inverse depth, so its far limit is zero, which is the honest way to say "past my range". The sky flattens while the poles, trees, cars and road keep their gradient.

No indoor benchmark can show you this. The standard one, NYU Depth V2, was recorded with a Kinect and is clipped at 10 m, so a model whose range ends at 10.62 m scores exactly as well there as one that can see to the horizon.

### At night, where the quantized model falls apart

![Six panes: a night market, with the quantized Depth Anything pane smeared into orange](images/scene-night.jpg)

Depth Anything V2-S float handles this scene. Its w8a8 version does not: the figures dissolve into a smeared gradient. YOLO26m-depth quantized, meanwhile, holds the scene together.

Quantization damage, measured as drift: the mean absolute difference between a w8a8 model's nearness map (0 to 1) and its own float version's, on the same 6 frames of each clip, both on the NPU. 0.05 means the quantized map is off by 5% of the depth range on an average pixel. Depth Anything V2-S is the 518x392 build here and in every table below that does not say otherwise. The script is [`scripts/calib_experiment.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/calib_experiment.py); the output is in [`results/calib_experiment.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/calib_experiment.log) and [`results/night_drift_yolo26m.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/night_drift_yolo26m.log).

| Clip | Brightness | Depth Anything V2-S | YOLO26m-depth |
|---|---|---|---|
| market-crowd | 141/255 | 0.054 | 0.032 |
| night-market | 46/255 | **0.190** | **0.047** |
| Degradation in the dark | | **3.5x** | 1.5x |

Depth Anything's quantized form takes 3.5 times more damage in the dark, and four times more than YOLO26m does on the same clip. Light is not the whole story, though: the office clip is as bright as the market and still drifts 0.076, so what is in the scene matters too. What that costs, and what does and does not fix it, is [Step 3](https://github.com/SamuelAlexander/dragonwing-monocular-depth#step-3-quantize-to-w8a8).

### Indoors, a few meters deep

![Six panes: an office with a person seated side-on, looking at a phone, then the same five depth maps](images/scene-room.jpg)

All five agree on the layout: the window blind on the left is nearest, then the person and the chair, then the pillar and the desk. The w8a8 builds were calibrated on indoor frames, and nothing here breaks.

The difference is in how finely each one divides the few meters it has. Depth Anything V2-S float puts the near arm in front of the chest and shades the blind smoothly as it recedes. Its w8a8 version keeps the shapes but pushes everything near toward yellow. Both YOLO26 builds turn the blind into vertical bands and the person into a nearly flat cutout, which is what a small number of output levels looks like up close.

## What it costs

Measured on the board: NPU through the QNN TFLite delegate with `htp_performance_mode` left at its default, CPU governor pinned to `performance`, 5 warm-up runs then the mean of 50 timed runs. Each NPU row is the middle one of five such runs, taken in five sweeps over all the models, because at the default clock the same file does not read the same twice. Most stay within 5%, but YOLO26n-depth w8a8 ran from 8.56 to 9.49 ms, so read its FPS as a range of about 105 to 117. `invoke` is the interpreter call alone. `end to end` adds preprocessing and the percentile stretch a display needs, because host work does not accelerate and the difference is not small.

| Model | Precision | Input | File | Invoke | Invoke FPS | End to end |
|---|---|---|---|---|---|---|
| Depth Anything V2-S | float | 518x392 | 98.4 MB | 61.84 ms | 16.2 | 69.34 ms |
| Depth Anything V2-S | w8a8 | 518x392 | 26.0 MB | 41.85 ms | 23.9 | 49.61 ms |
| Depth Anything V2-S | float | 518x518 | 98.9 MB | 85.99 ms | 11.6 | 94.90 ms |
| Depth Anything V2-S | w8a8 | 518x518 | 26.1 MB | 73.71 ms | 13.6 | 83.66 ms |
| Depth Anything V3-S | float | 518x518 | 143.7 MB | 133.36 ms | 7.5 | 143.30 ms |
| Depth Anything V3-S | w8a8 | 518x518 | 40.6 MB | 120.66 ms | 8.3 | 130.05 ms |
| YOLO26n-depth | float | 576x768 | 20.7 MB | 25.83 ms | 38.7 | 39.17 ms |
| **YOLO26n-depth** | **w8a8** | 576x768 | **5.5 MB** | **9.32 ms** | **107.3** | 22.42 ms |
| YOLO26m-depth | float | 576x768 | 88.4 MB | 50.11 ms | 20.0 | 63.60 ms |
| YOLO26m-depth | w8a8 | 576x768 | 22.8 MB | 14.51 ms | 68.9 | 27.70 ms |

`Input` follows each tool's own order: width x height for Depth Anything (518 wide, 392 high), height x width for YOLO26-depth, because Ultralytics takes `imgsz` as height, width. Both are landscape. `Invoke FPS` is 1000 divided by the mean invoke time; the end-to-end column is what a display loop gets.

Every row above leaves the NPU at the delegate's default performance mode. Setting `htp_performance_mode` to `"1"` (sustained high performance) in the delegate options clocks it up, and the three models you would actually deploy get much faster. The two YOLO26 builds also settle, to within 0.3% over five runs; Depth Anything V2-S still varies by about 2%.

| Model | Default | Performance mode 1 | FPS | Speedup |
|---|---|---|---|---|
| Depth Anything V2-S w8a8 518x392 | 41.85 ms | 29.13 ms | 34.3 | 1.4x |
| YOLO26n-depth w8a8 576x768 | 9.32 ms | **5.84 ms** | **171.2** | 1.6x |
| YOLO26m-depth w8a8 576x768 | 14.51 ms | 9.83 ms | 101.7 | 1.5x |

The price is power and heat, which I did not measure, so the tables in this guide stay on the default and this is the number to reach for when a frame budget is tight. The benchmark is [`scripts/bench_all.sh`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/bench_all.sh) on the board; the rows are in [`results/bench_log.csv`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/bench_log.csv) and every run behind them in [`results/bench_sweeps.csv`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/bench_sweeps.csv).

The CPU, for scale, on the same quantized files, one run each:

| Model | CPU, 8 threads | CPU, 1 thread | NPU speedup |
|---|---|---|---|
| Depth Anything V2-S w8a8 518x392 | 333.17 ms | 925.39 ms | 8.0x / 22.1x |
| Depth Anything V3-S w8a8 518x518 | 558.63 ms | | 4.6x |
| YOLO26n-depth w8a8 576x768 | 41.86 ms | 276.08 ms | 4.5x / 29.6x |
| YOLO26m-depth w8a8 576x768 | 112.84 ms | | 7.8x |

Quantization is worth very different amounts depending on the architecture: 3.5x for YOLO26m, 2.8x for YOLO26n, 1.5x for Depth Anything V2, and only **1.1x** for V3. Part of that is input size: at V3's 518x518, V2 gains 1.2x. A model that barely speeds up when quantized while losing a lot of accuracy is not a good trade, which is most of the case against V3 on this board.

## How the pipeline works

Two paths reach the same place. Which one you take depends on whether the model is in Qualcomm's zoo.

![How it works, in panels of one card per step with where it runs. Your computer, two sources: Depth Anything V2 or V3 from the zoo, which AI Hub turns into ONNX, and YOLO26-depth from Ultralytics, repaired by fix_onnx.py. Qualcomm AI Hub, in the cloud: Quantize to w8a8, calibrated on frames you choose, which a float model skips, then Compile to one .tflite file for the IQ-9075, which a profile job times on a hosted IQ-9075. On the Dragonwing IQ-9075, LiteRT and the QNN delegate: verify_npu.py, tagged as your code, checks the NPU against the CPU frame by frame, its verdict for each model it was run on in color, Depth Anything V2-S float: MATCH in green and YOLO26n-depth w8a8: DIVERGENT in amber; then Run, where one delegate argument, backend htp, puts the model on the NPU. Below, one frame of Depth Anything V2-S w8a8 at 518 x 392: a shelf and corridor from NYU Depth V2, 41.9 ms on the NPU, 23.9 frames a second, and its nearness map, bright is near](images/how-it-works.png)

On a phone: [the same diagram for a narrow screen](images/how-it-works-phone.png).

The zoo lists float and w8a16 for Depth Anything V2, and float alone for V3. Neither offers w8a8, the fastest precision for all four models here, so the quantization below goes through the raw `qai_hub` API with calibration frames you choose. That was still true of the zoo on 2026-12-10.

## The models

Three families, four models: Depth Anything ships two generations, and YOLO26-depth ships in sizes.

| | Depth Anything V2-S | Depth Anything V3-S | YOLO26n/m-depth |
|---|---|---|---|
| Output | inverse depth, **bigger = nearer** | depth, **bigger = farther** | meters, bigger = farther |
| Metric? | no | no | claims to be |
| Parameters, as compiled | 24.6M | 35.9M | 5.2M / 22.1M |
| License | Apache-2.0 | Apache-2.0 | AGPL-3.0 |

Parameters are the float weights in each compiled file, counted by [`scripts/param_count.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/param_count.py) ([`results/param_counts.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/param_counts.log)).

The output conventions are the first thing to get right and the easiest to get wrong. **Depth Anything V2 and V3 run in opposite directions**, despite the shared name. Feed V3's output into code written for V2 and you get a scene turned inside out, with the far wall rendered as the nearest thing in the room. It fails silently and it looks almost plausible.

That is verified, not assumed. On the 24 NYU frames, inside the Eigen crop and before any stretch, V3's raw NPU output ranks **+0.903** with ground-truth meters and **-0.903** with inverse meters; V2's does the opposite, +0.929 with inverse meters. The sign test is [`scripts/output_checks.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/output_checks.py), and its output is in [`results/output_checks.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/output_checks.log).

The claim worth testing separately is YOLO26-depth's metric output, because meters would be genuinely useful. Scored directly against ground truth, without any alignment, YOLO26n-depth w8a8 on the NPU reaches delta1 0.609 (the share of pixels within 25% of the true distance) and abs_rel 0.235 (the average error as a fraction of the true distance), which is roughly plus or minus 50 cm at 2 m. The medium does a little better, 0.708 and 0.215 ([`results/accuracy.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/accuracy.log)). Ultralytics' own documentation states that its published figures use multi-scale and horizontal-flip test-time augmentation with a log-least-squares alignment, and that absolute meters come from a two-parameter transform recovered at evaluation ([its depth guide](https://docs.ultralytics.com/tasks/depth/) has the details, and a `model.calibrate()` that refits the scale on a small labeled set of your own, which I did not test). So the format is meters; the precision is not yet something to gate on.

## Before you start

- A Dragonwing IQ-9075 EVK running Ubuntu 24.04, set up with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device), reachable over SSH
- A USB webcam and a monitor on the board, for the live demo; headphones or a speaker on the headphone jack if you want to hear the sonar mode
- A [Qualcomm AI Hub](https://aihub.qualcomm.com) account and API token, only if you compile the models yourself
- On your computer, Python 3.10 to 3.13. On an Apple Silicon Mac it must be the native arm64 build, not an x86 one under Rosetta

| Package | Version tested | Where |
|---|---|---|
| `qai-hub-models` | 0.59.0 | computer |
| `qai-hub` | 0.53.0 | computer |
| `ultralytics` | 8.4.231 for the export check, see below | computer |
| `ai-edge-litert` | 2.1.6 | board |
| QNN TFLite delegate | QAIRT 2.46 | board, `/usr/lib/libQnnTFLiteDelegate.so` |

Clone the repository on your computer and on the board:

```bash
git clone https://github.com/SamuelAlexander/dragonwing-monocular-depth.git
cd dragonwing-monocular-depth
```

On an Apple Silicon Mac, check the Python first:

```bash
python3 -c "import platform; print(platform.machine())"   # must print arm64 on a Mac
```

Two environments on your computer, deliberately separate. `qai-hub-models` 0.59.0 pins `ultralytics==8.4.45`, which does not carry the depth weights, and the version that does wants a newer torch:

```bash
python3 -m venv venv
./venv/bin/pip install "qai-hub-models[depth-anything-v2,depth-anything-v3]==0.59.0" opencv-python h5py
python3 -m venv venv-yolo
./venv-yolo/bin/pip install ultralytics==8.4.231 onnx onnxruntime opencv-python
./venv/bin/qai-hub configure --api_token <your token>    # only if you compile yourself
```

The YOLO26-depth models in the release were exported in July 2026 with an earlier 8.4 release of `ultralytics`. On 2026-12-10, 8.4.231 exported the same graph (same input, output and opset, one node apart), its output correlated 0.998 with the July export's on a test frame, and it still needed the `fix_onnx.py` repair below.

Pin `qai-hub-models` to 0.59.0. Newer releases (0.68.0 by 2026-12-10) dropped the per-model extras in favor of `qai-hub-models install <model>`, removed the `python -m qai_hub_models.models.<model>.export` entry point, and stop on a prompt to clone Depth Anything 3's repository; the scripts here were built on 0.59.0. On 0.59.0, Depth Anything V3 will not import until you work around a packaging bug, which is one command: see [traps](https://github.com/SamuelAlexander/dragonwing-monocular-depth#traps-that-cost-me-time) if you compile V3 yourself.

On the board:

```bash
python3 -m venv venv
./venv/bin/pip install "ai-edge-litert==2.1.6" opencv-python numpy pillow h5py
```

Install `opencv-python`, not `opencv-python-headless`. The headless wheel has no GUI, so the live demo's `--display` dies at `namedWindow` with a message about rebuilding with GTK+ support.

The compiled models and the test footage are too large for git. A script puts them where the commands below expect them, on your computer and on the board. The models and the two office clips come from this repository's release; the three street clips come from Pexels, and the 24 NYU frames are rebuilt from the first 200 MB of the dataset's Hugging Face mirror, so neither is re-hosted here, apart from the frames shown in the figures. Every file is checked against the copy the numbers below were measured on:

```bash
./scripts/fetch_assets.sh          # about 1 GB of downloads: every .tflite, the clips, the NYU frames
```

Run it either way. Every step reads the clips and the NYU frames it fetches, and with its models you can skip the cloud jobs in Steps 1 and 3 entirely.

## Step 1: get a model onto the board

On your computer, Depth Anything V2 comes out of the zoo:

```bash
./venv/bin/python scripts/aihub_quantize.py --model depth_anything_v2 \
    --precision float --height 392 --width 518 \
    --device "Dragonwing IQ-9075 EVK" --output-dir models
```

Depth Anything V3 is the same script with `--model depth_anything_v3 --height 518 --width 518`, once you have applied the packaging fix under [traps](https://github.com/SamuelAlexander/dragonwing-monocular-depth#traps-that-cost-me-time).

YOLO26-depth comes out of Ultralytics, and its ONNX export needs one repair before AI Hub will accept it:

```bash
./venv-yolo/bin/python -c "from ultralytics import YOLO; \
    YOLO('yolo26n-depth.pt').export(format='onnx', imgsz=[576,768], simplify=True, opset=17)"
mkdir -p models && mv yolo26n-depth.onnx models/yolo26n-depth_576x768.onnx
./venv/bin/python scripts/fix_onnx.py models/yolo26n-depth_576x768.onnx
./venv/bin/python scripts/aihub_onnx.py --onnx models/yolo26n-depth_576x768.onnx \
    --device "Dragonwing IQ-9075 EVK" --precision float --output-dir models
```

Ultralytics takes `imgsz` as height, width; the file names here follow it, so `576x768` is 768 wide. Copy the result to the board:

```bash
scp models/*.tflite <user>@<board-ip>:dragonwing-monocular-depth/models/
```

On the board, the NPU is selected at load time, by one delegate argument:

```python
from ai_edge_litert.interpreter import Interpreter, load_delegate

delegate = load_delegate("/usr/lib/libQnnTFLiteDelegate.so",
                         options={"backend_type": "htp"})
interp = Interpreter(model_path="models/dav2s_518x392_float.tflite",
                     experimental_delegates=[delegate])
```

Before trusting it, check on the board that the NPU computes what the CPU computes:

```bash
./venv/bin/python scripts/verify_npu.py \
    --model models/dav2s_518x392_float.tflite --frames test-data/room-desk.mp4
```

For a float model it prints `MATCH`: Depth Anything V2-S and both YOLO26-depth sizes correlate 0.9999 or better with their CPU runs, with no pixel off by more than 5% of the range ([`results/verify_npu.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/verify_npu.log)). For a quantized one it will not, and that turns out to be interesting rather than alarming: see [traps](https://github.com/SamuelAlexander/dragonwing-monocular-depth#traps-that-cost-me-time).

## Step 2: see what it produces

On the board:

```bash
./venv/bin/python scripts/render_compare.py \
    --source test-data/market-crowd.mp4 \
    --models models/dav2s_518x392_float.tflite models/yolo26n-depth_576x768_float.tflite
```

That writes one video per model plus the combined grid into `results/compare/`. Add as many models as you want to the list; every model in this guide is in the release, so you can compare all of them before compiling anything yourself.

Point it at your own footage. The comparison is only worth what the footage is worth, and the scenes that separated these models for me were the ones with real depth range in them: a crowd, a street, a corridor.

The pictures in this guide were made in two halves, so the layout can be redrawn without touching the NPU's pixels: [`scripts/board_media.sh`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/board_media.sh) records every model's output on the board, and [`scripts/render_media.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/render_media.py) composes the figures from those recordings on any computer.

## Step 3: quantize to w8a8

Quantizing speeds up every model here, by 1.1x to 3.5x, and the calibration frames you hand it decide where the result works. On your computer:

```bash
./venv/bin/python scripts/aihub_quantize.py --model depth_anything_v2 \
    --precision w8a8 --height 392 --width 518 \
    --device "Dragonwing IQ-9075 EVK" --calib test-data/nyu-rgb --output-dir models
```

YOLO26-depth goes through the same quantizer from its ONNX file:

```bash
./venv/bin/python scripts/aihub_onnx.py --onnx models/yolo26n-depth_576x768.onnx \
    --precision w8a8 --device "Dragonwing IQ-9075 EVK" \
    --calib test-data/nyu-rgb --output-dir models
```

`--calib` is a folder of PNG or JPEG images, of which the first 24 by name are used. The mixed-calibration YOLO26-depth builds are the same command with `--calib test-data/calib-mixed --output-dir models/mixedcalib`; the release carries them too.

The obvious advice is "calibrate on footage that looks like your deployment", so I tested it. The model above was calibrated on 24 well-lit indoor frames. I built a second one from 12 of those plus 8 night-market frames and 4 daylight market-street frames ([`scripts/make_calib_mixed.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/make_calib_mixed.py) rebuilds the set; the build is the first command above with `--calib test-data/calib-mixed --name dav2s_518x392_w8a8_mixedcalib`), changing nothing else, and measured each one's drift from the float model it is approximating, on 6 frames per scene on the NPU:

| Scene | Brightness | Calibrated on indoor only | Calibrated on the mix | Change |
|---|---|---|---|---|
| office, daylight | 147/255 | 0.076 | **0.041** | 46.3% better |
| market, daylight | 141/255 | 0.054 | **0.030** | 45.2% better |
| night market | 46/255 | **0.190** | 0.233 | 22.7% **worse** |

The advice half worked, and the half that failed is the more useful half. Broadening the calibration set cut the drift of both daylight scenes by almost half. It did not rescue the dark one; it made it slightly worse, despite that scene being the reason for the change and despite eight of its own frames being in the set.

The likely mechanism is that a night scene full of bright point lights against near-black carries the widest activation range in the set. Covering it leaves fewer of the 256 levels for the detail in that same scene. The daylight scenes may have gained for the opposite reason: the mix raised the model's output ceiling from 4.802 to 9.977, so less of what is near gets cut off. I did not test either explanation.

Two things follow. Calibration diversity is a trade rather than a free win, so measure it rather than assuming. And when a scene is genuinely at the edge of what 8-bit activations can carry, a broader calibration set may not fix it: that is what w8a16 and float are for. Depth Anything V2-S in float handles this clip perfectly well.

The experiment is [`scripts/calib_experiment.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/calib_experiment.py) if you want to run it against your own footage.

## Step 4: the live demo

![The live demo's four modes on a clip of a person seated in an office: a heatmap, a slicer whose lit band sweeps from near to far, a flood whose level rises through the room, and sonar bars for the left and right halves](images/demo-modes.gif)

```bash
./venv/bin/python scripts/depth_demo.py \
    --models models/dav2s_518x392_w8a8.tflite models/yolo26m-depth_576x768_w8a8.tflite \
    --display
```

Run it from a terminal on the board's own desktop. Over SSH, put `DISPLAY=:0 XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.*) QT_QPA_PLATFORM=xcb` in front, and add `--camera 2` if the webcam is not `/dev/video0` (it moves to `/dev/video2` once Qualcomm's IMSDK is installed).

Four modes, because how much depth accuracy matters depends entirely on what you do with the depth:

- **heatmap** shows every pixel. Forgiving: a smooth error still looks like a depth map.
- **slicer** lights only a thin plane at one distance. Brutal, and the most useful diagnostic here. A model that smears fine structure lights a whole bookshelf where it should light one shelf.
- **flood** fills the scene beyond one threshold, like water rising toward the camera. Only the waterline has to be right.
- **sonar** reduces the frame to left and right proximity and plays it as stereo audio, so you can sweep the camera across a doorway and hear the opening.

Press `m` to switch models while it runs, `n` to change mode, and up or down to move the plane or the level. The clip above is the demo's own renderers on a recorded office clip, with the plane and the level swept automatically.

## The numbers

### Accuracy against ground truth

24 frames from the NYU Depth V2 validation split, scored inside the standard Eigen center crop. Every prediction was made on the board's NPU (2026-07-30, with the same model files as the latency table). To reproduce it, run each model over the frames on the board, copy `results/pred/` back, and score it anywhere:

```bash
./venv/bin/python scripts/predict_frames.py --model models/dav2s_518x392_w8a8.tflite --name dav2s_w8a8_npu   # on the board
./venv/bin/python scripts/score.py                                                                        # anywhere, once results/pred/ is copied
```

The full output, with the metric columns not shown here, is [`results/accuracy.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/accuracy.log). Because two of these models have no metric scale, the fair comparison is what an application consumes: normalized nearness after the percentile stretch, identical for every model and for the ground truth. The w8a8 models were calibrated on these same 24 frames, without their ground truth, so their rows are on home ground.

`Spearman` is the rank correlation between predicted and true nearness, so 1.0 means every pixel is in the right order. `Flood IoU` is the overlap between the flood mode's filled region and ground truth's. `Slicer IoU` is the overlap between the slicer's lit band and where ground truth says that band is. It is the column that separates these models, and it is easier to read as a picture than as a percentage:

![Three NYU frames, one per row: the camera, the ground-truth slice, then the slice from Depth Anything V2-S float and w8a8, V3-S float, YOLO26n w8a8 and YOLO26m w8a8, with the ground-truth slice outlined in yellow-green](images/compare-slicer.png)

Yellow-green outlines are where the ground truth puts the slice. Depth Anything V2-S in float tracks them in all three rows. Quantized, it holds the corridor in the middle row but lights the wrong patch in the other two, a printer on the counter in the top row and part of the monitor in the bottom one, which is the drop from 32.9% to 21.7%. The others light regions the truth puts meters away: in the corridor, V3 lights the ladder on the left wall, YOLO26n the whole left wall and the ceiling, and YOLO26m the ceiling.

| Model | Spearman | Slicer IoU | Flood IoU |
|---|---|---|---|
| Depth Anything V2-S float | **0.929** | **32.9%** | **89.4%** |
| Depth Anything V2-S w8a8 | 0.902 | 21.7% | 85.7% |
| Depth Anything V3-S float | 0.903 | 15.3% | 84.5% |
| Depth Anything V3-S w8a8 | 0.756 | 12.1% | 76.4% |
| YOLO26m-depth float | 0.887 | 15.4% | 83.4% |
| YOLO26m-depth w8a8 | 0.880 | 16.2% | 84.3% |
| YOLO26n-depth float | 0.854 | 9.4% | 79.4% |
| YOLO26n-depth w8a8 | 0.830 | 10.8% | 78.9% |

The 24 frames are the ones with the widest depth range. The slice of NYU that `fetch_assets.sh` downloads holds 135 readable frames, some of them of the same place, so [`scripts/mine_nyu.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/mine_nyu.py) scores both float models on every one of them, on the computer's CPU ([`results/nyu_rooms_perframe.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/nyu_rooms_perframe.log)). The median frame scores a spearman of 0.969 for Depth Anything V2-S and 0.917 for YOLO26m-depth, and below a spearman of 0.8 there are 3 frames for Depth Anything against 15 for YOLO26m-depth. `./scripts/fetch_assets.sh nyu` keeps the 135 files the script needs.

![Four NYU frames, one per row: the camera, the Kinect ground truth, then Depth Anything V2-S and YOLO26m-depth in float, each with its spearman. A classroom and a bedroom score 0.99 for both. A bookcase beside a closet and a side table against a wall score 0.84 and 0.87 for Depth Anything but 0.23 and 0.29 for YOLO26m-depth, which smooths the bookcase into a slope and dims the table](images/nyu-truth-vs-model.png)

The top two rows are the frames both models read best. The bottom two are the ones that fool YOLO26m-depth most, and both are close and flat: a bookcase beside a closet, a side table against a wall. YOLO26m-depth turns the bookcase into one smooth slope. It does find the table, but barely nearer than the wall behind it, where Depth Anything makes it stand out as clearly as the Kinect does.

Put the latency and the slicer column on one chart and the choice stops being a ranking:

![A scatter of NPU invoke time on a log scale against slicer IoU, with float and w8a8 points joined per model. Depth Anything V2-S sits highest at 61.8 ms float and 41.9 ms w8a8; the YOLO26 models sit far left and lower; Depth Anything V3-S sits far right and low](images/speed-vs-accuracy.png)

The most accurate model is not among the fastest, so the question is which one your application can afford to lose. Quantizing moves Depth Anything V2 a little left and a long way down, while the YOLO26 models move left at almost no cost.

### Frame-to-frame stability

Measured on the board's NPU on 2026-12-10 (the same figures as a first run on 2026-07-30), with the same model files as the latency table. A locked-off camera on an empty room, so the scene contributes nothing and what moves between frames is sensor noise. `churn` is the share of slicer-band pixels that flip in or out each frame. Every model saw the same frames and the same 0.67/255 of input noise. On the board: `./venv/bin/python scripts/temporal.py --model models/<model>.tflite`.

| Model | Float churn | w8a8 churn | Cost of quantizing |
|---|---|---|---|
| Depth Anything V2-S | **8.1%** | 23.4% | 2.9x |
| Depth Anything V3-S | 8.6% | 32.1% | 3.7x |
| YOLO26m-depth | 10.6% | **20.0%** | **1.9x** |
| YOLO26n-depth | 12.8% | 39.6% | 3.1x |

The headline is not which model wins. It is that **quantizing multiplies churn by 1.9x to 3.7x**, while the four float models sit within 1.6x of each other. If a flickering depth map would ruin your application, that is the number to design around, and w8a16 is worth investigating before you blame the model.

Two things in this table are worth carrying: in float, Depth Anything V2-S is the steadiest, which is what you would expect from its accuracy. Quantized, **YOLO26m-depth is the steadiest**, because quantizing costs it the least rank correlation and the least stability. Which of those two facts matters to you depends entirely on whether you can afford to run float.

Full output, including the drift figures and the shared input noise floor, is in [`results/temporal.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/temporal.log).

## Traps that cost me time

**The quantized graph does not compute the same thing on the CPU as on the NPU.** For YOLO26n-depth w8a8, 78 to 86% of pixels on the office clip differ by more than 5% of range between backends, and measured against the float model the NPU is **1.38x closer**. For Depth Anything V2-S w8a8 it is 1.19x closer ([`results/quant_fidelity.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/quant_fidelity.log)). Practical effect: a quantized model scored on a CPU does not tell you what the NPU will do, and the gap does not always run the same way. On the NYU frames, on the board's own CPU, Depth Anything V2-S w8a8 scores spearman 0.910 against 0.902 on the NPU, while YOLO26n-depth w8a8 scores 0.785 against 0.830. The comparison is [`scripts/quant_fidelity.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/quant_fidelity.py).

**Depth Anything V2 w8a8 has a hard output ceiling at exactly 4.802.** The float model's per-frame maximum is different on all 24 test frames, from 6.270 to 10.172. The quantized model never goes above 4.802, and 19 of the 24 frames hit exactly that value: on the shelf frame in the pipeline picture, **18.90%** of pixels sit at it. That is the flat white wall there, and the flat yellow head in the market scene. The same file on the CPU stops at the same 4.802, so it is baked into the graph rather than a backend artifact. Unlike YOLO26-depth's, this ceiling does move with the calibration set: the mixed set in Step 3 raises it to 9.977.

**Delegate options are parsed with `stoi`, so a word aborts the process.** `{"log_level": "error"}` kills the interpreter with `terminate called after throwing an instance of 'std::invalid_argument'`. Numeric strings only, or leave the option out ([`results/delegate_stoi.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/delegate_stoi.log)).

**AI Hub's profile comes within 20% of the board only with the NPU clocked up.** For the three models you would deploy, its hosted IQ-9075 (profiled 2026-07-30 on the same files) reports 24.46 ms for Depth Anything V2-S w8a8, 5.05 ms for YOLO26n-depth w8a8 and 8.64 ms for the medium. With `htp_performance_mode` at the delegate's default, the board takes 1.71x, 1.85x and 1.68x as long. Set it to `"1"` and the gap closes to 1.19x, 1.16x and 1.14x. So compare a farm profile with a board run in performance mode, or the farm looks optimistic when it is not. Farm profiles are still worth running, for relative comparison and to confirm every layer landed on the NPU rather than silently spilling back to the CPU. They are not your runtime's latency. The profile jobs behind these ratios are saved in [`results/aihub_profiles/`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/aihub_profiles), and [`scripts/aihub_compare.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/aihub_compare.py) puts them next to the board ([`results/aihub_compare.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/aihub_compare.log)).

**Quantized YOLO26-depth has a range ceiling set by its 8-bit output, and no indoor benchmark will show it.** In float both sizes see past 40 m on the street clip; quantized they stop at 10.62 and 13.09 m, and adding market-street frames to the calibration set barely moved that. See [the street scene](https://github.com/SamuelAlexander/dragonwing-monocular-depth#outdoors-where-two-quantized-models-stop-working). Read the ceiling of any quantized file with [`scripts/output_range.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/output_range.py), and check it on your own footage with [`scripts/range_check.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/range_check.py).

**Compiling for a different device produces a byte-identical TFLite.** The same YOLO26n-depth float model compiled for `Dragonwing IQ-9075 EVK` and for `Dragonwing RB3 Gen 2 Vision Kit` came back with the same MD5 ([`results/device_md5.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/device_md5.log)). `--device` steers the profile job, not the artifact. The delegate does graph preparation on the board with the board's own runtime.

**About a fifth of the model zoo will not import from a pip install.** On `qai-hub-models` 0.59.0, any entry with an `external_repos` folder fails with `Model cannot be published: no release assets available`, because the wheel ships the manifest without the `release-assets.yaml` the validator requires. That is 48 of the 216 models, including `depth_anything_v3`, `esrgan`, `ddrnet23_slim` and `cvt` ([`results/zoo_assets_check.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/zoo_assets_check.log)). Creating the missing file lets the import proceed:

```bash
printf 'models: []\n' > \
  "$(./venv/bin/python -c 'import qai_hub_models, os; print(os.path.dirname(qai_hub_models.__file__))')"/models/depth_anything_v3/release-assets.yaml
```

The file is still missing from 0.68.0.

**`submit_quantize_job` wants `hub.QuantizeDtype`, not a string.** Passing `"int8"` fails with a message about INT8/INT16 that reads like a value error.

**The YOLO26-depth ONNX export fails AI Hub's compile until it is repaired.** `simplify=True` records the graph outputs in `value_info` too, and AI Hub stops with `Tensors {'output0'} occur in value_info but also in model IO`. [`scripts/fix_onnx.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/fix_onnx.py) strips the duplicates.

## Choosing

There is no winner here, which is the useful part. Three of these are the right answer to different questions, and every one of them breaks somewhere:

![Three rows of failure cases from the board. A road: YOLO26m-depth w8a8 flattens past about 10 m while Depth Anything V2-S w8a8 keeps its gradient. A night market: Depth Anything V2-S w8a8 smears while YOLO26m-depth w8a8 holds. A market crowd: the nearest head is one flat color in Depth Anything V2-S w8a8 where the float model keeps its shape](images/failures.png)

**Depth Anything V2-S** resolves fine structure better than anything else tested, by a wide margin on the slicer column (32.9% float, 21.7% quantized, against 16.2% for the best YOLO26). It is the steadiest model in float, it degrades gracefully outdoors, and it is Apache-2.0. Against that: it is the slowest of the practical options, its quantized form has the 4.802 ceiling that flattens near content, and its quantized form is the one that fell apart on the night clip.

**YOLO26m-depth** is the surprise. It is the steadiest of the quantized models, frame to frame, it loses almost nothing to quantizing (0.887 to 0.880 spearman, and only 0.047 drift on the night clip against Depth Anything's 0.190), and its invoke is 2.9x faster than V2's. It smears fine detail and is AGPL-3.0, which matters if your source has to stay closed. Quantized as here, it is also unusable outdoors past about 10 m. If your scene is indoor, variably lit, and you care more about a steady map than a detailed one, this is the pick.

**YOLO26n-depth** is the one to reach for when the budget is throughput. At 9.32 ms its invoke is 4.5x faster than quantized Depth Anything V2's, and at 5.5 MB it is the smallest file here, which matters if the depth model has to share an NPU with something else. It is also the least stable model measured, at 39.6% churn quantized, and it renders depth in visible steps.

**Depth Anything V3-S** is the newer Depth Anything and, for this task on this board, the one to skip. Its float model ranks pixels as well as V2's quantized one (0.903 against 0.902) but trails it on the slicer (15.3% against 21.7%), about level with float YOLO26m (15.4%) at 2.7x its invoke time. Quantizing it costs more rank correlation than quantizing anything else here (0.903 to 0.756) and buys only 1.1x. At V3's own 518x518 input V2 is 1.6x faster in either precision, and even at the smaller 518x392 scored here it is more accurate. V3's headline capability, spatially consistent geometry, does not survive the single-image export, so it is no steadier frame to frame than V2 is.

The delegate's own logs offer a reason. While it prepares a graph it prints how much data will not fit in VTCM, the NPU's on-chip memory, and has to travel to DDR and back on every frame. Quantizing cuts that for every other model here: Depth Anything V2-S and YOLO26n-depth drop to zero, and YOLO26m-depth goes from 81.4 MB spilled to 22.7 MB. V3 goes the other way, from **50.7 MB to 250.1 MB** ([`results/ddr_spill.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/ddr_spill.log)). The figures shift a little each time a graph is prepared: the medium's float build read 81.4 MB here and 84.9 MB in another run. A quantized graph that spends its frame moving memory may be part of why V3 gains so little. It cannot be all of it: V2 at 518x518 sheds the most, 92.0 MB to nothing, and still gains only 1.2x.

None of this makes V3 a bad model. It is a multi-view system, and the export used here throws away the multi-view path that its paper is actually about. Judged as what it is here, a single-image depth network on an embedded NPU, it loses to the older and smaller sibling.

The demo command above starts on **Depth Anything V2-S w8a8**, the first model in its list, because the slicer is the mode most worth showing and it is the model that does the slicer best. Press `m` and disagree.

## Project structure

```
scripts/
├── depth_common.py       load a .tflite on CPU or NPU, handle layout and orientation
├── depth_demo.py         the live demo: four modes, switchable models
├── modes.py              the four modes' renderers
├── sonar_audio.py        the sonar mode's stereo output
├── render_compare.py     per-model and side-by-side comparison videos, on the board
├── dump_nearness.py      record every model's output on a clip, for rendering elsewhere
├── board_media.sh        the recordings every figure in this guide is drawn from
├── render_media.py       hero, pipeline, scenes, failures, chart and modes clip
├── render_modes.py       one frame through all four modes, tiled
├── render_diagram.sh     the how-it-works diagram, from images/src/
├── render_video.py       the guide's video, from those clips
├── brand_*.py            fonts, colors and the corner mark on the figures
├── bench.py              timed benchmark, one config per run
├── bench_all.sh          the whole benchmark, governor pinned and restored
├── bench_median.py       the middle run of each config, for the tables
├── verify_npu.py         prove the NPU agrees with the CPU
├── quant_fidelity.py     which backend quantizes more faithfully
├── range_check.py        how far each model can actually see
├── temporal.py           frame-to-frame stability
├── predict_frames.py     run every model over the NYU frames
├── score.py              accuracy against NYU ground truth
├── mine_nyu.py           every NYU frame in the slice: best and worst
├── visual.py             slicer and depth sheets against ground truth
├── calib_experiment.py   does the calibration set change where a model works
├── output_checks.py      which way each model's output runs; the w8a8 ceiling
├── probe_da3.py          the same direction test, on the PyTorch model
├── param_count.py        parameters in each compiled file
├── check_numbers.py      every table in this README against results/
├── output_range.py       the largest value a quantized file can output
├── aihub_compare.py      AI Hub's farm profiles next to the board's numbers
├── zoo_assets_check.py   which zoo models a pip install cannot import
├── board_checks.sh       re-run stability, range and option checks on the board
├── aihub_quantize.py     zoo model to TFLite, float or quantized
├── aihub_onnx.py         any ONNX to TFLite, float or quantized
├── fix_onnx.py           strip duplicate value_info from an Ultralytics export
├── prep_nyu.py           NYU .h5 to RGB + ground-truth meters
├── make_calib_mixed.py   Step 3's mixed calibration set
├── check_data.py         the prepared NYU frames against data_hashes.txt
├── record_clip.py        grab footage from the board's webcam
├── fetch_assets.sh       download the models and footage from the release
└── stage_release.sh      collect the release files and their checksums
results/                  the logs and tables behind every number here
images/                   every figure in this guide
test-data/SOURCES.md      where the footage and the ground truth come from
```

## Troubleshooting

**First NPU inference takes seconds and prints a wall of `Starting stage:` logs.** That is one-time graph preparation at delegate load, and it happens once per process.

**`Cannot set tensor: Dimension mismatch`** means the model wants the other layout. Float and quantized builds of the same architecture routinely disagree about NHWC versus NCHW. Read `get_input_details()[0]["shape"]` rather than assuming.

**The depth map looks inside out.** Check the orientation table above. V2 and V3 run in opposite directions.

**A cloud job hangs at `PROVISIONING_DEVICE`.** That is the profile job queuing for real hardware; the compile already finished and the `.tflite` is already downloaded, so Ctrl+C is safe. From another shell you can also fetch any compiled model with `hub.get_job(id).get_target_model().download(path)`.

**`Something went wrong (an exception was thrown)`** from the `qai-hub-models` command line hides the real error, if you try its export path instead of the scripts here. Set `QAIHM_CLI_VERBOSE_EXCEPTIONS=1`.

## Going further

The obvious next step for anything that flickers is w8a16, which keeps 16-bit activations. For Depth Anything V2 the zoo already lists it. For YOLO26-depth it does not compile to TFLite: AI Hub stops at the first `QuantizeLinear`, the one on the input image, because a TFLite target cannot take `uint16` activations there ([`results/yolo26_w8a16.log`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/results/yolo26_w8a16.log)). Reaching w8a16 would mean leaving the TFLite delegate for a QNN context binary.

The other open lead is calibration, and it is open rather than solved. Twenty-four frames turned out to be a small lever with a large and not entirely predictable effect: broadening the set bought 45 to 46% on daylight scenes and cost 22.7% on the night one. What that suggests, and what I did not test, is per-deployment calibration rather than diverse calibration. If your camera only ever sees one lighting condition, a calibration set containing only that condition should beat both of the calibration sets here. The pipeline to try it is two commands, and [`scripts/calib_experiment.py`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/scripts/calib_experiment.py) will tell you whether it worked.

## Credits

- **Depth Anything V2**: L. Yang et al., "Depth Anything V2," NeurIPS 2024; the Small model is Apache-2.0. Taken through the [Qualcomm AI Hub model zoo](https://github.com/quic/ai-hub-models).
- **Depth Anything 3**: ByteDance Seed, [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3); the Small model is Apache-2.0.
- **YOLO26-depth**: [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0.
- **NYU Depth V2**: N. Silberman, D. Hoiem, P. Kohli and R. Fergus, "Indoor Segmentation and Support Inference from RGBD Images," ECCV 2012; 24 frames of the official validation split, via the [sayakpaul/nyu_depth_v2](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2) mirror.
- **Street, market and night-market clips**: [Pexels](https://www.pexels.com) videos 2881984, 1388383 and 4122942, under the Pexels license. Sources and what each clip tests: [`test-data/SOURCES.md`](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/main/test-data/SOURCES.md).
- **Montserrat**: Julieta Ulanovsky and contributors, SIL Open Font License (`assets/fonts/OFL.txt`).

The code in this repository is Apache-2.0. The Pexels footage and NYU frames shown in the figures keep their own terms. Each model keeps its own license (see `LICENSES.md` in the release); check it before building a product on it.
