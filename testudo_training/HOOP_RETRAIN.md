# Retraining the segmentation model for the hoop

The deployed IMX500 model (`runs/underwater_seg_trial_imx`) finds Testudo well and the hoop poorly. On the
2026-12-08 hoop runs the camera was 0.25 to 0.4 m from the hoop, out of focus and hazy, and the masks appeared
on one or two frames per sighting. The model learned from 200 sharp frames of one older clip, mostly with the
hoop 0.5 m or more away.

This workflow fine-tunes that model on frames from our own tank runs. It keeps Testudo where it is.

- **MacBook (`chris-macbook`)**: pull frames out of the recordings in `~/ENEE408V_logs`, label them, commit.
- **Desktop (`chris-desktop`, WSL Ubuntu, RTX 3070)**: pull, train, score, export for the IMX500, commit.
- **GitHub branch `hoop-seg-retrain`** carries frames, labels, scores and the exported model between them.
  The recordings stay on the MacBook.

## How Testudo is protected

Testudo and the three hoop classes share one network, and the IMX500 runs one network at a time.

1. Training starts from the deployed weights, not from `yolo11n.pt`, and keeps the old 200 labelled frames.
2. The first 10 layers (the backbone) stay frozen, and AdamW runs at `lr0` 0.0005.
3. Every new frame with the statue in it has the statue labelled. An unlabelled statue teaches the model that
   the statue is background. The label tool proposes statue outlines; check and keep them.
4. `seg_gate.py` scores the deployed and the new model on the same validation frames and rejects the new one
   if it finds fewer statues, adds false ones, or outlines them worse, beyond one frame.

## One-time setup

MacBook, from a checkout of the branch:

```sh
git fetch origin && git switch hoop-seg-retrain
python3.11 -m venv ~/.venvs/hoop-label
~/.venvs/hoop-label/bin/pip install opencv-python-headless numpy
```

Desktop, in WSL Ubuntu (not the Windows clone: Sony's converter needs Linux):

```sh
git clone https://github.com/funnysomething/six-motor-controller.git ~/six-motor-controller
cd ~/six-motor-controller && git switch hoop-seg-retrain
scripts/vision/setup-wsl-training.sh      # apt asks for the WSL password once
```

The setup script makes `~/.venvs/hoop-seg` (Python 3.11, CUDA PyTorch, `ultralytics==8.4.177` and the
IMX500 export packages from `IMX500.md`) and installs Java 17. It stops if PyTorch cannot see the GPU.

The IMX500 export runs on the CPU in two processes. Sony's quantizer peaks at about 26 GB, counting swap.
`export_imx500.py` then starts Sony's converter only after the quantizer process has exited, because the
converter needs another 4 GB and the two together ran out of memory. 26 GB is more than WSL gets by
default (half the PC's RAM). chris-desktop already has this in `C:\Users\chris\.wslconfig`. On another PC,
add it and run `wsl --shutdown` from Windows:

```ini
[wsl2]
memory=26GB
swap=16GB
```

## 1. Pull frames out of the recordings (MacBook)

```sh
PY=~/.venvs/hoop-label/bin/python
OUT=datasets/underwater/logs
$PY scripts/vision/log_frames.py ~/ENEE408V_logs/hoop-20261208-173846-vision.mp4 $OUT --count 60 --focus 28:31 42.5:46 --focus-count 40
$PY scripts/vision/log_frames.py ~/ENEE408V_logs/hoop-20261208-173510-vision.mp4 $OUT --count 50 --focus 4:10 --focus-count 30
for f in ~/ENEE408V_logs/statue-*-vision.mp4 ~/ENEE408V_logs/seq-dof_check-*-vision.mp4; do
  $PY scripts/vision/log_frames.py "$f" $OUT --count 30
done
```

The recordings have the live overlays drawn on them, and a frame with a mask tint or box would teach the
network the overlay:

- With a `-vision.jsonl` (the statue and DoF runs), frames whose log line lists a detection, statue track
  or hoop outline are never picked.
- Without one (both hoop runs), frames with a drawn box or rim line are found by colour and never picked.
  Mask tints without a box are not detected: press `X` to skip those frames while labelling.
- The phase text and run clock are painted grey in every frame.

`--focus` takes video-time windows (seconds into the `.mp4`, not the run clock) and puts extra frames there.
The windows above are the hoop sightings found in these two videos.

## 2. Label (MacBook)

```sh
$PY scripts/vision/label_tool.py serve datasets/underwater/logs/hoop-20261208-173846
```

Open http://127.0.0.1:8090. Per frame:

- **Statue**: the red outline is a proposal. Fix or delete it, then mark it real or reflection.
- **Hoop with both rims in view**: click 5 or more points on the near rim (`1`) and 3 or more on the far
  rim (`2`), then `Enter` to fit the cylinder.
- **Hoop too close for that** (one rim off-screen, or only the band in view): outline what you see.
  `6` is the inner band surface, `7` the outer band surface, `8` the opening you see through. These are the
  frames the deployed model misses, so label them; do not skip them.
- **Nothing there**: save the empty frame. It is a reviewed negative.
- **Tinted or unreadable**: `X` skips it.

`Space` saves and moves on. Labels save per frame, so you can stop and resume. Commit as you go:

```sh
git add datasets/underwater/logs && git commit -m "Label hoop-20261208-173846" && git push
```

`datasets/underwater/hoop_retrain_split.json` lists which sessions train and which validate. Whole
recordings stay on one side, so validation scores reflect a run the model never saw. Validation needs both
statues and hoops: it holds the 173510 hoop run and the 163512 statue run, which also shows the hoop.
The 155052 statue run is left out because its frames are unusable. Change the split if you label other runs,
and never move the bootstrap `practice` session into `val`.

## 3. Train, check and export (desktop, WSL)

```sh
cd ~/six-motor-controller && git pull
source ~/.venvs/hoop-seg/bin/activate
python scripts/vision/retrain_hoop_seg.py --split datasets/underwater/hoop_retrain_split.json --name hoop_seg_v2
```

The script stops at the first failed step:

1. Export the sessions to a YOLO dataset in `~/hoop-seg-data/hoop_seg_v2`.
2. Add one blurred, hazy copy of each training image (`augment_haze.py`), so sharp frames also teach the
   soft look of the IMX500 frames.
3. Fine-tune for up to 80 epochs from `runs/underwater_seg_trial_imx/best.pt`.
4. Score the deployed and new models on the validation frames (`eval_deployed/`, `eval_new/`).
5. Run `seg_gate.py`. It prints per-class changes and stops here if Testudo got worse.
6. Export the new model for the IMX500 with a 640x480 input, calibrated on training images, into
   `runs/hoop_seg_v2_imx/best_imx_model`.

`--freeze 0` trains every layer if the hoop barely improves with the frozen backbone. The gate still
protects Testudo. `--skip-export` stops after the gate.

Commit the results so the MacBook and the Pi can pull them:

```sh
git add testudo_training/runs/hoop_seg_v2 testudo_training/runs/hoop_seg_v2_imx
git commit -m "Train hoop_seg_v2" && git push
```

## 4. Try it on the Pi

```sh
git pull
IMX500_SEG_MODEL_DIR=$PWD/testudo_training/runs/hoop_seg_v2_imx/best_imx_model raspberry_pi/run_imx500_seg.sh --check
```

The variable picks the model for one run. The default model stays as it is until the new one has been
checked in the tank, and then `MODEL_DIR` in `run_imx500_seg.sh` can change.

## Collecting better data

The recordings above have overlays and only a few seconds of hoop each. For the next tank sessions, add
`--vision-raw` to controlsd. It saves `<log>-vision-raw.mp4` next to the annotated video, frame for frame
with the log, with nothing drawn on it. `log_frames.py` uses it instead of the annotated video when both are
in the folder. It costs Pi CPU, so the vision frame rate drops; use it for data runs, not scored missions.

Useful footage moves around the hoop at 0.15 to 0.8 m, from straight on to edge-on, above and below its
centre, against the blue backing and against the white wall, including the moment it fills the frame.
