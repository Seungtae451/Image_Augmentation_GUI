# Image Augmentation GUI — design

## Intent
Apply the training-time image augmentations of "Learning to Fold" (LeHome Challenge 2026; IliaLarchenko/lehome_solution)
offline to the camera videos of a local LeRobot dataset, with a preview, and save augmented copies of the dataset.

## Source of truth
- Operations, order and parameter meaning: `src/lehome_solution/models/observation.py` (`preprocess_observation`) and
  `models/train_aug_config.py` (`TrainAugmentationConfig`). Presets: `sim` = config defaults, `real` = `configs/train_real_bc.yaml`.
- augmax details reproduced: ColorJitter works on HSV (brightness/contrast on V via `adjust_brightness`/`adjust_contrast`,
  hue shift), one apply-coin with p=0.5 (lehome never sets p); RandomCrop then Resize then Rotate; black fill outside.
  Zoom/translate as `jax.image.scale_and_translate` about the centre.
- Deliberate differences: (1) augmax 0.x discards the saturation result (bug), so saturation had no effect in the reference
  runs; here it works as named. (2) augmax's GaussianBlur kernel (ceil(2σ) taps over linspace(-2,2)) is a 2x2 box at σ≤1;
  here a standard Gaussian. (3) Pixel parameters are in 224-px units and scaled to the video (longest side / 224).
- Not applicable to recorded video: simulator-side randomization (textures, LAB remap, lights, camera poses).
  Not image ops: state noise / dropout, calibration scale noise.

## Decisions
- One draw per (seed, variant, episode, camera) in "episode" mode (steady video); per frame in "frame" mode (as training).
  Sensor noise always per frame. All draws come from `SeedSequence` keys, so preview == export exactly.
- Output: `<out>/aug_NN/` full dataset copies (meta/data copied, videos re-encoded with the same frame count and timestamps,
  GOP 2, codec = source codec by default). Written to `aug_NN.partial` and renamed when complete. `meta/augmentation.json`
  records config, seed, encoders. info.json codec fields updated. Stats left as is.
- Deps: numpy + PyAV + pyarrow only (no OpenCV/Pillow: JPEG preview via PyAV's mjpeg encoder). Wheels vendored for
  cp312 / x86_64 with uv, as in Supermimic_GUI, so setup needs no package index. Python 3.12 itself is not vendored.
- Server: stdlib http.server on 127.0.0.1, Host check (DNS rebinding), JSON POST only, as in subtask_labeling_gui.
- GPU: optional PyTorch path (augment_torch.py) mirrors every op; plans come from the same numpy make_plan, so only the
  noise pattern and ±1 rounding differ from CPU. Preview and export share one device setting (parity kept).
  torch installed by setup.sh only when nvidia-smi works (cu12 = torch 2.10.0 if driver < 580, else latest), not vendored (~3 GB).
- Export parallelism: processes per video file; spare cores become threads inside a file (numpy releases the GIL).
- Object colour/pattern (paper's in-sim cloth LAB remap / texture swap, approximated on recordings): SAM 2.1 video
  tracking via transformers Sam2VideoModel streaming API (memory does not grow with length), prompted by clicks or by a
  Grounding DINO box from a text prompt; forward then backward from the prompted frame. Masks per (camera, episode) in
  `<dataset>_masks/` as packbits npz (dataset never written). Recolour in CIE LAB inside the feathered mask keeping the
  original L detail (folds/shadows); pattern = stripes/checker/dots anchored to the mask centroid (no surface
  parameterisation, so it does not fold with the cloth). The draw is shared by all cameras. Applied first (on the
  original frame, where the mask is valid), then the usual ops. GPU path calls the same numpy recolour on the bbox, so
  CPU == GPU. Models load from local `models/` only (download_models.sh, HF_ENDPOINT, or copy) — never the network.
  No shape change (would break action/image consistency).

## Open risks
Not yet run on a real LeRobot dataset from the folding task (fake v2.1/v3 datasets in selftest.py, incl. AV1).
Object masks tested only with a randomly initialised SAM 2 model and a stubbed detector (no Hugging Face access in the
build environment); real SAM 2.1 / Grounding DINO weights and GPU speed not yet checked.
