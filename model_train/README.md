# Standalone ECAPA-TDNN student training

This project trains an ECAPA-TDNN student with plain AAM-Softmax classification. It
does not include a teacher model or a distillation loss.

## Command reference

Run GPU commands from `node1`, not `prajna`. GPU 3 becomes process-local `cuda:0`;
`train.py` enforces that mapping before importing PyTorch.

### 1. Activate the required environment

```bash
cd /home/mpalash/Palaash_project
source venv311/bin/activate
```

### 2. Verify GPU 3 and PyTorch CUDA

```bash
ssh node1
cd /home/mpalash/Palaash_project
source venv311/bin/activate
export CUDA_VISIBLE_DEVICES=3
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.device_count()); print(torch.cuda.get_device_name(0))"
```

Expected result: `True`, one visible CUDA device, and `NVIDIA RTX A6000`.

### 3. Install Python dependencies

```bash
cd /home/mpalash/Palaash_project
source venv311/bin/activate
python -m pip install py7zr av
```

`py7zr` is only needed to extract the split archive; PyAV (`av`) decodes VoxCeleb
AAC/M4A audio. Do not use `sudo`.

### 4. Feature caching (automatic during training)

Training **automatically saves** each utterance to disk the first time it is decoded.
No separate precompute job is required. Cached files live under `model_train/feature_cache/`
and are reused on every later epoch.

```yaml
# model_train/config.yaml
cache_on_load: true   # default — decode once, save .pt, reuse forever
```

After each epoch, training prints `Feature cache on disk: N files`. Target is ~1,092,009.

Optional standalone precompute (only if you want to cache everything before training starts):

```bash
python model_train/precompute_features.py --config model_train/config.yaml --workers 32
```

### 5. Prepare VoxCeleb2 and stable labels

```bash
cd /home/mpalash/Palaash_project
source venv311/bin/activate
python model_train/prepare_data.py --config model_train/config.yaml --extract
```

After the archive has been extracted, regenerate/verify its manifest without
re-extracting:

```bash
python model_train/prepare_data.py --config model_train/config.yaml
```

### 6. Profile the training pipeline

```bash
CUDA_VISIBLE_DEVICES=3 python model_train/train.py --config model_train/config.yaml --profile-only
```

Prints a timing breakdown for DataLoader fetch vs GPU step, plus estimated epoch time.
If the cache is incomplete it also prints an on-the-fly decode baseline.

### 7. Run the architecture sanity test

```bash
cd /home/mpalash/Palaash_project
source venv311/bin/activate
CUDA_VISIBLE_DEVICES=3 python model_train/test_model.py
```

### 8. Launch standalone student training

**Recommended — survives SSH disconnect / internet drop (run on `node1`):**

```bash
ssh node1
cd /home/mpalash/Palaash_project
bash model_train/run_train_persistent.sh start    # detach-safe background job
bash model_train/run_train_persistent.sh status   # is it running? cache count?
bash model_train/run_train_persistent.sh log      # tail -f latest log
bash model_train/run_train_persistent.sh stop     # Ctrl+C equivalent (saves checkpoint)
```

Or use **tmux** (best if you want to reattach interactively):

```bash
ssh node1
tmux new -s train
cd /home/mpalash/Palaash_project && source venv311/bin/activate
CUDA_VISIBLE_DEVICES=3 python model_train/train.py --config model_train/config.yaml --auto-resume
# Detach: Ctrl+B then D  |  Reattach later: tmux attach -t train
```

Foreground (dies when SSH closes — not recommended):

```bash
ssh node1
cd /home/mpalash/Palaash_project
source venv311/bin/activate
CUDA_VISIBLE_DEVICES=3 python model_train/train.py --config model_train/config.yaml
```

### 8b. Validate the data/checkpoint pipeline (no GPU needed)

```bash
cd /home/mpalash/Palaash_project
source venv311/bin/activate
python model_train/test_pipeline.py
```

Checks chunk-frame consistency between cached and on-the-fly features, mixed-batch
collation, label-map integrity, LR schedule endpoints, and checkpoint resume metadata.

### 9. Stopping and resuming training

Training is safe to interrupt at any time. `Ctrl+C` once finishes the current step,
writes `checkpoints/checkpoint_latest.pt`, and exits. Press `Ctrl+C` twice to abort
immediately without saving.

A mid-epoch checkpoint is also written every `save_every_steps` (default 500), so an
unexpected crash loses at most a few hundred steps.

Resume from the most recent checkpoint:

```bash
CUDA_VISIBLE_DEVICES=3 python model_train/train.py --config model_train/config.yaml --auto-resume
```

Resume from a specific checkpoint:

```bash
ssh node1
cd /home/mpalash/Palaash_project
source venv311/bin/activate
CUDA_VISIBLE_DEVICES=3 python model_train/train.py \
  --config model_train/config.yaml \
  --resume model_train/checkpoints/checkpoint_epoch_001.pt
```

Replace `checkpoint_epoch_001.pt` with the latest completed checkpoint.

### 10. Inspect manifests and checkpoints

```bash
cat model_train/manifests/voxceleb2_manifest.json
cat model_train/manifests/voxceleb2_speaker_to_label.json
ls -lh model_train/checkpoints/
```

Each epoch writes a full `checkpoint_epoch_XXX.pt` plus an extractable
`backbone_epoch_XXX.pt`.

## Environment and sanity test

```bash
cd /home/mpalash/Palaash_project
source venv311/bin/activate
CUDA_VISIBLE_DEVICES=3 python model_train/test_model.py
```

The test uses CUDA device `cuda:0` after GPU 3 is remapped by
`CUDA_VISIBLE_DEVICES=3`. It falls back to CPU only when CUDA is unavailable, so the
architecture can still be checked in a non-GPU shell.

## Data layout and training

`train.py` recursively discovers `.wav`, `.flac`, `.m4a`, `.aac`, `.mp3`, and `.ogg`
files. It supports the standard extracted VoxCeleb2 dev hierarchy:

```text
data/voxceleb2/<speaker-id>/<video-id>/<utterance>.<audio-extension>
```

It also supports the common archive extraction wrapper
`data/voxceleb2/aac/<speaker-id>/...`; directories named like `id00012` are recognized
as speaker IDs. Validation is an
utterance-level held-out fraction within every speaker, so all validation speaker
labels are known to the classifier. Each sample is a random 2-second, mono, 16 kHz
chunk transformed to a 80-bin log-Mel feature (25 ms window, 10 ms hop) and mean
normalized over time.

## Prepare the dataset and labels

The supplied data directory contains split `aac.7z.*` archives. Prepare it once:

```bash
cd /home/mpalash/Palaash_project
source venv311/bin/activate
python -m pip install py7zr av
python model_train/prepare_data.py --config model_train/config.yaml --extract
```

The preparation command checks free storage (default minimum: 150 GiB), extracts from
only `aac.7z.001`, verifies the extracted audio layout and sample metadata, and writes:

```text
model_train/manifests/voxceleb2_speaker_to_label.json
model_train/manifests/voxceleb2_manifest.json
```

`voxceleb2_speaker_to_label.json` preserves raw VoxCeleb IDs such as `id00012` and
maps each to a zero-based AAM-Softmax label. Existing IDs are never renumbered; any
later-discovered IDs are appended. Training requires this mapping and stores its path
inside every checkpoint.

Audio decoding uses PyAV's bundled FFmpeg support so the extracted VoxCeleb AAC/M4A
files can be decoded without relying on a system-level codec installation.

After preparation, run:

```bash
cd /home/mpalash/Palaash_project
source venv311/bin/activate
CUDA_VISIBLE_DEVICES=3 python model_train/train.py --config model_train/config.yaml
```

Training requires CUDA and deliberately fails early if GPU 3 is not visible. The
default batch size is 128 for one GPU; it differs from the paper's global batch size
of 512 on four GPUs. Checkpoints include `backbone_state_dict`, and a separate
`backbone_epoch_XXX.pt` is written each epoch. Resume with:

```bash
CUDA_VISIBLE_DEVICES=3 python model_train/train.py --resume model_train/checkpoints/checkpoint_epoch_001.pt
```

## Optional augmentation

Set `augment: true` in `config.yaml` and provide `musan_path` and/or `rir_path`.
Missing paths safely become no-ops. The Dataset includes MUSAN additive-noise, RIR
convolution, and 0.9x/1.1x speed-perturbation hooks.

## Adding TRKD later

Keep `model.backbone` as the student encoder. In the training batch loop, construct a
frozen teacher encoder, produce teacher embeddings/logits under `torch.no_grad()`,
and combine the existing classification loss with the TRKD loss before
`loss.backward()`. The AAM-Softmax head and checkpoint backbone extraction do not
need to change.
