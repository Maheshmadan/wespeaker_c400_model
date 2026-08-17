# WeSpeaker C400 Model

A model repository for speaker recognition using the WeSpeaker C400 dataset. This project contains training, evaluation, and inference code for building speaker embedding models and running speaker verification/identification experiments.

## Features

- Training scripts for speaker embedding models
- Evaluation and scoring utilities for speaker verification
- Inference scripts to extract embeddings and run predictions
- Dockerfile and shell helpers for reproducible runs

## Repository structure

- scripts/ or bin/ - Helper scripts for training, evaluation, and data preparation
- models/ - Model definitions and checkpoints
- data/ - Dataset preparation and metadata
- experiments/ - Training configs and logs
- Dockerfile - Container definition for reproducible environment

> Note: The exact structure may vary. Search the repository for folders like `scripts`, `models`, `data`, or `experiments` to see available utilities and entry points.

## Requirements

- Python 3.8+
- Common ML libraries such as PyTorch or TensorFlow depending on implementation
- CUDA (optional, for GPU training)
- ffmpeg (for audio processing)

Install common packages (example):

```bash
python -m pip install -r requirements.txt
```

If a requirements.txt is not present, a typical install may include:

```bash
python -m pip install numpy scipy librosa soundfile tqdm scikit-learn
# plus your chosen deep learning framework, e.g.:
python -m pip install torch torchvision torchaudio
```

## Data

This project targets the WeSpeaker C400 dataset (400 speakers). The repository does not include the dataset; download and place it under `data/` following the expected layout (e.g. `data/wespeaker_c400/{speaker_id}/{utt}.wav`).

Provide a metadata CSV or manifest listing audio file paths and speaker labels. Example format:

```
/path/to/data/speaker001/utt1.wav,speaker001
/path/to/data/speaker001/utt2.wav,speaker001
```

## Training

A typical training command (replace with actual script names if different):

```bash
python train.py --data-dir data/wespeaker_c400 --config configs/train.yaml --output-dir experiments/run1
```

Common tips:

- Use a config file to set model, optimizer, scheduler, and data augmentation options.
- Start with a small subset of data to verify the pipeline before full training.
- Monitor training with TensorBoard or Weights & Biases.

## Evaluation

Run evaluation on held-out trials using a typical command:

```bash
python evaluate.py --model checkpoints/best.pt --trials trials.txt --output results/eval_scores.csv
```

Trials format is usually pairs of enrollment and test utterance paths with a target/non-target label.

## Inference

Extract embeddings and run simple scoring:

```bash
python embed.py --model checkpoints/best.pt --wav path/to/utt.wav --out emb.npy
python score.py --enroll emb_enroll.npy --test emb_test.npy
```

## Docker

A Dockerfile is included for reproducible environments. Build and run example:

```bash
docker build -t wespeaker_c400 .
docker run --gpus all -v $(pwd)/data:/workspace/data wespeaker_c400:latest bash
```

Adjust `--gpus` and mounts to suit your environment.

## Example workflows

- Prepare the dataset manifest under `data/`
- Edit a training config under `configs/`
- Launch training: `python train.py ...`
- After training, run: `python evaluate.py ...` and `python embed.py ...` for inference

## Contributing

Contributions are welcome. Please:

1. Open an issue describing the bug or feature request.
2. Create a branch for your changes: `git checkout -b fix/your-change`
3. Open a pull request with a clear description and tests if applicable.

## License

No license specified. Add a LICENSE file to define terms for reuse.

## Contact

Repository owner: @Maheshmadan

If you'd like, I can:
- Tailor this README to the actual scripts and structure in your repository (I can inspect the repository and update the README accordingly), or
- Add a LICENSE file (MIT/Apache/BSD) and a basic CONTRIBUTING.md.
