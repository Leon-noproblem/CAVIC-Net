# CAVIC-Net

CAVIC-Net segments retinal arteries and veins and detects arteriovenous crossings in scanning laser ophthalmoscopy (SLO) images.
It refines artery and vein labels using information from each vessel segment and reconnects branches at crossings.

This repository provides the source code. Clinical images, annotations, study splits and model weights are not included.

## Setup

Use Python 3.10 and PyTorch 2.6.0. Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

## External models

[WEIGHTS.md](WEIGHTS.md) lists the sources and checksums for RLAD-SwinV2-Large (optional encoder initialization), SLOctolyzer and SkelCon.
By default, `prepare_priors.py` uses SLOctolyzer for internal SLO and RAVIR images and SkelCon for IOSTAR. For SkelCon, also run `python -m pip install -r requirements-skelcon.txt`.

## Train and fit

Use separate CSV files for training, validation and testing. Keep each patient in a single split.
Include `sample_id`, `patient_id`, `image_path`, `label_path` and `prior_path` in each CSV.
The commands below use precomputed vessel probability maps (`.npy`) listed in `prior_path`.

```bash
python train.py --train data/train.csv --val data/val.csv --output runs/fold1
python fit.py --train data/train.csv --val data/val.csv --output runs/fold1
```

## Predict and evaluate

```bash
python predict.py --run runs/fold1 --manifest data/test.csv --prior cached --output predictions/fold1
python evaluate.py --manifest data/test.csv --predictions predictions/fold1
```
