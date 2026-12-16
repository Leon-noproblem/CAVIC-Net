# CAVIC-Net

CAVIC-Net segments retinal arteries and veins and detects arteriovenous crossings in scanning laser ophthalmoscopy (SLO) images. A SwinV2-Large encoder and a vessel-prior encoder feed the segmentation network. The fitted modules use vessel segments to refine pixel predictions, rescore crossing candidates, reconnect branches and correct segment labels.

## Workflow

1. Prepare one CSV per patient-disjoint split. Cache vessel probabilities with `prepare_priors.py`, or supply your own probability maps.
2. Train the main network with `train.py`. Provide a local RLAD checkpoint to initialize the image encoder, or omit it to start from random weights.
3. Fit the independent crossing head and the downstream classifiers with `fit.py`.
4. Run `predict.py` with the resulting run directory. Use `evaluate.py` to score saved masks.

The repository contains source code only. It does not download pretrained weights or include clinical images, annotations, study splits or fitted checkpoints.

## Environment

Use Python 3.10 and the PyTorch build appropriate for your hardware. Training a 1024 × 1024 SwinV2-Large network is GPU-intensive. The default batch size is four. Reduce it or enable `--offload` if memory is limited.

```bash
python -m pip install -r requirements.txt
```

For SkelCon inference, also install the ONNX and preprocessing dependencies.

```bash
python -m pip install -r requirements-skelcon.txt
```

## Model sources

| Component | Source | Local path used in the examples |
| --- | --- | --- |
| Optional image-encoder initialization | [RLAD-SwinV2-Large](https://huggingface.co/JonathanFhima/RLAD-SwinV2-Large/tree/cf1f116d6b9898aa7b2aa3b075e071d3460e3a6e) | `assets/RLAD/model.safetensors` |
| SLOctolyzer vessel prior | [SDK](https://github.com/jaburke166/SLOctolyzer) and [v1.0 vessel checkpoint](https://github.com/jaburke166/SLOctolyzer/releases/tag/v1.0) | `assets/SLOctolyzer/weights/slosegmenter_weights.pth` under the SDK checkout |
| SkelCon vessel prior | [SkelCon DRIVE ONNX](https://github.com/tyb311/SkelCon/blob/0e617a7eca85eeda2d291f483014ddecdffc8a08/onnx/drive.onnx) | `assets/SkelCon-main/onnx/drive.onnx` |

The image encoder loads the `swinv2.` tensors from the public RLAD file. The A/V decoders and fitted modules belong to CAVIC-Net. The prior backends contribute a single continuous vessel probability per pixel. Their A/V predictions are never used.

Original weight fingerprints are listed in [WEIGHTS.md](WEIGHTS.md). The files remain with their respective providers. Follow the upstream instructions and license terms for each asset you use.

## Input format

Use UTF-8 CSV files with unique sample IDs. Resolve relative paths from the directory containing the CSV. The following rows illustrate the format.

```csv
sample_id,patient_id,image_path,label_path,prior_path
sample_a,subject_a,images/a.png,labels/a.png,
sample_b,subject_b,images/b.png,labels/b.png,
```

- Supply 8-bit images with even height and width up to 1024 pixels. The pipeline replicates edge pixels symmetrically, then crops predictions to the original grid.
- Supply single-channel label maps. Class IDs are 0 for background, 1 for artery, 2 for vein, 3 for a true A/V crossing and 4 for the optic disc region. Crossing pixels belong to both vessel masks. Convert dataset-specific labels to this encoding before training.
- `prior_path` points to an H × W float32 NumPy array in [0, 1]. The cache command writes this column for you.
- Training and validation need all five columns. Prediction needs only sample IDs and image paths, plus `prior_path` when using cached maps. Evaluation needs sample IDs, patient IDs and label paths.
- Keep each patient in one split per fold. The CLI checks training and validation IDs. Keep your test split separate from both.

## Select the vessel prior

| `--dataset` | `--prior auto` |
| --- | --- |
| `internal` | SLOctolyzer |
| `ravir` | SLOctolyzer |
| `iostar` | SkelCon DRIVE |

Override the choice with `--prior sloctolyzer` or `--prior skelcon`. Custom locations are accepted through `--slo-root` and `--skelcon-weights`. The dataset selector does not switch CAVIC-Net checkpoints or change the A/V postprocessing.

```bash
python prepare_priors.py --dataset internal --manifest data/train.csv --output cache/train
python prepare_priors.py --dataset internal --manifest data/val.csv --output cache/val
```

Each command writes a new `manifest.csv` plus one `.npy` file per image. When supplying your own probabilities, skip the cache step and use the original manifests in the commands below.

## Train and fit

To initialize the image encoder with RLAD, use the following commands from the repository root.

```bash
python train.py --train cache/train/manifest.csv --val cache/val/manifest.csv --output runs/fold1 --fold 1 --rlad-weights assets/RLAD/model.safetensors
python fit.py --train cache/train/manifest.csv --val cache/val/manifest.csv --output runs/fold1
```

Omit `--rlad-weights` for random initialization. With precomputed priors this path requires no external model files. Training selects the epoch with the highest validation A/V clDice averaged by patient. The default schedule uses AdamW for 150 epochs with an initial learning rate and weight decay of 0.0001. CUDA training uses mixed precision by default. Pass `--no-amp` for FP32.

The fitting stage uses the selected main network. It selects an independent crossing head by validation instance F1, trains the 76-dimensional pixel classifier, and fits the crossing and segment classifiers on training data. Temporary crossing features use about 144 MiB per training or validation image. They are removed after crossing-head fitting.

Each run directory contains the following inference inputs.

```text
runs/fold1/
  weights/best.pth
  fit/cross_head.pth
  fit/post_context.pt
  fit/crossing_model.json
  fit/identity_models.json
  fit/identity_train_lock.json
```

Keep these files together from the same run. For additional folds, supply each fold's own training and validation manifests, a distinct output directory and the corresponding `--fold` value. The fold number controls the sampling seed. It does not partition data.

## Predict

```bash
python predict.py --run runs/fold1 --dataset internal --manifest data/test.csv --output predictions/fold1
python predict.py --run runs/fold1 --dataset ravir --input data/example_ravir.png --output predictions/ravir
python predict.py --run runs/fold1 --dataset iostar --input data/example_iostar.jpg --output predictions/iostar
```

Use `--device cuda:0` for GPU inference. For existing probability maps, use `--manifest` with `--prior cached`. Cached inference reads no upstream prior model. Each output `.npz` contains binary masks named `artery`, `vein`, `crossing` and `optic_disc`, as well as the dataset and prior identifiers. The independent crossing mask comes from candidate rescoring.

## Evaluate

```bash
python evaluate.py --manifest data/test.csv --predictions predictions/fold1
```

For multiple checkpoints applied to the **same test images**, pass all corresponding directories after `--predictions`. The evaluator averages artery and vein scores, images within each patient, patients within each checkpoint, and finally checkpoints. It pools crossing TP, FP and FN counts after one-to-one matching of overlapping 8-connected components. Undefined precision or recall is reported as JSON null.

## Reproducing a study protocol

The published encoder initialization, the common non-encoder initialization, and the fold-specific training candidates are distinct inputs. The study reused a shared initial state for the non-encoder layers and a fixed set of training coordinates. Supply `train.py --shared-init PATH` to restore the non-encoder tensors from a compatible state dictionary. Supply `fit.py --candidates PATH` to reuse training coordinates. The JSON contains `train_sha256` and a `records` object keyed by sample ID, each with a `training_candidates` list of integer `y` and `x` coordinates.

When those inputs are omitted, training initializes the non-encoder layers afresh and derives crossing candidates from the newly frozen main network. Exact reproduction of historical scores also depends on the study splits, labels, probability maps and software environment.
