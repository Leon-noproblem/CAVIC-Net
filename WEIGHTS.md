# External models

The code reads local files. It does not fetch model weights. With precomputed vessel probabilities and random initialization, training requires none of the files below.

## RLAD-SwinV2-Large

For the study's image encoder initialization, obtain `model.safetensors` from [JonathanFhima/RLAD-SwinV2-Large at the recorded revision](https://huggingface.co/JonathanFhima/RLAD-SwinV2-Large/tree/cf1f116d6b9898aa7b2aa3b075e071d3460e3a6e). Specify `--rlad-weights assets/RLAD/model.safetensors` when training. Omit the argument to train from random initialization.

SHA-256 `904c8c20ba38ff23f4350454349ce92e1cb7bbbcefe214243d3f458ecc8f3338`

## SLOctolyzer

The default for the internal dataset and RAVIR uses the [SLOctolyzer SDK](https://github.com/jaburke166/SLOctolyzer) and its [v1.0 vessel segmentation checkpoint](https://github.com/jaburke166/SLOctolyzer/releases/download/v1.0/slosegmenter_weights.pth). Place the SDK at `assets/SLOctolyzer` or pass the checkout directory with `--slo-root`. The checkpoint path within that directory is `weights/slosegmenter_weights.pth`.

SHA-256 `f3b43ba5c17f1253c7970efff843ab0dc6c9ad2e30aacc55e0009b41ce8e4610`

## SkelCon

The IOSTAR default uses [SkelCon's DRIVE ONNX model](https://github.com/tyb311/SkelCon/blob/0e617a7eca85eeda2d291f483014ddecdffc8a08/onnx/drive.onnx). Place it at `assets/SkelCon-main/onnx/drive.onnx` or specify the ONNX file with `--skelcon-weights`.

SHA-256 `093bb2cd975b26309f2d755ac5ad0fad42ac5a14fcd3f5568cb20557dbc61f50`

## CAVIC-Net checkpoints

Run [training and fitting](README.md#train-and-fit) to produce a main network and its five matching downstream files for each fold. For inference, pass the run directory to `predict.py --run`. The RLAD checkpoint initializes only the encoder and cannot substitute for a trained CAVIC-Net run.
