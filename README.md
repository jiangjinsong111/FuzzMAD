# FuzzMAD

**Fuzzing-Guided Score Refinement for Few-Shot Multimodal Anomaly Detection**

This repository contains the core PyTorch implementation for **Case A**, where RGB and 3D patches are spatially aligned. It starts from frozen patch embeddings. A defect can resemble one reference patch in color and a different patch in shape. The model checks each match in the other modality and learns a local correction to the frozen retrieval score.

## What is included

| File | Role |
| --- | --- |
| [model.py](model.py) | Frozen memory banks, bidirectional retrieval checks, a 1,505-parameter refiner with parallel 1×1 and 3×3 convolutions, and anomaly map rendering |
| [fuzzing.py](fuzzing.py) | Local feature perturbations, cross-modal desynchronization, a two-sided gate on retrieval changes, coverage tracking, and feedback for the next round |
| [train.py](train.py) | Support calibration, focal and ranking losses, online updates, and replay |

The refiner takes nine channels. Six measure layer-wise retrieval distances, two measure cross-modal mismatch, and one marks paired foreground. Its final convolution starts at zero, so the initial prediction matches frozen retrieval.

During training, the engine perturbs patches and repeats retrieval. A trial stays in the training set only if its effect on the residual map falls between two bounds. If too many trials exceed the upper bound, the next round favors smaller steps. The engine also revisits locations that produced rare or uncertain responses. Inference uses the frozen banks and the trained refiner without generating perturbations.

## Using precomputed features

Use Python 3.10+ and PyTorch 2.1+ on CPU or CUDA. From the repository root, install the dependency with `python -m pip install -r requirements.txt`.

Supply a normal support set and a separate query batch. Keep RGB and 3D in the same row-major grid order. Each feature tensor concatenates three equal-width, individually L2-normalized layer embeddings. In the paper, layers 4, 8, and 12 of a frozen DINOv2 encoder yield three blocks of 768 channels on a 28×28 grid. The XYZ stream uses an aligned geometric image derived from surface normals and height.

| Input | Shape | Type |
| --- | --- | --- |
| `support["rgb"]`, `support["xyz"]` | [K, G², 3D] | float32 |
| `support_valid` | [K, G², 2] | bool, in RGB then XYZ order |
| `query["rgb"]`, `query["xyz"]` | [B, G², 3D] | float32 |
| `query_valid` | [B, G², 2] | bool, in RGB then XYZ order |

Here G is the grid width, D is the channel count per layer, and B is the query batch size. Use the same device for all tensors. The XYZ mask defines foreground. Each support image needs paired foreground. With one support image, foreground must span at least two of the four checkerboard parity groups.

```python
from train import fit

# Provide the four tensors/dictionaries described above.
model, rounds = fit(support, support_valid, seed=0, component="full_fuzzmad")
result = model.forward_inference(query, query_valid, output_size=(392, 392))
image_scores = result["image_scores"]
heatmaps = result["heatmap"]

# Compare the same queries to the uncorrected retrieval baseline.
baseline = model.forward_inference(
    query, query_valid, output_size=(392, 392), score_mode="memory_only"
)
```

The default schedule uses 20 rounds of 128 proposals, six AdamW updates per round, and 150 replay updates. Each round records acceptance, rejection counts, coverage, and modality sampling probabilities. For ablations, set `component` to `open_loop`, `no_oracle`, or `no_desync`.

## Scope

This is a partial research code release. The independent-sensor branch (Case B), dataset readers, feature extraction, benchmark orchestration, and evaluation scripts are outside its scope. No datasets, cached features, model weights, or experiment logs are distributed here.
