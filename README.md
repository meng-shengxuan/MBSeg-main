# MBSeg

MBSeg is a semantic segmentation project for marine biofouling / underwater biological images. The repository contains image-mask pairs, LabelMe-style annotations, comparison visualizations, a pretrained MBSeg checkpoint, and inference code based on PyTorch and MMSegmentation.

The current implementation uses a MambaVision-style backbone with a UPerNet segmentation head. The dataset labels include algal, barnacle, composite, other, sea anemone, and sea squirt categories, plus background.

The dataset will be made publicly available upon official acceptance of the paper.

## Repository Structure

```text
MBSeg-main/
|-- MBSeg.py                  # private model definition for reviewer evaluation; not included in the public repository before acceptance
|-- MBSeg.pth                 # pretrained MBSeg checkpoint
|-- config.py                 # MMSegmentation config
|-- test.py                   # inference entry point
|-- requirements.txt          # Python dependencies
|-- datasets.zip              # images, masks, and LabelMe annotation files; test.py extracts it if needed
|-- results.zip               # visual comparison results on the main set
|   |-- BEiT/
|   |-- MBSeg/
|   |-- Ground Truth/
|   |-- MambaVision/
|   |-- ResNet-101/
|   |-- Swin/
|   |-- Twin/
|   `-- ViT/
`-- challenge/
    |-- challenge images/     # 5 challenge images
    `-- challenge result/     # prediction results from different methods
```

## Environment

The project was prepared with CUDA-enabled PyTorch and MMSegmentation.

```bash
conda create -n mbseg python=3.10 -y
conda activate mbseg

pip install -r requirements.txt
```

For the CUDA 12.4 environment used in our experiments, install PyTorch and MMCV before installing the remaining requirements:

```bash
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -U openmim
mim install mmcv==2.1.0
pip install -r requirements.txt
```

Main dependencies:

- PyTorch 2.6.0 with CUDA 12.4
- TorchVision 0.21.0 with CUDA 12.4
- MMCV 2.1.0
- MMEngine 0.10.7
- MMSegmentation 1.2.2
- Mamba-SSM 2.2.4
- timm, einops, transformers, OpenCV, Pillow

If your CUDA version is different, install the PyTorch/MMCV versions that match your local GPU environment.

The released inference files are intended to run from this repository directory after the dependencies are installed.

## Data

The dataset in this repository contains:

- `images/`: original RGB images
- `masks/`: semantic segmentation masks
- `.json/`: polygon annotations in LabelMe JSON format

Classes observed in the annotation files:

| ID | Class |
|---:|-------|
| 0 | background |
| 1 | algal |
| 2 | barnacle |
| 3 | composite |
| 4 | other |
| 5 | sea anemone |
| 6 | sea squirt |

The color palette used in `config.py` is:

| Class ID | RGB Color |
|---:|-----------|
| 0 | `(0, 0, 0)` |
| 1 | `(0, 255, 0)` |
| 2 | `(255, 0, 0)` |
| 3 | `(255, 255, 0)` |
| 4 | `(0, 255, 255)` |
| 5 | `(255, 0, 255)` |
| 6 | `(128, 128, 128)` |

## Inference

Run inference with:

```bash
python test.py
```

By default, `test.py` reads images from `datasets/images/`, extracts `datasets.zip` if the directory is missing, loads `MBSeg.pth`, and writes color masks to `results/MBSeg/`.

Optional arguments:

```bash
python test.py --input-dir datasets/images --output-dir results/MBSeg --device cuda:0
```

Important model settings in `config.py`:

- Crop size: `512 x 512`
- Number of classes: `7`
- Optimizer: AdamW
- Learning rate: `5e-5`
- Weight decay: `0.01`
- Max iterations: `10000`
- Validation interval: `500`
- Metrics: `mIoU` and `mDice`
- Best checkpoint selection: highest `mIoU`

## Pretrained Checkpoint

The repository includes:

```text
MBSeg.pth
```

This file can be used as a trained checkpoint for MBSeg inference. If the checkpoint is too large for direct GitHub upload, consider using Git LFS:

```bash
git lfs install
git lfs track "*.pth"
git add .gitattributes
```

## Results

The `results/` directory provides qualitative comparisons among several segmentation methods:

- MBSeg
- MambaVision
- BEiT
- ResNet-101
- Swin
- Twin
- ViT
- Ground Truth

The `challenge/` directory contains 5 challenge images and corresponding visual prediction results from the compared methods.

## Notes Before Public Release

Before uploading this repository to GitHub, please check the following items:

1. `MBSeg.py` contains the private model definition used to load `MBSeg.pth`. Keep it out of the public repository before paper acceptance. Share it privately with reviewers only if they need to reproduce inference from the checkpoint.
2. Add a `LICENSE` file if the code is intended to be reused by others.
3. If this repository accompanies a paper, add the paper title, authors, venue, and citation information once available.

## Citation

If you use this code or dataset, please cite the associated paper:
'MBSeg: A lightweight Mamba-based semantic segmentation method for biofouling severity grading toward hull cleaning robots.'

## Acknowledgements

This project builds on the PyTorch, MMSegmentation, MMEngine, MMCV, timm, and MambaVision ecosystems.
