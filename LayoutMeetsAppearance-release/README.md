# Layout Meets Appearance: Two Complementary Regularities for Indoor Panoramic Segmentation

Inference code and released weights for the paper accepted in *Knowledge-Based Systems*.

The model is a ConvNeXt-UNet with two light mechanisms. A **Distribution-Based Fusion
Block (DBFB)** conditions the two deepest stages on a class-density map measured once from
training data, and a **Class Assignment Block (CAB)** describes shallow features as soft
mixtures of a small set of learned class representatives. Neither mechanism adds a training
objective; together they add 0.50% parameters and 1.27% FLOPs.

## Released models

| Checkpoint | Dataset | Classes | mIoU |
|---|---|---|---|
| `s2d3d_fold1.pth` | Stanford2D3D, Fold 1, validation split | 13 | **56.97** |
| `struct3d.pth` | Structured3D, test split | 40 | **68.77** |

Both numbers are reproduced by the evaluation commands below and match the tables in the
paper.

## Weights

The two checkpoints are about 390 MB each, so they are not stored in this repository.
Download them from

> **[Baidu Cloud link to be added]**

and place them next to `infer.py`:

```
LayoutMeetsAppearance-release/
├── s2d3d_fold1.pth
├── struct3d.pth
├── infer.py
├── assets/
│   ├── distribution_s2d3d_fold1.npy
│   └── distribution_struct3d.npy
└── networks/
```

The two `.npy` files are the class-density maps, one 128x256xC array per dataset. They are
part of the input to the network, so they must be present.

## Installation

```bash
conda create -n layout python=3.11
conda activate layout
pip install -r requirements.txt
```

Tested with PyTorch 2.4.0 and CUDA 12.1 on a single TITAN RTX (24 GB). Inference needs
about 1.5 GB of GPU memory.

## Inference

```bash
# segment one panorama
python infer.py --image path/to/pano.png --dataset s2d3d --out pred.png

# also print the per-class IoU against a ground truth class-index map
python infer.py --image path/to/pano.png --dataset s2d3d --gt path/to/pano_idx.png
```

`--dataset struct3d` selects the 40-class model. Input panoramas are resized to 512x1024
and normalised with the ImageNet statistics.

### About the ground truth

`--gt` expects a map whose pixel value is already the class index, with 255 marking pixels
to ignore. The label maps shipped with Stanford2D3D and Structured3D encode the class in
the green and blue channels, so they have to be decoded first. The decoding table lives in
the dataset release rather than in this repository.

## Evaluating the released checkpoints

The numbers in the table above were produced by running the model over the full split and
averaging the IoU of all classes present in the ground truth. In our runs the command

```bash
python infer.py --image <pano> --dataset s2d3d --gt <decoded map>
```

aggregated over the 373 validation panoramas of Fold 1 gives 56.97 mIoU, and the same
procedure over the Structured3D test list gives 68.77 mIoU.

## Citation

```bibtex
@article{layoutmeetsappearance2026,
  title  = {Layout Meets Appearance: Two Complementary Regularities for Indoor Panoramic Segmentation},
  author = {Li, Jianfeng and others},
  journal = {Knowledge-Based Systems},
  year   = {2026}
}
```

## License

MIT for the code. The weights follow the licence of the datasets they were trained on.
