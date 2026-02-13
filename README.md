# DHNet

Few-shot 3D point cloud classification framework built on hyperbolic prototype networks and strong point cloud backbones.

This repository contains the code used for our experiments on few-shot learning with 3D point clouds. The core idea is to combine:

- a powerful backbone for point cloud representation learning (e.g. [point2vec](point2vec_main/README.md)),
- hyperbolic prototype-based metric learning (`hyperProtoNet`),
- and several metric-based baselines (ProtoNet, RelationNet, MetaOpt, CIA, etc.).

The code supports common 3D datasets such as ModelNet40, ScanObjectNN and ShapeNet-based splits in a cross-validation few-shot setting.

> Note: Large dataset files (`*.h5`) are **not** included in this repository. You need to download and preprocess them yourself (see the dataset section below).

---

## Repository Structure

- `main.py`  
  Entry point for training and evaluation in the few-shot setting. Handles argument parsing, logging, TensorBoard, and cross-validation loops.

- `model/`  
  Neural network components:
  - `backbone/` – point cloud backbones (PointNet-style, DGCNN-style, multi-view fusion, point2vec-based backbone, etc.).
  - `fs_module/` – few-shot heads:
    - `hyperProtoNet.py` – hyperbolic prototype network used in DHNet.
    - `protonet*.py`, `relationnet.py`, `MetaOpt.py`, `CIA.py` – baseline few-shot methods.
  - `network.py` – wrapper that combines a backbone with a chosen few-shot head into `fs_network`.

- `Dataloader/`  
  Few-shot dataloaders and cross-validation splits for:
  - ModelNet40 variants
  - ScanObjectNN
  - ShapeNet-based datasets.

- `MSPCT1/`  
  PCT-based point cloud network and utilities. Used as an additional baseline and for data utilities on classic 3D datasets.

- `point2vec_main/`  
  Third-party code of **point2vec** for self-supervised representation learning on point clouds. Contains its own `README.md`, `requirements.txt` and training scripts.

- `hyptorch/`, `manifolds/`  
  Hyperbolic geometry tools (Poincaré ball, distance, exponential / logarithmic maps) used by `hyperProtoNet`.

- `util/`  
  Utility functions (distance computation, logging helpers, accuracy calculation, visualization utilities, etc.).

---

## Requirements

The project was developed with a PyTorch + CUDA environment similar to the one used by `point2vec`. A typical setup is:

- Python ≥ 3.9
- PyTorch (with CUDA support) – version compatible with your GPU and driver
- CUDA 11.x and cuDNN (optional but recommended for GPU training)

Python packages (non-exhaustive):

- `numpy`, `scipy`, `tqdm`, `pyyaml`
- `tensorboard`
- `matplotlib`, `scikit-learn`
- `h5py`

### Install dependencies

Create and activate a virtual environment first (e.g. with Conda), then run:

```bash
cd DHNet_repo

# 1) Install dependencies required by point2vec
cd point2vec_main
pip install -U pip wheel
pip install -r requirements.txt

# 2) Install additional dependencies used by DHNet
cd ..
pip install numpy scipy tqdm pyyaml tensorboard matplotlib scikit-learn h5py
```

You may need to adjust the PyTorch / CUDA versions according to your hardware. Please refer to the official PyTorch installation instructions if needed.

---

## Datasets

The repository expects preprocessed 3D point cloud datasets stored in local folders. Large `.h5` files are intentionally **not** tracked by Git.

Supported datasets include:

- **ShapeNet-based few-shot splits** (e.g. `ShapeNet70`)
- **ModelNet40** and variants
- **ScanObjectNN**

Data loading is implemented in:

- `Dataloader/*.py`
- `MSPCT1/data_utils/*.py`

You need to:

1. Download the original datasets (ModelNet40, ScanObjectNN, ShapeNet, etc.) from their official sources.
2. Use the scripts in `Dataloader/` and `MSPCT1/data_utils/` to convert them into the required `.h5` format and few-shot cross-validation splits.
3. Set `--data_path` when running `main.py` to point to the root folder of the processed dataset (e.g. `/path/to/ShapeNet70`).

The exact path layout should match what is expected in the corresponding dataloader (see `Dataloader/*.py` for details).

---

## Training and Evaluation

The main script is `main.py`. It supports different datasets, backbones and few-shot heads via command-line arguments.

### Common arguments

- `--dataset`  
  Dataset name. Examples: `ShapeNet70`, `ModelNet40`, `ScanObjectNN`, `ScanObjectNN_PB`, etc.

- `--data_path`  
  Filesystem path to the processed dataset folder.

- `--fs_head`  
  Few-shot head to use. Options (see `model/network.py`):
  - `hyperproto` (hyperbolic prototype network – DHNet)
  - `MetaOpt`
  - `protonet`, `ori_protonet`, `protonet_top`
  - `CIA`
  - `relationnet`

- `--backbone`  
  Point cloud backbone. Options:
  - `point2vec_main` (point2vec-based backbone)
  - `dgcnn`, `dgcnn_normal`, `ori_dgcnn`
  - `pointAndview` (point cloud + multi-view fusion)
  - `view`

- Few-shot configuration:
  - `--k_way` – number of classes per episode (default `5`)
  - `--n_shot` – number of support samples per class (e.g. `1` or `5`)
  - `--query` – number of query samples per class

- Cross-validation:
  - `--fold` – which fold to use (default `1`)

- Optimization and geometry:
  - `--epochs`, `--lr`, `--gamma`, `--decay_ep`
  - `--c` – curvature parameter for the hyperbolic model

Run `python main.py --help` to see all options.

### Example: 5-way 5-shot training on ShapeNet70 with DHNet

```bash
python main.py \
  --train \
  --dataset ShapeNet70 \
  --data_path /path/to/ShapeNet70 \
  --fs_head hyperproto \
  --backbone point2vec_main \
  --k_way 5 \
  --n_shot 5 \
  --query 10 \
  --fold 1 \
  --device cuda \
  --epochs 20
```

During training:

- Logs are written to `Exp_CrossVal/<fs_head>/<dataset>_fold_<fold>/<few-shot-config>/accuracy.log`.
- TensorBoard logs are stored under `Exp_CrossVal/.../TB`.
- The best model checkpoint (`best.pth`) is saved under `Exp_CrossVal/.../pth_file`.

### Example: evaluation only

To run evaluation using the same configuration (without further training):

```bash
python main.py \
  --dataset ShapeNet70 \
  --data_path /path/to/ShapeNet70 \
  --fs_head hyperproto \
  --backbone point2vec_main \
  --k_way 5 \
  --n_shot 5 \
  --query 10 \
  --fold 1 \
  --device cuda
```

`main.py` will load the saved checkpoint from the corresponding `Exp_CrossVal/.../pth_file` folder and report the few-shot accuracy.

---

## Using point2vec as Backbone

The recommended backbone for DHNet is the point2vec-based classifier from `point2vec_main`. To use it effectively:

1. Follow the instructions in [`point2vec_main/README.md`](point2vec_main/README.md) to:
   - pre-train point2vec on ShapeNet,
   - and optionally fine-tune on downstream tasks.
2. Make sure the corresponding checkpoints are available and configured as expected by `Point2VecClassification` (see `point2vec_main/point2vec/models/classification.py`).
3. Set `--backbone point2vec_main` when running `main.py` as shown in the examples above.

If you prefer classic backbones (e.g. DGCNN), you can set `--backbone dgcnn` instead.

---

## Logging and Visualization

- **Accuracy / loss**  
  Stored in `Exp_CrossVal/.../accuracy.log` and TensorBoard logs.

- **Confusion matrices**  
  Saved together with the best checkpoint (`best.pth`) for later analysis.

- **Feature visualization**  
  `hyperProtoNet` contains optional functions (`start_tsne`, `start_heatmap`) for visualizing embeddings and class similarities using t-SNE and heatmaps (paths inside these functions may need to be adapted to your local filesystem).

---

## License

This repository contains third-party code (e.g. point2vec) which is released under its own license. Please check the corresponding `LICENSE` files in subdirectories (such as `point2vec_main/LICENSE`) before using the code in your own projects.

Unless otherwise noted, the code in this repository is for research and educational purposes.

---

## Acknowledgements

This project builds upon the following open-source efforts:

- [point2vec](https://github.com/kabouzeid/point2vec) for self-supervised point cloud representation learning.
- Hyperbolic neural network components inspired by existing libraries (see `hyptorch` and `manifolds`).

If you find this repository useful in your research, please consider citing the corresponding paper and the original point2vec work.
