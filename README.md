# KSE-2023

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/ResNet--101-58A6FF?style=flat-square" alt="ResNet-101" />
  <img src="https://img.shields.io/badge/IEEE%20KSE-2023-00629B?style=flat-square" alt="IEEE KSE 2023" />
</p>

Deep learning object detection and pixel-level recognition framework built around a **ResNet-101** backbone with dual **PyTorch** and **TensorFlow** model implementations, multi-scale (`msc`) training support, and dataset/visualization utilities.

---

## Publication & Dataset Context

This codebase supports the **VehiDE** research published at **IEEE KSE 2023**:

- **Title**: *"VehiDE Dataset: New dataset for Automatic vehicle damage detection in Car insurance"*
- **Venue**: *15th International Conference on Knowledge and Systems Engineering (IEEE KSE)*, Sep 2023
- **DOI**: [https://doi.org/10.1109/KSE59128.2023.10299490](https://doi.org/10.1109/KSE59128.2023.10299490)
- **Dataset Highlights**: 13,945 high-resolution images with 32,000+ annotations spanning 8 vehicle damage categories for automated car insurance inspection.
- **Related Pipeline**: [`CarInspectionDamage`](https://github.com/christopherohit/CarInspectionDamage)

```bibtex
@inproceedings{huynh2023vehide,
  title={VehiDE Dataset: New dataset for Automatic vehicle damage detection in Car insurance},
  author={Huynh, Nhan and others},
  booktitle={2023 15th International Conference on Knowledge and Systems Engineering (KSE)},
  year={2023},
  month={sep},
  organization={IEEE},
  doi={10.1109/KSE59128.2023.10299490}
}
```

---

## Architecture Overview

```mermaid
flowchart LR
    A["Input Dataset<br/>(./dataset/train.txt &amp; val.txt)"] --> B["Pre-processing &amp; Utils<br/>(src/utils/adjust.py, labels.py)"]
    B --> C["Backbone Feature Extractor<br/>(src/backbone/resnet101.py)"]
    C --> D["PyTorch Model<br/>(src/model/pytorch/resnet.py)"]
    C --> E["TensorFlow / DeepLab-ResNet<br/>(src/model/tensor/ &amp; tensor_v1/)"]
    D --> F["Evaluation &amp; Visualization<br/>(calculate.py, visualize.py)"]
    E --> F
```

---

## Repository Structure

```text
KSE-2023/
├── src/
│   ├── backbone/
│   │   └── resnet101.py           # ResNet-101 backbone architecture
│   ├── model/
│   │   ├── pytorch/
│   │   │   ├── layers/            # Custom PyTorch network layers
│   │   │   └── resnet.py          # PyTorch ResNet model definition
│   │   ├── tensor/
│   │   │   ├── utils/             # TensorFlow model helpers
│   │   │   ├── main.py            # CLI flags & training/validation entry point
│   │   │   ├── main_msc.py        # Multi-scale training entry point
│   │   │   ├── model.py           # Core TensorFlow model
│   │   │   ├── model_msc.py       # Multi-scale TensorFlow model
│   │   │   ├── network.py         # Network graph definitions
│   │   │   └── plot_training_curve.py
│   │   └── tensor_v1/             # TensorFlow v1 compatibility variant & utils_v1/
│   └── utils/
│       ├── adjust.py
│       ├── calculate.py
│       ├── labels.py
│       ├── layers.py
│       ├── utils.py
│       └── visualize.py
├── tree_report.txt
└── README.md
```

---

## Usage Notes

1. Prepare training and validation split lists (default paths expected by `src/model/tensor/main.py`: `./dataset/train.txt` and `./dataset/val.txt`) and pretrained backbone weights (`--pretrain_file`).
2. Run the TensorFlow single-scale or multi-scale pipeline from `src/model/tensor/` (or `src/model/tensor_v1/`):

```bash
python src/model/tensor/main.py --encoder_name res101 --num_steps 20000 --learning_rate 2.5e-4
```

Key configurable flags in `main.py`:
- `--encoder_name`: backbone encoder (`deeplab`, `res101`, or `res50`)
- `--num_steps`, `--save_interval`, `--valid_step`, `--test_step`
- `--data_list`, `--valid_data_list`, `--pretrain_file`, `--out_dir`
