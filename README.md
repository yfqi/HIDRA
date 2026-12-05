# HIDRA

Official implementation of **HIDRA: Hierarchical Dual-Routing Attention for Replay-Free Lifelong Imitation Learning** — NeurIPS 2026.

[![arXiv](https://img.shields.io/badge/arXiv-2603.10929-b31b1b.svg)]([https://arxiv.org/abs/2603.10929](https://arxiv.org/abs/2610.36374))

<p align="center">
  <img src="./teaser.png" width="100%">
</p>

## Installation

This repository is built upon [DMPEL](https://github.com/HarryLui98/DMPEL) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Please follow the official DMPEL installation instructions to set up conda environment and LIBREO for datasets.

Download the `libero/libero` directory from our [MLR-IFA repository](https://github.com/yfqi/lifelong_mlr_ifa/tree/main/libero/libero) and place it under the `libero/` directory of this repository.

## Pretrained Model

Download the pretrained multitask model ([pretrained.pth](https://huggingface.co/fqno/lifelong_HIDRA/resolve/main/pretrained.pth)) from [Hugging Face](https://huggingface.co/fqno/lifelong_HIDRA).

## Lifelong Imitation Learning

Before running the experiments, configure the dataset path, pretrained model path, and output directory according to your environment.

### Run with Slurm

```bash
BENCHMARK_NAME=libero_object \
DATASET_DIR=/path/to/datasets \
PRETRAIN_MODEL=/path/to/pretrained.pth \
EXP_DIR=./experiments/libero_object \
sbatch run_hidra.sbatch
```

### Run without Slurm

```bash
export LIBERO_CONFIG_PATH="$PWD"
export PYTHONPATH="$PWD:$PYTHONPATH"

torchrun --nproc_per_node=1 \
    libero/lifelong/main.py \
    seed=100 \
    benchmark_name=libero_object \
    policy=bc_foundation_hidra_policy \
    lifelong=hidra \
    folder=/path/to/datasets \
    bddl_folder=./libero/libero/bddl_files \
    init_states_folder=./libero/libero/init_files \
    pretrain_model_path=/path/to/pretrained.pth \
    exp=./experiments/libero_object
```

## Citation

If you find our work useful, please consider citing:

```bibtex
@article{yu2026hidra,
  title={HIDRA: Hierarchical Dual-Routing Attention for Replay-Free Lifelong Imitation Learning},
  author={Yu, Fanqi and Tiezzi, Matteo and Beyan, Cigdem and Apicella, Tommaso and Murino, Vittorio},
  journal={arXiv preprint arXiv:2610.36374},
  year={2026}
}
```

## Acknowledgements

We thank the authors of DMPEL and LIBERO for making their code publicly available.
