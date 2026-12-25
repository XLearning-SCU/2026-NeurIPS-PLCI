# Robust Multi-view Clustering against Imperfect Information

This repository provides the official PyTorch implementation of PLCI for the following paper.

> Zhichao Huang, Haochen Zhou, Hao Wang, Mouxing Yang, Xi Peng,<br>
> *Robust Multi-view Clustering against Imperfect Information*, NeurIPS 2026. 👉 [[Paper]](https://openreview.net/forum?id=1FPjSicyVu) [[Conference Page]](https://nips.cc/virtual/2026/loc/sydney/poster/156004)

## Introduction

- Real-world multi-view data often suffer from **imperfect information**, where **Incomplete Views (IV)** and **Noisy Correspondences (NC)** coexist. The counterpart of an anchor instance may be unavailable or unreliable.
- We propose **Posterior-guided Latent Counterpart Inference (PLCI)**, a unified framework that models the desired cross-view counterpart as a latent variable. PLCI combines **instance-level reliability estimation** with **prototype-level semantic transport** to infer its posterior distribution, providing reliable counterpart targets for learning from both mismatched pairs and incomplete instances.
- Experiments on **six multi-view datasets** against **10 state-of-the-art methods** demonstrate the effectiveness of PLCI under imperfect information. PLCI can also be incorporated into existing multi-view clustering methods to improve their robustness.

![Overview of PLCI](figures/framework.png)

## Requirements

We used Python 3.11.14 and PyTorch 2.5.1 with CUDA 12.4. See [requirements.txt](requirements.txt) for the package versions.

Clone the repository and enter the project directory.

```bash
git clone https://github.com/XLearning-SCU/2026-NeurIPS-PLCI.git
cd 2026-NeurIPS-PLCI
```

From the project root, create a Conda environment and install the dependencies.

```bash
conda create -n plci python=3.11.14 pip -y
conda activate plci

python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Configuration

PLCI reads the original `.mat` files directly from [data/](data/). The YAML files in [config/](config/) define the network architecture and hyperparameters for each dataset. Values in the YAML file passed through `--config_file` override matching command-line arguments. The scripts use a confidence threshold of 0.9 only for the auxiliary training loss.

## Usage

Select an available GPU with `CUDA_VISIBLE_DEVICES`. To run all five datasets at IIR 0, 0.2, 0.5 and 0.8, use the following command.

```bash
bash script/run.sh all all
```

To run one dataset or one setting, use any of these examples.

```bash
bash script/Scene15.sh
bash script/LandUse21.sh
bash script/run.sh Reuters
bash script/run.sh CCV20 0.5
bash script/run.sh HandWritten 0.8
```

The launcher runs settings sequentially and sets both the missing rate and the noisy correspondence ratio to the selected IIR. It runs each setting five times and evaluates each run at epoch 200. Logs and results are saved under `results/`.

## Citation

If you use PLCI in your research, please cite our paper.

```bibtex
@inproceedings{huang2026robust,
  title={Robust Multi-view Clustering against Imperfect Information},
  author={Huang, Zhichao and Zhou, Haochen and Wang, Hao and Yang, Mouxing and Peng, Xi},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
}
```
