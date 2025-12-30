# Facial Expressions: Using Ensemble Techniques for Enhanced Sentiment Analysis

[![DOI](https://zenodo.org/badge/930352173.svg)](https://doi.org/10.5281/zenodo.14845110)

## Overview
This repository provides a official **PyTorch implementation** of the paper *Facial Expressions: Using Ensemble Techniques for Enhanced Sentiment Analysis*.

## Table of Contents
- [Installation Guide](#installation-guide)
- [Model Training](#model-training)
- [Model Evaluation](#model-evaluation)
- [Ensemble Learning](#ensemble-learning)

## Installation Guide

Before training the models, clone the repository, navigate to the directory, create a **Conda environment**, and install dependencies:

### Clone the Repository

```sh
git clone https://github.com/katikapalli/ensemble-vsa.git
cd ensemble-vsa
```

### Setup Conda Environment and Install Dependencies

```sh
conda create --name ensemble_vsa python=3.10.15 -y
conda activate ensemble_vsa
pip install -r requirements.txt
```


## Model Training

We train multiple models independently and then aggregate predictions using ensemble techniques.

### Trained Models

The following models are included:

| Model         | Configuration File           | Description |
|--------------|------------------------------|-------------|
| ResNet50     | `configs/resnet.yaml`        | Deep residual network |
| VGG16        | `configs/vgg16.yaml`         | 16-layer VGG network |
| VGG19        | `configs/vgg19.yaml`         | 19-layer VGG network |
| Xception     | `configs/xception.yaml`      | Depthwise separable convolutions |
| InceptionV3  | `configs/inception.yaml`     | Multi-scale feature extraction |
| DenseNet201  | `configs/densenet.yaml`      | Densely connected network |
| Proposed DCNN| `configs/proposed_dcnn.yaml` | Custom architecture |

### Train Individual Model

```sh
python scripts/train.py --config configs/<model_config>.yaml
```

Replace `<model_config>` with the corresponding configuration file.

#### Example:
For training a **ResNet50** model:

```sh
python scripts/train.py --config configs/resnet.yaml
```

### Train All Models Sequentially 

To train all models at once:

```sh
chmod +x train_all_models.sh
./train_all_models.sh
```

This script will train all models sequentially and save checkpoints in the `checkpoints/` directory.

## Model Evaluation

Once training is complete, evaluate a model using:

```sh
python scripts/evaluate.py --config configs/<model_config>.yaml
```

This will generate:
- Classification report with precision, recall, and F1-scores
- Confusion matrix visualization
- Overall accuracy metrics

## Ensemble Learning

We employ multiple ensemble strategies to improve performance by combining predictions from multiple models.

### Prerequisites

Before running ensemble methods, ensure:
1. All models are trained and checkpoints are saved in `checkpoints/`
2. A `model_performance.json` file exists containing model accuracies

### Majority Voting

Selects the most frequent prediction among all models:

```sh
python src/ensemble/majority.py --config configs/config.yaml --use_proposed_dcnn True --num_models 5
```

**Arguments:**
- `--config`: Path to the configuration file
- `--use_proposed_dcnn`: Include Proposed DCNN model (`True`/`False`)
- `--num_models`: Number of top-performing models to use in the ensemble

### Average Voting

Computes the mean probability score across all models:

```sh
python src/ensemble/average.py --config configs/config.yaml --use_proposed_dcnn False --num_models 5
```

**Arguments:**
- `--config`: Path to the configuration file
- `--use_proposed_dcnn`: Include Proposed DCNN model (`True`/`False`)
- `--num_models`: Number of top-performing models to use in the ensemble

### Weighted Voting

Assigns optimal weights to each model based on validation performance:

```sh
python src/ensemble/weighted.py --config configs/config.yaml --use_proposed_dcnn True --num_models 5 --step 0.01
```

**Arguments:**
- `--config`: Path to the configuration file
- `--use_proposed_dcnn`: Include Proposed DCNN model (`True`/`False`)
- `--num_models`: Number of top-performing models to use in the ensemble
- `--step`: Weight precision (e.g., `0.01` for 2 decimal places, `0.1` for 1 decimal place)

**Performance Considerations:**
- `step=0.1`: Fast, suitable for initial exploration
- `step=0.01`: Balanced, recommended for most cases
- `step=0.001`: Very precise but computationally expensive


## Our Related Work

**FSTL-SA: Few-Shot Transfer Learning for Sentiment Analysis from Facial Expressions**  
Published in *Multimedia Tools and Applications*, 2024.  
[Paper Link](https://link.springer.com/article/10.1007/s11042-024-20518-y)


## Contact

For any inquiries or further discussions, feel free to contact:
- **Email**: [katikapalli.lokesh@yahoo.com](mailto:katikapalli.lokesh@yahoo.com)
- **GitHub Issues**: For technical problems or questions

---

**Note**: Some variations in results may occur compared to the paper due to implementation differences, as the method was originally developed in TensorFlow. While we have carefully reproduced the architectures and training procedures, minor variations may still arise due to random initialization and hardware differences.