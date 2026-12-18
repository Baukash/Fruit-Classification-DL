# Fruit Classification Using Deep Learning

**CSCI1409 — Deep Learning Final Project**  
**Option A:** Image Classification · **Framework:** PyTorch

![Classes](https://img.shields.io/badge/Classes-5-green) ![Test images](https://img.shields.io/badge/Test%20images-150-blue) ![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C) ![Status](https://img.shields.io/badge/Status-In%20progress-yellow)

## Project Overview

This project investigates deep learning approaches to classifying five common fruits from photographs. It compares a custom convolutional neural network (CNN) with pretrained ResNet18 models and examines the effect of data augmentation on classification performance and generalization to real-world images.

## Fruit Classes

| Class ID | Class | Independent test images |
|:---:|---|---:|
| 0 | Apple | 30 |
| 1 | Banana | 30 |
| 2 | Grape | 30 |
| 3 | Kiwi | 30 |
| 4 | Orange | 30 |
| | **Total** | **150** |

## Datasets

### Training and Validation

Publicly available image datasets will be used for training and validation. Dataset selection and preparation will consider class coverage, image diversity, label accuracy, class imbalance, licensing, duplicate images, and potential data leakage. The selected sources, versions, and final split sizes will be documented once finalized.

### Independent Test Dataset

The test dataset contains 150 original smartphone photographs collected and manually labeled by the student. Each class contains 30 images representing different real-world conditions.

| Photography condition | Images per class | Total |
|---|---:|---:|
| Clean background | 8 | 40 |
| Noisy background | 7 | 35 |
| Different distances | 5 | 25 |
| Bad lighting or partial visibility | 5 | 25 |
| Peeled or sliced | 5 | 25 |
| **Total** | **30** | **150** |

The independent test set is reserved exclusively for final evaluation and will not be used for training, validation, hyperparameter tuning, or checkpoint selection.

## Repository Structure

```text
.
├── README.md
└── Test Data Set/
    ├── Apple/
    ├── Banana/
    ├── Grape/
    ├── Kiwi/
    └── Orange/
```

Each fruit directory contains the following subdirectories:

```text
Fruit/
├── Bad_Light_or_Partly_Visible/
├── Clean_Background/
├── Diff_Dist/
├── Noisy_Background/
└── Peeled_or_Sliced/
```

## Experimental Design

| Model / experiment | Description |
|---|---|
| Baseline CNN | Custom CNN trained from scratch without data augmentation. |
| CNN with augmentation | The same CNN trained with data augmentation to assess its effect. |
| Frozen ResNet18 | Pretrained ResNet18 with frozen feature extraction layers and a trainable classification head. |
| Fine-tuned ResNet18 | Pretrained ResNet18 adapted to the five-class classification task through fine-tuning. |

The main model comparison will use three random seeds (`42`, `123`, `2026`). Models will be compared using consistent data splits and evaluation procedures.

## Evaluation

**Macro F1-score** is the primary evaluation metric. The evaluation will also include accuracy, per-class precision, recall and F1-score, confusion matrices, training and validation learning curves, and qualitative analysis of at least ten misclassified test images, where available.

## Data Integrity and Reproducibility

- Keep the independent test set fixed before training begins.
- Keep photographs of the same physical object within the same dataset split.
- Investigate exact and near-duplicate images before training.
- Apply stochastic data augmentation only to training images.
- Select model checkpoints and tune hyperparameters using validation data only.
- Record dataset sources, versions, preprocessing, hyperparameters, random seeds, and experiment results, including unsuccessful runs.
- Save final model predictions and provide a reproducible inference example.

## Project Status