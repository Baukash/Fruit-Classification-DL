# Fruit Classification Using Deep Learning

**Course:** CSCI1409 — Deep Learning Final Project  
**Project option:** Option A — Image Classification  
**Framework:** PyTorch  
**Project status:** Experiments completed

## 1. Project Overview

This project investigates how well deep learning models classify fruit in real-world smartphone photographs. It compares a custom convolutional neural network (CNN) trained from scratch with pretrained ResNet18 models. It also examines data augmentation and the difference between performance on the public training/validation dataset and an independently collected test set.

The five target classes are **Apple, Banana, Grape, Kiwi, and Orange**.

## 2. Datasets

### Training and validation data

Training and validation use the public **Fruits-360** dataset, with the selected five classes prepared for this project. The training and validation DataLoaders used in the experiments contained 15,740 and 7,875 images, respectively.

- Dataset: Fruits-360
- Source: Kaggle Fruits-360 dataset
- Dataset page / exact version: https://www.kaggle.com/datasets/moltean/fruits
- The public training dataset is not duplicated in this repository; attach/download the dataset separately when reproducing the notebook.

### Independent test data

The independent test set contains **150 original smartphone photographs**, collected and manually labeled for this project. It contains 30 images per class.

| Class | Images |
|---|---:|
| Apple | 30 |
| Banana | 30 |
| Grape | 30 |
| Kiwi | 30 |
| Orange | 30 |
| **Total** | **150** |

The photographs represent several conditions:

| Photography condition | Images |
|---|---:|
| Clean background | 40 |
| Noisy background | 35 |
| Different distances | 25 |
| Bad lighting or partial visibility | 25 |
| Peeled or sliced | 25 |
| **Total** | **150** |

The independent test set was kept separate from model training and validation and was used for final evaluation. It was not used for gradient updates or checkpoint selection.

## 3. Models and Experimental Design

The project includes eight completed experiments:

| Experiment | Model | Seed | Data augmentation |
|---|---|---:|---|
| EXP-01 | Baseline CNN | 42 | No |
| EXP-02 | Baseline CNN | 123 | No |
| EXP-03 | Baseline CNN | 2026 | No |
| EXP-04 | Baseline CNN | 42 | Yes |
| EXP-05 | Frozen ResNet18 | 42 | No |
| EXP-06 | Fine-tuned ResNet18 | 42 | No |
| EXP-07 | Fine-tuned ResNet18 | 123 | No |
| EXP-08 | Fine-tuned ResNet18 | 2026 | No |

- **Baseline CNN:** a custom CNN trained from scratch.
- **CNN with augmentation:** the same CNN trained with stochastic data augmentation.
- **Frozen ResNet18:** a pretrained ResNet18 feature extractor with a trainable five-class classification head.
- **Fine-tuned ResNet18:** a pretrained ResNet18 adapted to the five fruit classes by training the network parameters.

The Baseline CNN and Fine-tuned ResNet18 were each evaluated across three random seeds. The augmentation and Frozen ResNet18 experiments were each run with seed 42; their results are single-run results and should not be interpreted as multi-seed averages.

## 4. Independent Test Results

The primary metric is **Macro-F1**, because it gives equal importance to each fruit class. Accuracy is also reported.

| Experiment | Model | Test accuracy | Test Macro-F1 |
|---|---|---:|---:|
| EXP-01 | Baseline CNN, seed 42 | 0.220 | 0.121 |
| EXP-02 | Baseline CNN, seed 123 | 0.160 | 0.088 |
| EXP-03 | Baseline CNN, seed 2026 | 0.213 | 0.119 |
| **Baseline mean** | **3 seeds** | **0.198** | **0.109** |
| EXP-04 | Baseline CNN with augmentation, seed 42 | 0.253 | 0.173 |
| EXP-05 | Frozen ResNet18, seed 42 | **0.400** | **0.285** |
| EXP-06 | Fine-tuned ResNet18, seed 42 | 0.307 | 0.180 |
| EXP-07 | Fine-tuned ResNet18, seed 123 | 0.307 | 0.206 |
| EXP-08 | Fine-tuned ResNet18, seed 2026 | 0.293 | 0.169 |
| **Fine-tuned mean** | **3 seeds** | **0.302** | **0.185** |

### Main observations

1. The three-seed Fine-tuned ResNet18 mean Macro-F1 (0.185) is higher than the three-seed Baseline CNN mean (0.109), an absolute difference of 0.076.
2. The Frozen ResNet18 achieved the highest single-run independent test result (accuracy 0.400, Macro-F1 0.285). Since it was evaluated with only one seed, this is an observed single-run result, not evidence of statistically reliable superiority.
3. The augmentation experiment achieved a higher single-run Macro-F1 than the unaugmented Baseline CNN with seed 42 (0.173 versus 0.121).
4. Validation performance was close to perfect, while independent test performance was substantially lower. This indicates a significant generalization gap. A difference between the Fruits-360 images and real smartphone photographs (domain shift) is a plausible contributing factor.

## 5. Error and Robustness Analysis

The project includes:

- Confusion matrices and per-class precision, recall, and F1-scores.
- Analysis of misclassified independent-test images.
- Grouping of errors by photography condition.
- Comparison of performance across clean backgrounds, noisy backgrounds, different distances, poor lighting/partial visibility, and peeled or sliced fruit.
- Analysis of prediction confidence, including incorrect predictions made with high confidence.

These analyses show that the models can be overconfident on unfamiliar real-world images. The independent test results therefore provide a more realistic assessment of generalization than validation metrics alone.

## 6. Repository Structure

```text
Fruit-Classification/
├── README.md
├── requirements.txt
├── deeplearningfruitclassifierproject.ipynb
├── .gitignore
├── histories/
├── logs/
├── plots/
├── predictions/
├── results/
└── Test Dataset/
    ├── Apple/
    ├── Banana/
    ├── Grape/
    ├── Kiwi/
    └── Orange/
```

The test-image folders may contain subfolders for the photography conditions. The eight trained model checkpoint files (`.pth`) are hosted separately on Google Drive because of their size.

**Model checkpoints:** [ADD THE GOOGLE DRIVE FOLDER LINK; set access to Anyone with the link — Viewer]

## 7. Reproducibility

The repository includes the notebook, experiment histories, experiment log, plots, result tables, and saved predictions. To reproduce the experiments:

1. Set up a Python environment and install the dependencies listed in `requirements.txt`.
2. Make the Fruits-360 training/validation dataset available to the notebook using the documented Kaggle dataset source.
3. Make the independent test dataset available at the path expected by the notebook, or update the dataset path configuration.
4. Run the notebook cells in order.
5. For inference only, load a selected `.pth` checkpoint and use the same class order and preprocessing used during training.

The experiments use random seeds `42`, `123`, and `2026` where indicated in the experiment table. The independent test set must remain separate from training, validation, hyperparameter tuning, and checkpoint selection.

## 8. Limitations

- The independent test set contains 150 images, with 30 images per class; a larger and more diverse test set would provide stronger evidence.
- The Frozen ResNet18 and augmentation comparisons are single-seed experiments.
- Near-perfect validation results did not transfer to the independent smartphone-photo test set.
- Domain shift is a plausible explanation for the generalization gap, but this project does not establish it as the only cause.
- Exact and near-duplicate checks do not, by themselves, prove that every physical fruit instance is independent across all dataset splits.

## 9. AI Use Disclosure

AI assistance was used for explanations, debugging support, code suggestions, and documentation feedback. I ran and reviewed the code, collected and labeled the independent test photographs, checked the experimental outputs, and am responsible for the analysis and conclusions.

## 10. Links

- **GitHub repository:** https://github.com/Baukash/Fruit-Classification-DL
- **Trained model checkpoints:** https://drive.google.com/drive/folders/1j7amN5phOB7_NLy52QqnH_5H5lzJspCJ?usp=sharing
- **Fruits-360 dataset source:** https://www.kaggle.com/datasets/moltean/fruits
