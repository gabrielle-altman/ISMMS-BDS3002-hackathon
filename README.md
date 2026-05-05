# Mammography Patch Classification with a DenseNet121 Ensemble

A deep-learning classifier for screening mammography image patches, built by team REvoLUtionary for the *BDS 3002 Machine Learning for Biomedical Data Science Hackathon* at the Icahn School of Medicine at Mount Sinai. The model classifies a cropped image patch into one of five categories — background, benign calcification (`calc_ben`), malignant calcification (`calc_mal`), benign mass (`mass_ben`), or malignant mass (`mass_mal`) — using transfer learning from DenseNet121 and a 10-model soft-voting ensemble.

## Background

Mammography is the primary screening tool for breast cancer, but reading mammograms accurately is hard: lesions vary in shape, size, and contrast, and the line between benign and malignant findings is often subtle. Automated patch-level classifiers can serve as a second reader, flagging suspicious regions for radiologist review and reducing variability across screenings. The approach in this project is informed by Shen *et al.* 2019 [1], which demonstrated that deep learning can match radiologists on mammography screening tasks and which the course instructor recommended as background reading.

The implementation uses transfer learning to adapt a model pretrained on ImageNet to the mammography domain, despite the substantial visual gap between natural images and grayscale radiographs. A 10-model ensemble combines the predictions of independently trained DenseNet121 models to improve generalization on held-out data.

## Approach

### Architecture

DenseNet121 pretrained on ImageNet, with the final fully connected layer replaced for 5-class classification. DenseNet was chosen after benchmarking against ResNet-18, ResNet-50, and Inception-v3 — it matched ResNet's accuracy with fewer parameters and faster training.

### Two-stage transfer learning

1. **Stage 1 — Train classifier head only.** Freeze the DenseNet backbone and train only the new fully connected layer at a high learning rate (0.01) for 10 epochs. This adapts the classifier to the mammography classes while preserving ImageNet features.
2. **Stage 2 — Fine-tune the full network.** Unfreeze all layers and train end-to-end at a lower learning rate (0.001) for up to 60 epochs with `ReduceLROnPlateau` and early stopping. This fine-tunes earlier layers for mammography-specific features (texture, microcalcifications) that differ from natural images.

### Class imbalance

The training set is heavily skewed toward the `background` class. We use PyTorch's `WeightedRandomSampler` with weights inversely proportional to class counts to oversample minority classes within each batch.

### Data augmentation

Applied to the training set only:

- Random horizontal and vertical flipping
- Random rotation (up to 25°)
- Random affine transformations (shear up to 10°, scale 0.8–1.2)
- Per-channel normalization with ImageNet statistics

### Ensemble strategy

200 models were trained with different random train/val/test splits and varying early-stopping patience (7 or 8). The 10 best-performing on the held-out test set were selected for the ensemble. Two voting strategies are implemented:

- **Hard voting:** the most common class prediction across the 10 models.
- **Soft voting:** the softmax probabilities are summed across models, and the class with the highest sum is the prediction.

Soft voting performed better on the public leaderboard and is the final reported method.

### Hyperparameters

| Setting | Value |
|---|---|
| Optimizer | SGD |
| Momentum | 0.9 |
| Weight decay | 1e-4 |
| Stage 1 learning rate | 0.01 |
| Stage 2 learning rate | 0.001 |
| LR scheduler | `ReduceLROnPlateau`, patience = 4, factor = 0.1 (stage 1) / 0.5 (stage 2) |
| Early stopping patience | 7 or 8 epochs |
| Batch size | 64 |
| Train / val / test split | 70 / 20 / 10 (random per run) |

## Results

Best individual DenseNet121 model: ~76% accuracy on the held-out leaderboard. The 10-model soft-voting ensemble improved on this further, with a final accuracy of 79.7% on the held-out leaderboard. Our team finished in 3rd place in the hackaton. Full results, model comparisons (ResNet-18, ResNet-50, Inception-v3), and discussion are in `REvoLUtionary_Hackathon_writeup.docx`.

## Repository structure

```
mammography-ensemble/
├── README.md
├── requirements.txt                        # Dependencies
├── REvoLUtionary_Hackathon_writeup.docx    # Full project write-up
├── train.py                                # Train one DenseNet121 model
└── ensemble_predict.py                     # Run soft + hard voting on N trained models
```

## Data

The dataset is from the *Mammography Image Patch Classification 2023* Kaggle competition [2] organized by Dr. Li Shen at ISMMS. Each sample is a single-channel grayscale patch with a label in `{background, calc_ben, calc_mal, mass_ben, mass_mal}`. The image data are derived from the CBIS-DDSM dataset [4], an updated subset of the original DDSM dataset [3]. The data is not redistributed in this repo.

Expected directory layout:

```
data/
├── train.csv         # columns: id, filename, label
├── test.csv          # columns: id, filename  (no labels)
├── train_imgs/
└── test_imgs/
```

## Running

### Train a single model

```bash
python train.py <prefix> <lr_patience> <es_patience> <model_number> [options]
```

Required arguments:

- `prefix` — used in all output filenames
- `lr_patience` — patience (epochs) for `ReduceLROnPlateau` (writeup used 4)
- `es_patience` — patience (epochs) for early stopping (writeup used 7 or 8)
- `model_number` — identifier for this run within an ensemble

Optional arguments (defaults reproduce the final model from the writeup):

- `--data-dir DIR` — directory with `train.csv`, `test.csv`, `train_imgs/`, `test_imgs/` (default: `./data`)
- `--plot-dir DIR` — directory for training-curve plots (default: `./plots`)
- `--stage1-lr 0.01` — learning rate for the FC-head-only stage
- `--stage2-lr 0.001` — learning rate for the full fine-tune stage
- `--stage1-epochs 10` / `--stage2-epochs 60`
- `--batch-size 64`
- `--lr-factor-stage1 0.1` / `--lr-factor-stage2 0.5` — LR drop factors per stage
- `--es-min-delta 0.01` — minimum increase in val loss counted as "no improvement"

Example:

```bash
python train.py densenet_run 4 8 1 --data-dir ./data
```

This saves `densenet_run_alllayers_1_best_model.pt` (the final fine-tuned checkpoint) along with per-epoch training history and visualization PDFs.

### Generate ensemble predictions

```bash
python ensemble_predict.py <prefix> --checkpoints CKPT [CKPT ...] [--data-dir DIR]
```

The number of checkpoints is variable. Pass any number of trained `.pt` files. Both hard-voting and soft-voting prediction CSVs are written to the working directory.

Example with 10 checkpoints:

```bash
python ensemble_predict.py final_ensemble \
    --checkpoints \
        run_alllayers_126_best_model.pt \
        run_alllayers_8_best_model.pt \
        run_alllayers_144_best_model.pt \
        run_alllayers_13_best_model.pt \
        run_alllayers_56_best_model.pt \
        run_alllayers_6_best_model.pt \
        run_alllayers_7_best_model.pt \
        run_alllayers_124_best_model.pt \
        run_alllayers_9_best_model.pt \
        run_alllayers_42_best_model.pt
```

### Training the ensemble in bulk

The original ensemble was trained as 200 jobs on the Mount Sinai Minerva HPC cluster (LSF), with the 10 best checkpoints selected by held-out test accuracy. Submission scripts are not included in this repo because they are HPC-specific.

## Dependencies
Found in `requirements.txt`
- Python 3.x
- PyTorch + torchvision
- scikit-learn
- scikit-image
- pandas, numpy
- matplotlib

## Attribution

The `ToTensor3D` transform (which broadcasts grayscale patches to 3 channels for compatibility with ImageNet-pretrained models) is adapted from a starter notebook by Dr. Li Shen on the Kaggle competition page [2]. The `EarlyStopper` class follows a common StackOverflow pattern for early stopping in PyTorch.

## References

1. Shen, L., Margolies, L. R., Rothstein, J. H., Fluder, E., McBride, R., & Sieh, W. (2019). Deep Learning to Improve Breast Cancer Detection on Screening Mammography. *Scientific Reports*, 9, 1–12.

2. Li Shen. *Mammography Image Patch Classification 2023*. https://kaggle.com/competitions/mammography-image-patch-classification-2023, 2023. Kaggle.

3. Heath, M., Bowyer, K., Kopans, D., Moore, R., & Kegelmeyer, W. P. (2001). The Digital Database for Screening Mammography. In Yaffe, M. J. (Ed.), *Proceedings of the Fifth International Workshop on Digital Mammography* (pp. 212–218). Medical Physics Publishing.

4. Lee, R. S., Gimenez, F., Hoogi, A., Miyake, K. K., Gorovoy, M., & Rubin, D. L. (2017). A curated mammography data set for use in computer-aided detection and diagnosis research. *Scientific Data*, 4, 170177.

## Authors

Gabrielle Altman, Carina Seah, O'Jay Stewart — Icahn School of Medicine at Mount Sinai.