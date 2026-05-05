"""
Generate ensemble predictions on the unlabeled Kaggle test set from a set
of trained DenseNet121 checkpoints.

Two voting strategies are computed and saved separately:
    - Hard voting: each model predicts a class; the most common prediction
      per sample wins.
    - Soft voting: softmax probabilities are summed across models, and the
      class with the highest sum wins.

Soft voting was the final method used for the leaderboard submission.

Usage:
    python ensemble_predict.py <prefix> --checkpoints CKPT [CKPT ...] \\
        [--data-dir DIR]

Example with the 10 best checkpoints from the writeup:
    python ensemble_predict.py final_ensemble \\
        --checkpoints \\
            run_alllayers_126_best_model.pt \\
            run_alllayers_8_best_model.pt \\
            ... (8 more)
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from skimage import img_as_float32, io
from torch.utils import data
from torchvision import models, transforms


# Class label <-> integer index mapping. MUST match train.py for ensemble
# columns to align correctly.
IDX_TO_CLASS = {0: 'calc_ben', 1: 'mass_ben', 2: 'mass_mal', 3: 'calc_mal', 4: 'background'}
CLASS_TO_IDX = {v: k for k, v in IDX_TO_CLASS.items()}


# ---------------------------------------------------------------------------
# Data loading (test set has no labels)
# ---------------------------------------------------------------------------

class ToTensor3D(object):
    """Convert grayscale ndarray to 3-channel float32 tensor.

    Adapted from a starter notebook by Dr. Li Shen on the Kaggle competition
    page (Mammography Image Patch Classification 2023).
    """

    def __call__(self, image):
        image = img_as_float32(image)
        new_shape = (3,) + image.shape
        dup_img = np.broadcast_to(image, new_shape)
        return torch.from_numpy(dup_img.copy())


class PatchDatasetTest(data.Dataset):
    """Mammogram patch dataset for the unlabeled Kaggle test set."""

    def __init__(self, csv_file, root_dir, transform=None):
        self.patch_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.patch_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        img_name = os.path.join(self.root_dir, self.patch_frame.iloc[idx, 1])
        image = io.imread(img_name)
        image_t = ToTensor3D()(image)
        sample_id = self.patch_frame.iloc[idx, 0]
        if self.transform is not None:
            image_t = self.transform(image_t)
        return image_t, sample_id


TEST_TRANSFORM = transforms.Compose([
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model, loader, device, model_idx):
    """Run a single model over the test loader.

    Returns:
        per_sample_df: DataFrame with columns ['id', f'label{model_idx}']
            of integer class predictions.
        soft_probs: ndarray of shape (n_samples, n_classes) of softmax
            probabilities for each sample.
    """
    model.eval()
    column_name = f"label{model_idx}"
    rows = []
    soft_probs = []
    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for batch, sample_ids in loader:
            batch = batch.to(device)
            output = model(batch)
            probs = softmax(output).cpu().numpy()
            preds = output.argmax(dim=1, keepdim=True).cpu().numpy().flatten()
            # sample_ids is a list/tuple of strings of length batch_size
            for sid, pred in zip(sample_ids, preds):
                rows.append({'id': sid, column_name: int(pred)})
            soft_probs.append(probs)

    per_sample_df = pd.DataFrame(rows, columns=['id', column_name])
    soft_probs = np.concatenate(soft_probs, axis=0)
    return per_sample_df, soft_probs


def build_densenet(num_classes):
    """Build a DenseNet121 with a fresh classifier head sized to num_classes.

    Pretrained ImageNet weights are not downloaded here — checkpoint weights
    will overwrite the classifier head, and the backbone weights from the
    checkpoint are what we actually want.
    """
    model = models.densenet121(pretrained=False)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Linear(num_ftrs, num_classes)
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prefix", help="Prefix for output prediction CSVs.")
    parser.add_argument("--checkpoints", nargs='+', required=True,
                        help="Paths to trained model checkpoints (one or more).")
    parser.add_argument("--data-dir", default="data",
                        help="Directory with test.csv and test_imgs/ (default: ./data).")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for inference (default: 64).")
    args = parser.parse_args()

    print(f"Prefix: {args.prefix}")
    print(f"Number of checkpoints in ensemble: {len(args.checkpoints)}")
    print(f"PyTorch: {torch.__version__}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---------- Test data ----------
    test_csv = os.path.join(args.data_dir, "test.csv")
    test_imgs = os.path.join(args.data_dir, "test_imgs")
    test_dataset = PatchDatasetTest(csv_file=test_csv, root_dir=test_imgs,
                                    transform=TEST_TRANSFORM)
    test_loader = torch.utils.data.DataLoader(test_dataset,
                                              batch_size=args.batch_size,
                                              shuffle=False, num_workers=4)
    print(f"Test set size: {len(test_dataset)}")

    # ---------- Run each model and accumulate predictions ----------
    num_classes = len(IDX_TO_CLASS)
    per_model_dfs = []
    summed_soft = None

    for j, ckpt_path in enumerate(args.checkpoints):
        print(f"\n[{j + 1}/{len(args.checkpoints)}] Loading {ckpt_path}")
        model = build_densenet(num_classes).to(device)
        # Load checkpoint, mapping to CPU if no GPU available
        if torch.cuda.is_available():
            state = torch.load(ckpt_path)
        else:
            state = torch.load(ckpt_path, map_location=torch.device('cpu'))
        model.load_state_dict(state)

        per_sample_df, soft_probs = evaluate_model(model, test_loader, device, j)
        per_model_dfs.append(per_sample_df)

        if summed_soft is None:
            summed_soft = soft_probs.copy()
        else:
            summed_soft += soft_probs

        print(f"  predicted shape: {soft_probs.shape}")

    # ---------- Hard voting ----------
    # Merge all per-model labels on 'id' so each row has one column per model
    results = per_model_dfs[0]
    for df in per_model_dfs[1:]:
        results = pd.merge(results, df, on='id')

    # Save the raw per-model predictions
    results.to_csv(f"{args.prefix}_ensemble_predictions.csv", index=False)

    # Mode across the per-model label columns is the hard-vote prediction
    label_cols = [c for c in results.columns if c.startswith('label')]
    results['hard_voting'] = results[label_cols].mode(axis=1)[0].astype(int)
    results.to_csv(f"{args.prefix}_ensemble_predictions_hardvote.csv", index=False)

    results['label'] = results['hard_voting'].map(IDX_TO_CLASS)
    results_hard_final = results[['id', 'label']]
    results_hard_final.to_csv(f"{args.prefix}_model_predictions_hardvote.csv", index=False)

    # ---------- Soft voting ----------
    # Build a DataFrame with one column per class; column order is fixed by
    # IDX_TO_CLASS so positions correspond to the same class indices used
    # during training.
    class_names_in_order = [IDX_TO_CLASS[i] for i in range(num_classes)]
    soft_df = pd.DataFrame(summed_soft, columns=class_names_in_order)
    soft_df['label'] = soft_df.idxmax(axis=1)
    soft_df.to_csv(f"{args.prefix}_ensemble_predictions_softvote.csv", index=False)

    results_soft_final = results_hard_final[['id']].reset_index(drop=True).join(
        soft_df[['label']].reset_index(drop=True)
    )
    results_soft_final.to_csv(f"{args.prefix}_model_predictions_softvote.csv", index=False)

    # ---------- Summary: how often hard and soft voting agree ----------
    matches = (results_hard_final['label'].values == results_soft_final['label'].values).sum()
    pct = matches / len(results_hard_final) * 100
    print(f"\nHard vs soft voting agreement: {matches}/{len(results_hard_final)} ({pct:.1f}%)")


if __name__ == "__main__":
    main()