"""
Train a single DenseNet121 model for mammography image patch classification.

Implements two-stage transfer learning:
    Stage 1: freeze the pretrained DenseNet121 backbone and train only the
             new classifier head at a high learning rate.
    Stage 2: unfreeze all layers and fine-tune the full network at a lower
             learning rate with ReduceLROnPlateau and early stopping.

Class imbalance is handled by WeightedRandomSampler (weights inversely
proportional to class counts). The training data is split 70/20/10 into
train/val/test; the held-out test set is evaluated using the best
checkpoint (selected by validation accuracy).

To build the ensemble used in the writeup, this script is run many times
(e.g. 200) with different random seeds for the train/val/test split, and
the 10 checkpoints with the highest held-out test accuracy are then passed
to ensemble_predict.py.

Usage:
    python train.py <prefix> <lr_patience> <es_patience> <model_number> \\
        [--data-dir DIR] [--plot-dir DIR] \\
        [--stage1-lr 0.01] [--stage2-lr 0.001] \\
        [--stage1-epochs 10] [--stage2-epochs 60] \\
        [--batch-size 64] \\
        [--lr-factor-stage1 0.1] [--lr-factor-stage2 0.5] \\
        [--es-min-delta 0.01]

The default hyperparameter values reproduce the final model described in
the project writeup.
"""

import argparse
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.model_selection
import torch
import torch.nn as nn
from skimage import img_as_float32, io
from torch.optim import lr_scheduler
from torch.utils import data
from torch.utils.data import WeightedRandomSampler
from torchvision import models, transforms


# Class label <-> integer index mapping. Order is fixed so that ensemble
# voting (in ensemble_predict.py) can rely on consistent column ordering.
IDX_TO_CLASS = {0: 'calc_ben', 1: 'mass_ben', 2: 'mass_mal', 3: 'calc_mal', 4: 'background'}
CLASS_TO_IDX = {v: k for k, v in IDX_TO_CLASS.items()}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

class ToTensor3D(object):
    """Convert a grayscale ndarray to a 3-channel float32 tensor.

    The mammography patches are single-channel grayscale images, but
    ImageNet-pretrained models expect 3-channel input. This transform
    duplicates the grayscale data across three channels so that pretrained
    weights can be used directly.

    Adapted from a starter notebook by Dr. Li Shen on the Kaggle competition
    page (Mammography Image Patch Classification 2023).
    """

    def __call__(self, image):
        image = img_as_float32(image)
        new_shape = (3,) + image.shape
        dup_img = np.broadcast_to(image, new_shape)
        return torch.from_numpy(dup_img.copy())


class PatchDataset(data.Dataset):
    """Mammogram patch dataset for a labeled split (train / val / test)."""

    def __init__(self, root_dir, csv_file=None, data_frame=None, transform=None):
        """
        Args:
            root_dir: directory containing the patch image files.
            csv_file: path to a CSV with columns [id, filename, label].
            data_frame: alternatively, a preloaded DataFrame with the same columns.
            transform: optional torchvision transform pipeline.
        """
        if csv_file is not None:
            self.patch_frame = pd.read_csv(csv_file)
        else:
            self.patch_frame = data_frame
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.patch_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        img_name = os.path.join(self.root_dir, self.patch_frame.iloc[idx, 1])
        image = io.imread(img_name)
        # Broadcast grayscale to 3 channels for ImageNet-pretrained backbones
        image_t = ToTensor3D()(image)
        # Map class name to integer index using a fixed dict for ensemble compatibility
        label = CLASS_TO_IDX[self.patch_frame.iloc[idx, 2]]
        if self.transform is not None:
            image_t = self.transform(image_t)
        return image_t, label


# Augmentation applied to training set only; val and test get normalization only.
DATA_TRANSFORMS = {
    'train': transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(25),
        transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    'test': transforms.Compose([
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
}


def make_weighted_sampler(train_df):
    """Build a WeightedRandomSampler that oversamples minority classes."""
    class_counts = train_df.label.value_counts()
    sample_weights = [1 / class_counts[c] for c in train_df.label.values]
    return WeightedRandomSampler(
        weights=torch.FloatTensor(sample_weights),
        num_samples=len(train_df),
        replacement=True,
    )


def split_train_val_test(train_data):
    """70/20/10 stratified-by-index split. Random per run, as in the writeup."""
    n = len(train_data)
    indices = list(range(n))
    val_test_size = n - int(0.7 * n)
    train_idx, val_test_idx = sklearn.model_selection.train_test_split(
        indices, test_size=val_test_size, shuffle=True
    )
    test_size = (val_test_size) - int(2 * val_test_size / 3)
    val_idx, test_idx = sklearn.model_selection.train_test_split(
        val_test_idx, test_size=test_size, shuffle=True
    )
    return (
        train_data[train_data.index.isin(train_idx)],
        train_data[train_data.index.isin(val_idx)],
        train_data[train_data.index.isin(test_idx)],
    )


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def model_eval(model, loader, criterion, device):
    """Compute average loss and accuracy across a DataLoader."""
    model.eval()
    eval_loss = 0
    correct = 0
    with torch.no_grad():
        for batch, target in loader:
            batch = batch.to(device)
            target = target.to(device)
            output = model(batch)
            eval_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    eval_loss /= len(loader)
    eval_acc = correct / len(loader.dataset)
    return eval_loss, eval_acc


class EarlyStopper:
    """Stop training once validation loss has failed to improve for `patience` epochs.

    Adapted from a common StackOverflow pattern for early stopping in PyTorch.
    """

    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = np.inf

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def model_train(model, device, train_loader, val_loader, criterion, optimizer,
                scheduler, best_model_path, epochs, stage,
                es_patience, es_min_delta,
                prefix, model_number):
    """Train the model and save the best-by-val-accuracy checkpoint."""
    model = model.to(device)
    best_acc = 0
    best_epoch = 0
    train_losses, train_accs, val_losses, val_accs = [], [], [], []
    early_stopper = EarlyStopper(patience=es_patience, min_delta=es_min_delta)

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        correct = 0
        for batch, target in train_loader:
            optimizer.zero_grad()
            batch = batch.to(device)
            target = target.to(device)
            output = model(batch)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
        train_loss /= len(train_loader)
        train_acc = correct / len(train_loader.dataset)

        val_loss, val_acc = model_eval(model, val_loader, criterion, device)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        curr_lr = optimizer.param_groups[0]['lr']
        print(
            f"Train Epoch: {epoch}\tLoss: {train_loss:.6f}\tAcc: {train_acc:.3f}"
            f"\tVal - Loss:{val_loss:.6f}\tAcc:{val_acc:.3f}\tLR:{curr_lr:.8f}"
        )

        # Save per-epoch history every epoch so a partial run still leaves a record
        results_df = pd.DataFrame({
            "train_losses": train_losses,
            "train_accuracys": train_accs,
            "val_losses": val_losses,
            "val_accuracys": val_accs,
        })
        results_df.to_csv(f"{prefix}_{stage}_{model_number}_epochs.csv", index=True)

        scheduler.step(val_loss)
        if val_acc > best_acc:
            torch.save(model.state_dict(), best_model_path)
            best_acc = val_acc
            best_epoch = epoch
        if early_stopper.early_stop(val_loss):
            print("stopping epochs early")
            break

    print(f"Best Epoch: {best_epoch}\tBest Accuracy: {best_acc:.3f}")
    return train_losses, train_accs, val_losses, val_accs


def visualize_training_results(train_loss, val_loss, train_acc, val_acc,
                               num_epochs, model_name, batch_size, savepath):
    """Plot loss and accuracy curves for the full two-stage training run."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(f"{model_name} training | Batch size: {batch_size}", fontsize=16)
    epochs_range = list(range(1, num_epochs + 1))
    axs[0].plot(epochs_range, train_loss, label="train_loss")
    axs[0].plot(epochs_range, val_loss, label="val_loss")
    axs[0].legend(loc='best')
    axs[0].set(xlabel='epochs', ylabel='loss')
    axs[1].plot(epochs_range, train_acc, label="train_acc")
    axs[1].plot(epochs_range, val_acc, label="val_acc")
    axs[1].legend(loc='best')
    axs[1].set(xlabel='epochs', ylabel='accuracy')
    plt.savefig(savepath)
    plt.close(fig)


def save_sample_grid(loader, classes, savepath):
    """Save an 8x8 grid of sample images (with reverse normalization for display)."""
    batch, targets = next(iter(loader))
    inv_normalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.255],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.255],
    )
    fig, axes = plt.subplots(8, 8, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
        if i >= len(batch):
            ax.axis('off')
            continue
        img = inv_normalize(batch[i])
        npimg = np.clip(img.numpy(), 0, 1)
        ax.imshow(np.transpose(npimg, (1, 2, 0)), cmap='gray')
        ax.set_title(classes[targets[i]])
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(savepath)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prefix", help="Prefix used in all output filenames.")
    parser.add_argument("lr_patience", type=int,
                        help="Patience (epochs) for ReduceLROnPlateau in both stages.")
    parser.add_argument("es_patience", type=int,
                        help="Patience (epochs) for early stopping.")
    parser.add_argument("model_number", type=int,
                        help="Identifier for this run within an ensemble (used in filenames).")

    # Paths
    parser.add_argument("--data-dir", default="data",
                        help="Directory with train.csv, test.csv, train_imgs/, test_imgs/ (default: ./data).")
    parser.add_argument("--plot-dir", default="plots",
                        help="Directory to write training curve PDFs (default: ./plots).")

    # Hyperparameters that were tested during model development. Defaults
    # match the final model described in the writeup.
    parser.add_argument("--stage1-lr", type=float, default=0.01,
                        help="Learning rate for stage 1 (FC head only). Default: 0.01.")
    parser.add_argument("--stage2-lr", type=float, default=0.001,
                        help="Learning rate for stage 2 (full fine-tune). Default: 0.001.")
    parser.add_argument("--stage1-epochs", type=int, default=10,
                        help="Number of epochs in stage 1. Default: 10.")
    parser.add_argument("--stage2-epochs", type=int, default=60,
                        help="Maximum number of epochs in stage 2. Default: 60.")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for all DataLoaders. Default: 64.")
    parser.add_argument("--lr-factor-stage1", type=float, default=0.1,
                        help="Factor by which to reduce LR on plateau in stage 1. Default: 0.1.")
    parser.add_argument("--lr-factor-stage2", type=float, default=0.5,
                        help="Factor by which to reduce LR on plateau in stage 2. Default: 0.5.")
    parser.add_argument("--es-min-delta", type=float, default=0.01,
                        help="Minimum increase in validation loss counted as 'no improvement'. Default: 0.01.")

    args = parser.parse_args()

    os.makedirs(args.plot_dir, exist_ok=True)

    print(f"Prefix: {args.prefix}")
    print(f"PyTorch: {torch.__version__}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---------- Data ----------
    train_csv = os.path.join(args.data_dir, "train.csv")
    train_data = pd.read_csv(train_csv)
    classes = train_data.label.unique()
    print("Class counts:")
    print(train_data.label.value_counts())

    train_df, val_df, test_df = split_train_val_test(train_data)
    print(f"Train/val/test sizes: {len(train_df)}/{len(val_df)}/{len(test_df)}")

    train_imgs = os.path.join(args.data_dir, "train_imgs")
    train_dataset = PatchDataset(root_dir=train_imgs, data_frame=train_df,
                                 transform=DATA_TRANSFORMS['train'])
    val_dataset = PatchDataset(root_dir=train_imgs, data_frame=val_df,
                               transform=DATA_TRANSFORMS['test'])
    test_dataset = PatchDataset(root_dir=train_imgs, data_frame=test_df,
                                transform=DATA_TRANSFORMS['test'])

    sampler = make_weighted_sampler(train_df)
    trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size,
                                              sampler=sampler, num_workers=4)
    valloader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size,
                                            shuffle=False, num_workers=4)
    testloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size,
                                             shuffle=False, num_workers=4)

    print("Sampled class balance after WeightedRandomSampler:")
    sampled_targets = [train_df.iloc[i]['label'] for i in iter(sampler)]
    print(dict(Counter(sampled_targets)))

    # Save sample image grids for sanity-checking augmentation
    save_sample_grid(trainloader, classes,
                     os.path.join(args.plot_dir, f"{args.prefix}_visualizations.pdf"))
    save_sample_grid(valloader, classes,
                     os.path.join(args.plot_dir, f"{args.prefix}_visualizations_valset.pdf"))

    # ---------- Stage 1: train classifier head only ----------
    print("\n=== Stage 1: train classifier head only ===")
    model = models.densenet121(pretrained=True)
    num_ftrs = model.classifier.in_features
    # Freeze the entire backbone before replacing the classifier so the new
    # head's parameters are the only ones with requires_grad=True.
    for param in model.parameters():
        param.requires_grad = False
    model.classifier = nn.Linear(num_ftrs, len(classes))

    optimizer = torch.optim.SGD(model.parameters(), lr=args.stage1_lr,
                                momentum=0.9, weight_decay=0.0001)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, 'min',
                                               patience=args.lr_patience,
                                               factor=args.lr_factor_stage1)
    criterion = nn.CrossEntropyLoss()

    stage = "fconly"
    stage1_ckpt = f"{args.prefix}_{stage}_{args.model_number}_best_model.pt"
    stage1_history = model_train(
        model, device, trainloader, valloader, criterion, optimizer, scheduler,
        stage1_ckpt, args.stage1_epochs, stage,
        args.es_patience, args.es_min_delta,
        args.prefix, args.model_number,
    )

    # ---------- Stage 2: unfreeze and fine-tune the whole model ----------
    print("\n=== Stage 2: fine-tune full network ===")
    # Re-init the architecture without re-downloading pretrained ImageNet
    # weights — they will be overwritten by the stage 1 checkpoint anyway.
    model = models.densenet121(pretrained=False)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Linear(num_ftrs, len(classes))
    model.load_state_dict(torch.load(stage1_ckpt))
    # All parameters are now trainable by default.

    optimizer = torch.optim.SGD(model.parameters(), lr=args.stage2_lr,
                                momentum=0.9, weight_decay=0.0001)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, 'min',
                                               patience=args.lr_patience,
                                               factor=args.lr_factor_stage2)
    criterion = nn.CrossEntropyLoss()

    stage = "alllayers"
    stage2_ckpt = f"{args.prefix}_{stage}_{args.model_number}_best_model.pt"
    stage2_history = model_train(
        model, device, trainloader, valloader, criterion, optimizer, scheduler,
        stage2_ckpt, args.stage2_epochs, stage,
        args.es_patience, args.es_min_delta,
        args.prefix, args.model_number,
    )

    # ---------- Combined training history + accuracy plot ----------
    cols = ["train_losses", "train_accuracys", "val_losses", "val_accuracys"]
    all_history = pd.concat([
        pd.DataFrame(dict(zip(cols, stage1_history))),
        pd.DataFrame(dict(zip(cols, stage2_history))),
    ], axis=0).reset_index(drop=True)
    all_history.to_csv(f"{args.prefix}_{args.model_number}_epochs.csv", index=True)

    visualize_training_results(
        all_history['train_losses'].to_numpy(),
        all_history['val_losses'].to_numpy(),
        all_history['train_accuracys'].to_numpy(),
        all_history['val_accuracys'].to_numpy(),
        num_epochs=len(all_history),
        model_name=stage2_ckpt,
        batch_size=args.batch_size,
        savepath=os.path.join(args.plot_dir,
                              f"{args.prefix}_visualizations_accuracy.pdf"),
    )

    # ---------- Evaluate on held-out test set using best stage 2 checkpoint ----------
    model.load_state_dict(torch.load(stage2_ckpt))
    test_loss, test_acc = model_eval(model, testloader, criterion, device)
    print(f"\nHeld-out test set: loss={test_loss:.6f}, accuracy={test_acc:.3f}")


if __name__ == "__main__":
    main()