"""
ME-IT vs Adam — Direct Comparison with Cosine Similarity Analysis
=================================================================
Compares:
  1. Adam (baseline)
  2. Adam + ME-IT (Adam with periodic monomial teleportation)

Tracks and plots:
  - Training loss
  - Test accuracy
  - Cosine similarity of consecutive gradient directions
    (shows how ME-IT teleportation changes the gradient landscape)

Run:  python test_meit_vs_adam.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import copy
import matplotlib.pyplot as plt
import numpy as np


# -------------------------------------------------------------
# ME-IT: Monomial Equivalence - Interleaved Training
# -------------------------------------------------------------
class MEIT:
    """
    Monomial Equivalence - Interleaved Training.

    Periodically applies random loss-preserving monomial matrix transforms
    to pairs of consecutive linear layers. A monomial matrix M = P * D where:
      P = random permutation matrix
      D = random positive diagonal matrix (log-uniform scaling)

    Transform: W_l  -> M * W_l,   b_l -> M * b_l
               W_{l+1} -> W_{l+1} * M^{-1}

    This preserves the network's input-output function but changes the
    parameterization, potentially moving to a region with steeper gradients.
    """

    def __init__(self, model, teleport_interval=10, scale_std=0.5, seed=None):
        self.model = model
        self.teleport_interval = teleport_interval
        self.scale_std = scale_std
        self.step_count = 0
        self.n_teleports = 0
        if seed is not None:
            self.rng = torch.Generator().manual_seed(seed)
        else:
            self.rng = torch.Generator().manual_seed(
                int(torch.randint(0, 2**31, (1,)).item()))

    @torch.no_grad()
    def teleport(self):
        linear_layers = [m for m in self.model.modules()
                         if isinstance(m, nn.Linear)]
        if len(linear_layers) < 2:
            return

        for i in range(len(linear_layers) - 1):
            W1 = linear_layers[i].weight
            W2 = linear_layers[i + 1].weight
            n = W1.shape[0]

            perm = torch.randperm(n, generator=self.rng)

            log_scale = torch.randn(n, generator=self.rng) * self.scale_std
            D = torch.exp(log_scale)
            D_inv = 1.0 / D

            # W1_new = M * W1 = D * P * W1
            W1_permuted = W1.data[perm]                        # P * W1
            W1.data.copy_(D.unsqueeze(1) * W1_permuted)        # D * (P * W1)

            # W2_new = W2 * M^{-1} = W2 * P^T * D^{-1}
            # (W2 * P^T)[:, j] = W2[:, perm[j]]  →  W2[:, perm]
            W2_permuted = W2.data[:, perm]                     # W2 * P^T
            W2.data.copy_(W2_permuted * D_inv.unsqueeze(0))    # (W2 * P^T) * D^{-1}

            if linear_layers[i].bias is not None:
                b1 = linear_layers[i].bias
                b1_permuted = b1.data[perm]
                b1.data.copy_(D * b1_permuted)

        self.n_teleports += 1

    def step(self):
        self.step_count += 1
        if self.step_count % self.teleport_interval == 0:
            self.teleport()


# -------------------------------------------------------------
# Helpers
# -------------------------------------------------------------
def make_mlp(dims, imbalance=1.0, seed=42):
    """Create MLP with ReLU and optional weight imbalance."""
    torch.manual_seed(seed)
    layers = []
    for i in range(len(dims) - 2):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(dims[-2], dims[-1]))
    model = nn.Sequential(*layers)

    if imbalance != 1.0:
        with torch.no_grad():
            linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
            for i, layer in enumerate(linears[:-1]):
                factor = imbalance if i % 2 == 0 else 1.0 / imbalance
                layer.weight.data.mul_(factor)
                if layer.bias is not None:
                    layer.bias.data.mul_(factor)
    return model


def load_mnist():
    """Load MNIST as flat tensors."""
    try:
        from torchvision import datasets, transforms
        train_ds = datasets.MNIST('./data', train=True, download=True,
                                  transform=transforms.ToTensor())
        test_ds = datasets.MNIST('./data', train=False, download=True,
                                 transform=transforms.ToTensor())
        X_train = train_ds.data.float().view(-1, 784) / 255.0
        y_train = train_ds.targets
        X_test = test_ds.data.float().view(-1, 784) / 255.0
        y_test = test_ds.targets
        return X_train, y_train, X_test, y_test
    except Exception as e:
        print(f"Could not load MNIST via torchvision: {e}")
        print("Generating synthetic classification data instead...")
        torch.manual_seed(0)
        n_train, n_test, n_features, n_classes = 10000, 2000, 784, 10
        W_true = torch.randn(n_features, n_classes) * 0.1
        X_train = torch.randn(n_train, n_features)
        y_train = (X_train @ W_true + 0.5 * torch.randn(n_train, n_classes)).argmax(dim=1)
        X_test = torch.randn(n_test, n_features)
        y_test = (X_test @ W_true + 0.5 * torch.randn(n_test, n_classes)).argmax(dim=1)
        return X_train, y_train, X_test, y_test


def flatten_grads(model):
    """Return a flat 1-D tensor of all gradients."""
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.data.view(-1).clone())
    if len(grads) == 0:
        return None
    return torch.cat(grads)


def cosine_sim(a, b):
    """Cosine similarity between two flat tensors."""
    if a is None or b is None:
        return float('nan')
    dot = (a * b).sum()
    norm = a.norm() * b.norm()
    if norm < 1e-12:
        return float('nan')
    return (dot / norm).item()


# -------------------------------------------------------------
# Training with per-step tracking
# -------------------------------------------------------------
def train_with_tracking(model, optimizer, X, y, n_epochs, batch_size=256,
                        meit=None, X_test=None, y_test=None):
    """
    Train and track per-step:
      - training loss (per batch)
      - cosine similarity of consecutive gradient directions
      - test accuracy (per epoch)
    """
    n = X.size(0)
    step_losses = []       # loss per batch
    step_cosines = []      # cosine sim between consecutive grads
    epoch_test_accs = []   # test acc per epoch
    epoch_train_losses = []
    teleport_steps = []    # global step indices where teleportation happened

    prev_grad = None
    global_step = 0

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X[idx], y[idx]

            pred = model(xb)
            loss = F.cross_entropy(pred, yb)

            optimizer.zero_grad()
            loss.backward()

            # -- Capture gradient BEFORE optimizer step --
            curr_grad = flatten_grads(model)

            # -- Cosine similarity with previous gradient --
            cos = cosine_sim(prev_grad, curr_grad)
            step_cosines.append(cos)
            prev_grad = curr_grad

            optimizer.step()

            # -- ME-IT step --
            if meit is not None:
                old_count = meit.n_teleports
                meit.step()
                if meit.n_teleports > old_count:
                    teleport_steps.append(global_step)
                    # After teleportation, reset prev_grad (params changed)
                    prev_grad = None

            step_losses.append(loss.item())
            epoch_loss += loss.item()
            n_batches += 1
            global_step += 1

        epoch_train_losses.append(epoch_loss / n_batches)

        # -- Test evaluation --
        if X_test is not None and y_test is not None:
            model.eval()
            with torch.no_grad():
                total_correct = 0
                total_loss = 0.0
                n_test_batches = 0
                for j in range(0, X_test.size(0), 1024):
                    xb = X_test[j:j+1024]
                    yb = y_test[j:j+1024]
                    pred = model(xb)
                    total_loss += F.cross_entropy(pred, yb).item()
                    total_correct += (pred.argmax(1) == yb).sum().item()
                    n_test_batches += 1
                acc = total_correct / X_test.size(0)
                epoch_test_accs.append(acc)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            extra = ""
            if meit is not None:
                extra = f" | Teleports: {meit.n_teleports}"
            print(f"    Epoch {epoch+1:3d} | "
                  f"Train Loss: {epoch_train_losses[-1]:.4f} | "
                  f"Test Acc: {epoch_test_accs[-1]*100:.2f}%{extra}")

    return {
        'step_losses': step_losses,
        'step_cosines': step_cosines,
        'epoch_test_accs': epoch_test_accs,
        'epoch_train_losses': epoch_train_losses,
        'teleport_steps': teleport_steps,
    }


# -------------------------------------------------------------
# Plotting
# -------------------------------------------------------------
def smooth(arr, window=15):
    """Simple moving average smoothing."""
    arr = np.array(arr)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode='valid')


def plot_comparison(adam_data, meit_data, title_suffix=""):
    """3-panel plot: Loss, Test Accuracy, Cosine Similarity."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"ME-IT + Adam  vs  Adam{title_suffix}", fontsize=14, fontweight='bold')

    # ---- Panel 1: Training Loss (per step, smoothed) ----
    ax = axes[0]
    window = 20
    adam_loss_sm = smooth(adam_data['step_losses'], window)
    meit_loss_sm = smooth(meit_data['step_losses'], window)
    ax.plot(adam_loss_sm, label='Adam', color='#2196F3', alpha=0.9, linewidth=1.5)
    ax.plot(meit_loss_sm, label='Adam + ME-IT', color='#F44336', alpha=0.9, linewidth=1.5)
    # Mark teleportation events
    for ts in meit_data['teleport_steps']:
        if ts < len(meit_loss_sm):
            ax.axvline(x=ts, color='#F44336', alpha=0.15, linewidth=0.8)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss (smoothed)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- Panel 2: Test Accuracy (per epoch) ----
    ax = axes[1]
    epochs = range(1, len(adam_data['epoch_test_accs']) + 1)
    ax.plot(epochs, [a * 100 for a in adam_data['epoch_test_accs']],
            'o-', label='Adam', color='#2196F3', markersize=4, linewidth=2)
    ax.plot(epochs, [a * 100 for a in meit_data['epoch_test_accs']],
            's-', label='Adam + ME-IT', color='#F44336', markersize=4, linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Test Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- Panel 3: Cosine Similarity (per step, smoothed) ----
    ax = axes[2]
    # Filter out NaN values for smoothing
    adam_cos = [c for c in adam_data['step_cosines'] if not math.isnan(c)]
    meit_cos = [c for c in meit_data['step_cosines'] if not math.isnan(c)]
    window_cos = 25
    adam_cos_sm = smooth(adam_cos, window_cos)
    meit_cos_sm = smooth(meit_cos, window_cos)
    ax.plot(adam_cos_sm, label='Adam', color='#2196F3', alpha=0.9, linewidth=1.5)
    ax.plot(meit_cos_sm, label='Adam + ME-IT', color='#F44336', alpha=0.9, linewidth=1.5)
    # Mark teleportation events
    for ts in meit_data['teleport_steps']:
        if ts < len(meit_cos_sm):
            ax.axvline(x=ts, color='#F44336', alpha=0.15, linewidth=0.8)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.4)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Cosine Similarity')
    ax.set_title('Gradient Direction Consistency\n(cosine between consecutive gradients)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('meit_vs_adam.png', dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved to: meit_vs_adam.png")
    plt.show()


def plot_cosine_detail(adam_data, meit_data, title_suffix=""):
    """Detailed cosine similarity plot — raw + smoothed, with teleport markers."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle(f"Gradient Cosine Similarity: ME-IT vs Adam{title_suffix}",
                 fontsize=14, fontweight='bold')

    for ax_idx, (data, label, color) in enumerate([
        (adam_data, 'Adam', '#2196F3'),
        (meit_data, 'Adam + ME-IT', '#F44336'),
    ]):
        ax = axes[ax_idx]
        cos_raw = [c if not math.isnan(c) else 0.0 for c in data['step_cosines']]

        # Raw (transparent)
        ax.plot(cos_raw, color=color, alpha=0.15, linewidth=0.5, label='Raw')

        # Smoothed
        cos_sm = smooth(cos_raw, 30)
        offset = (len(cos_raw) - len(cos_sm)) // 2
        ax.plot(range(offset, offset + len(cos_sm)), cos_sm,
                color=color, alpha=0.9, linewidth=2, label='Smoothed (w=30)')

        # Teleport markers
        if 'teleport_steps' in data:
            for ts in data['teleport_steps']:
                ax.axvline(x=ts, color='green', alpha=0.4, linewidth=1,
                           linestyle='--')
            if data['teleport_steps']:
                ax.axvline(x=data['teleport_steps'][0], color='green',
                           alpha=0.4, linewidth=1, linestyle='--',
                           label='Teleportation event')

        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax.set_ylabel('Cosine Similarity')
        ax.set_title(label)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.5, 1.0)

    axes[1].set_xlabel('Training Step')
    plt.tight_layout()
    plt.savefig('meit_vs_adam_cosines.png', dpi=150, bbox_inches='tight')
    print(f"  Plot saved to: meit_vs_adam_cosines.png")
    plt.show()


# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 65)
    print("  ME-IT vs Adam — Direct Comparison")
    print("  Tracking: Loss, Accuracy, Gradient Cosine Similarity")
    print("=" * 65)

    # -- Load data --
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"\n  Data: {X_train.shape[0]} train, {X_test.shape[0]} test\n")

    # -- Config --
    dims = [784, 256, 128, 10]
    imbalance = 10.0
    n_epochs = 30
    lr = 1e-3
    seed = 42
    teleport_interval = 50
    scale_std = 0.3

    print(f"  Architecture:      {dims}")
    print(f"  Weight imbalance:  {imbalance}x")
    print(f"  Learning rate:     {lr}")
    print(f"  Epochs:            {n_epochs}")
    print(f"  ME-IT interval:    every {teleport_interval} steps")
    print(f"  ME-IT scale_std:   {scale_std}")

    # =============================================
    # 1. Train Adam (baseline)
    # =============================================
    print(f"\n{'-'*50}")
    print("  Training: Adam (baseline)")
    print(f"{'-'*50}")
    model_adam = make_mlp(dims, imbalance=imbalance, seed=seed)
    opt_adam = torch.optim.Adam(model_adam.parameters(), lr=lr)
    t0 = time.time()
    adam_data = train_with_tracking(
        model_adam, opt_adam, X_train, y_train,
        n_epochs=n_epochs, meit=None,
        X_test=X_test, y_test=y_test
    )
    adam_time = time.time() - t0

    # =============================================
    # 2. Train Adam + ME-IT
    # =============================================
    print(f"\n{'-'*50}")
    print("  Training: Adam + ME-IT")
    print(f"{'-'*50}")
    model_meit = make_mlp(dims, imbalance=imbalance, seed=seed)
    opt_meit = torch.optim.Adam(model_meit.parameters(), lr=lr)
    meit_handler = MEIT(model_meit, teleport_interval=teleport_interval,
                        scale_std=scale_std, seed=seed + 1000)

    # Verify invariance first
    X_sample = X_test[:10]
    with torch.no_grad():
        y_before = model_meit(X_sample).clone()
    meit_handler.teleport()
    with torch.no_grad():
        y_after = model_meit(X_sample)
    diff = (y_before - y_after).abs().max().item()
    print(f"  ME-IT invariance check: max diff = {diff:.2e} "
          f"({'PASS' if diff < 1e-4 else 'FAIL'})")

    # Reset and retrain
    model_meit = make_mlp(dims, imbalance=imbalance, seed=seed)
    opt_meit = torch.optim.Adam(model_meit.parameters(), lr=lr)
    meit_handler = MEIT(model_meit, teleport_interval=teleport_interval,
                        scale_std=scale_std, seed=seed + 1000)

    t0 = time.time()
    meit_data = train_with_tracking(
        model_meit, opt_meit, X_train, y_train,
        n_epochs=n_epochs, meit=meit_handler,
        X_test=X_test, y_test=y_test
    )
    meit_time = time.time() - t0

    # =============================================
    # Summary
    # =============================================
    print(f"\n{'='*60}")
    print("  RESULTS SUMMARY")
    print(f"{'='*60}")
    adam_best = max(adam_data['epoch_test_accs'])
    meit_best = max(meit_data['epoch_test_accs'])
    adam_final = adam_data['epoch_test_accs'][-1]
    meit_final = meit_data['epoch_test_accs'][-1]

    print(f"  {'Metric':<25} {'Adam':>12} {'Adam+ME-IT':>12}")
    print(f"  {'-'*25} {'-'*12} {'-'*12}")
    print(f"  {'Best Test Acc':<25} {adam_best*100:>11.2f}% {meit_best*100:>11.2f}%")
    print(f"  {'Final Test Acc':<25} {adam_final*100:>11.2f}% {meit_final*100:>11.2f}%")
    print(f"  {'Final Train Loss':<25} {adam_data['epoch_train_losses'][-1]:>12.4f} "
          f"{meit_data['epoch_train_losses'][-1]:>12.4f}")
    print(f"  {'Wall Time':<25} {adam_time:>11.1f}s {meit_time:>11.1f}s")
    print(f"  {'Teleportations':<25} {'0':>12} {meit_handler.n_teleports:>12}")

    delta = (meit_best - adam_best) * 100
    sign = '+' if delta >= 0 else ''
    print(f"\n  ME-IT vs Adam (best acc): {sign}{delta:.2f}%")

    # Cosine stats
    adam_cos = [c for c in adam_data['step_cosines'] if not math.isnan(c)]
    meit_cos = [c for c in meit_data['step_cosines'] if not math.isnan(c)]
    print(f"\n  Gradient Cosine Similarity Stats:")
    print(f"  {'Metric':<25} {'Adam':>12} {'Adam+ME-IT':>12}")
    print(f"  {'-'*25} {'-'*12} {'-'*12}")
    print(f"  {'Mean cosine':<25} {np.mean(adam_cos):>12.4f} {np.mean(meit_cos):>12.4f}")
    print(f"  {'Std cosine':<25} {np.std(adam_cos):>12.4f} {np.std(meit_cos):>12.4f}")
    print(f"  {'Median cosine':<25} {np.median(adam_cos):>12.4f} {np.median(meit_cos):>12.4f}")

    # =============================================
    # Plots
    # =============================================
    title_suffix = f"\n({dims}, {imbalance}x imbalance, teleport every {teleport_interval} steps)"

    print(f"\n  Generating plots...")
    plot_comparison(adam_data, meit_data, title_suffix)
    plot_cosine_detail(adam_data, meit_data, title_suffix)

    print("\n  Done!")

