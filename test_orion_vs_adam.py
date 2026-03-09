"""
Test 1: ORION vs Adam — Head-to-Head Comparison
================================================
Compares ORION (gauge-fixing + Adam) against standard Adam
on MNIST classification with MLPs of varying depth and imbalance.

Run:  python test_orion_vs_adam.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import math
import time
import copy
import os

# ─────────────────────────────────────────────────────────────
# ORION Optimizer
# ─────────────────────────────────────────────────────────────
class ORION(torch.optim.Optimizer):
    """
    ORION: Orbit-Reduced Invariant Optimization for Networks

    Extends Adam with continuous gauge-fixing that balances norms
    between consecutive linear layers before each update.

    The gauge_fix step moves parameters to the canonical section
    of the symmetry fiber bundle where Adam's diagonal preconditioner
    is best aligned with essential gradient directions.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0, gauge_interval=1, gauge_damping=0.1,
                 model=None):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.model = model
        self.gauge_interval = gauge_interval
        self.gauge_damping = gauge_damping
        self._step_count = 0

    @torch.no_grad()
    def gauge_fix(self):
        """
        Balance norms between consecutive linear layers.

        For layers W_l, W_{l+1} with scaling symmetry D:
            W_l -> D * W_l,  W_{l+1} -> W_{l+1} * D^{-1}
        Choose D* s.t. ||W_l[i,:]|| = ||W_{l+1}[:,i]|| for all i.
        Solution: D*_ii = (||W_{l+1}[:,i]|| / ||W_l[i,:]||)^{1/2}
        """
        if self.model is None:
            return

        linear_layers = [m for m in self.model.modules()
                         if isinstance(m, nn.Linear)]

        for i in range(len(linear_layers) - 1):
            W1 = linear_layers[i].weight       # (out1, in1)
            W2 = linear_layers[i + 1].weight   # (out2, out1)

            row_norms = W1.norm(dim=1).clamp(min=1e-8)   # (out1,)
            col_norms = W2.norm(dim=0).clamp(min=1e-8)   # (out1,)

            # Geometric mean balancing
            scale = (col_norms / row_norms).sqrt()

            # Damped correction to avoid disrupting Adam's moments
            d = self.gauge_damping
            scale = torch.ones_like(scale) * (1 - d) + scale * d

            # Apply gauge transformation
            W1.data.mul_(scale.unsqueeze(1))
            W2.data.mul_((1.0 / scale).unsqueeze(0))

            if linear_layers[i].bias is not None:
                linear_layers[i].bias.data.mul_(scale)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step with gauge-fixing."""
        self._step_count += 1
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Gauge-fix before parameter update
        if self._step_count % self.gauge_interval == 0:
            self.gauge_fix()

        # Standard Adam update
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            wd = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if wd != 0:
                    grad = grad.add(p.data, alpha=wd)

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)

                state['step'] += 1
                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bc1 = 1 - beta1 ** state['step']
                bc2 = 1 - beta2 ** state['step']
                step_size = lr / bc1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                p.data.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


# ─────────────────────────────────────────────────────────────
# Model Factory
# ─────────────────────────────────────────────────────────────
def make_mlp(dims, imbalance=1.0, seed=42):
    """Create MLP with ReLU activations and optional weight imbalance."""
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


# ─────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────
# Training & Evaluation
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, optimizer, X, y, batch_size=256):
    """Train for one epoch, return average loss."""
    model.train()
    n = X.size(0)
    perm = torch.randperm(n)
    total_loss = 0.0
    n_batches = 0

    for i in range(0, n, batch_size):
        idx = perm[i:i + batch_size]
        xb, yb = X[idx], y[idx]

        pred = model(xb)
        loss = F.cross_entropy(pred, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, X, y, batch_size=1024):
    """Evaluate model, return (loss, accuracy)."""
    model.eval()
    n = X.size(0)
    total_loss = 0.0
    correct = 0
    n_batches = 0

    for i in range(0, n, batch_size):
        xb, yb = X[i:i + batch_size], y[i:i + batch_size]
        pred = model(xb)
        total_loss += F.cross_entropy(pred, yb).item()
        correct += (pred.argmax(dim=1) == yb).sum().item()
        n_batches += 1

    return total_loss / n_batches, correct / n


def compute_weight_imbalance(model):
    """Measure weight norm imbalance across layers."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    norms = [l.weight.data.norm().item() for l in linears]
    if len(norms) < 2:
        return 0.0
    ratios = [norms[i] / max(norms[i + 1], 1e-8) for i in range(len(norms) - 1)]
    return max(ratios) / max(min(ratios), 1e-8)


# ─────────────────────────────────────────────────────────────
# Main Comparison
# ─────────────────────────────────────────────────────────────
def run_comparison(X_train, y_train, X_test, y_test,
                   dims, imbalance, n_epochs, lr, seed,
                   test_name="Test"):
    """Run Adam vs ORION comparison, return results dict."""
    print(f"\n{'='*65}")
    print(f"  {test_name}")
    print(f"  Architecture: {dims}, Imbalance: {imbalance}x, LR: {lr}")
    print(f"{'='*65}")

    results = {}

    for opt_name in ['Adam', 'ORION']:
        # Create identical models from same seed
        model = make_mlp(dims, imbalance=imbalance, seed=seed)

        if opt_name == 'ORION':
            optimizer = ORION(model.parameters(), lr=lr,
                              gauge_interval=1, gauge_damping=0.1,
                              model=model)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        train_losses = []
        test_losses = []
        test_accs = []
        times = []

        t0 = time.time()
        for epoch in range(n_epochs):
            tr_loss = train_one_epoch(model, optimizer, X_train, y_train)
            te_loss, te_acc = evaluate(model, X_test, y_test)

            train_losses.append(tr_loss)
            test_losses.append(te_loss)
            test_accs.append(te_acc)
            times.append(time.time() - t0)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                imb = compute_weight_imbalance(model)
                print(f"  {opt_name:6s} | Epoch {epoch+1:3d} | "
                      f"Train Loss: {tr_loss:.4f} | "
                      f"Test Acc: {te_acc*100:.2f}% | "
                      f"Imbalance: {imb:.2f}")

        wall_time = time.time() - t0
        results[opt_name] = {
            'train_losses': train_losses,
            'test_losses': test_losses,
            'test_accs': test_accs,
            'times': times,
            'wall_time': wall_time,
            'final_test_acc': test_accs[-1],
            'final_train_loss': train_losses[-1],
            'best_test_acc': max(test_accs),
        }

    # ── Summary ──
    adam = results['Adam']
    orion = results['ORION']

    print(f"\n  {'-'*55}")
    print(f"  SUMMARY: {test_name}")
    print(f"  {'-'*55}")
    print(f"  Adam  -> Final Test Acc: {adam['final_test_acc']*100:.2f}%  "
          f"| Best: {adam['best_test_acc']*100:.2f}%  "
          f"| Time: {adam['wall_time']:.1f}s")
    print(f"  ORION -> Final Test Acc: {orion['final_test_acc']*100:.2f}%  "
          f"| Best: {orion['best_test_acc']*100:.2f}%  "
          f"| Time: {orion['wall_time']:.1f}s")

    acc_diff = (orion['final_test_acc'] - adam['final_test_acc']) * 100
    sign = '+' if acc_diff >= 0 else ''
    print(f"  ORION vs Adam accuracy delta: {sign}{acc_diff:.2f}%")

    # Speedup: how many epochs ORION needs to reach Adam's final accuracy
    adam_final_acc = adam['final_test_acc']
    orion_accs = orion['test_accs']
    speedup_epoch = next((i for i, a in enumerate(orion_accs) if a >= adam_final_acc), None)
    if speedup_epoch is not None and speedup_epoch < n_epochs - 1:
        speedup = n_epochs / (speedup_epoch + 1)
        print(f"  ORION reaches Adam's final acc at epoch {speedup_epoch+1}/{n_epochs} "
              f"-> {speedup:.1f}x speedup")
    elif orion['final_test_acc'] < adam['final_test_acc']:
        print(f"  ORION did NOT reach Adam's final accuracy")
    else:
        print(f"  ORION matched/exceeded Adam (both converged fully)")

    return results


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 65)
    print("  ORION vs Adam — Comprehensive Comparison")
    print("  Testing on MNIST Classification with ReLU MLPs")
    print("=" * 65)

    # Load data
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"\n  Data loaded: {X_train.shape[0]} train, {X_test.shape[0]} test samples")

    all_results = {}

    # ── Test 1: Standard 3-layer MLP, no imbalance ──
    all_results['T1'] = run_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 256, 128, 10],
        imbalance=1.0,
        n_epochs=20,
        lr=1e-3,
        seed=42,
        test_name="Test 1: Standard 3-layer MLP (no imbalance)"
    )

    # ── Test 2: Standard 3-layer MLP, 10x imbalance ──
    all_results['T2'] = run_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 256, 128, 10],
        imbalance=10.0,
        n_epochs=20,
        lr=1e-3,
        seed=42,
        test_name="Test 2: Standard 3-layer MLP (10x imbalance)"
    )

    # ── Test 3: Deep 5-layer MLP, 10x imbalance ──
    all_results['T3'] = run_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 256, 256, 128, 64, 10],
        imbalance=10.0,
        n_epochs=30,
        lr=1e-3,
        seed=42,
        test_name="Test 3: Deep 5-layer MLP (10x imbalance)"
    )

    # ── Test 4: Deep 5-layer MLP, no imbalance ──
    all_results['T4'] = run_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 256, 256, 128, 64, 10],
        imbalance=1.0,
        n_epochs=30,
        lr=1e-3,
        seed=42,
        test_name="Test 4: Deep 5-layer MLP (no imbalance)"
    )

    # ── Test 5: Wide shallow MLP, 20x imbalance (stress test) ──
    all_results['T5'] = run_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 512, 512, 10],
        imbalance=20.0,
        n_epochs=20,
        lr=1e-3,
        seed=42,
        test_name="Test 5: Wide MLP (20x imbalance — stress test)"
    )

    # ─────────────────────────────────────────────────────
    # FINAL SUMMARY
    # ─────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 65)
    print(f"  {'Test':<45} {'Adam':>8} {'ORION':>8} {'Delta':>8}")
    print(f"  {'-'*45} {'-'*8} {'-'*8} {'-'*8}")

    for key, label in [
        ('T1', 'Standard MLP, no imbalance'),
        ('T2', 'Standard MLP, 10x imbalance'),
        ('T3', 'Deep MLP, 10x imbalance'),
        ('T4', 'Deep MLP, no imbalance'),
        ('T5', 'Wide MLP, 20x imbalance'),
    ]:
        r = all_results[key]
        a_acc = r['Adam']['best_test_acc'] * 100
        o_acc = r['ORION']['best_test_acc'] * 100
        delta = o_acc - a_acc
        sign = '+' if delta >= 0 else ''
        print(f"  {label:<45} {a_acc:>7.2f}% {o_acc:>7.2f}% {sign}{delta:>6.2f}%")

    print("=" * 65)
    print("  All tests complete.")
    print("=" * 65)

