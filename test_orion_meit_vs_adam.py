"""
Test 2: ORION + ME-IT vs Adam — Full Comparison
================================================
Compares four optimizers:
  1. Adam (baseline)
  2. ORION (gauge-fixing + Adam)
  3. Adam + ME-IT (Adam with periodic monomial teleportation)
  4. ORION + ME-IT (gauge-fixing + monomial teleportation + Adam)

ME-IT = Monomial Equivalence - Interleaved Training
  Periodically applies random loss-preserving monomial matrix transforms
  (permutation × positive diagonal scaling) to "teleport" parameters
  along the loss level set to regions with steeper gradients.

Run:  python test_orion_meit_vs_adam.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import copy

# -------------------------------------------------------------
# ORION Optimizer
# -------------------------------------------------------------
class ORION(torch.optim.Optimizer):
    """
    ORION: Orbit-Reduced Invariant Optimization for Networks
    Gauge-fixing + Adam.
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
        if self.model is None:
            return
        linear_layers = [m for m in self.model.modules()
                         if isinstance(m, nn.Linear)]
        for i in range(len(linear_layers) - 1):
            W1 = linear_layers[i].weight
            W2 = linear_layers[i + 1].weight
            row_norms = W1.norm(dim=1).clamp(min=1e-8)
            col_norms = W2.norm(dim=0).clamp(min=1e-8)
            scale = (col_norms / row_norms).sqrt()
            d = self.gauge_damping
            scale = torch.ones_like(scale) * (1 - d) + scale * d
            W1.data.mul_(scale.unsqueeze(1))
            W2.data.mul_((1.0 / scale).unsqueeze(0))
            if linear_layers[i].bias is not None:
                linear_layers[i].bias.data.mul_(scale)

    @torch.no_grad()
    def step(self, closure=None):
        self._step_count += 1
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self._step_count % self.gauge_interval == 0:
            self.gauge_fix()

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
        """
        Args:
            model: nn.Module with Linear + ReLU layers
            teleport_interval: apply transform every N training steps
            scale_std: std of log-scaling (larger = more aggressive teleportation)
            seed: random seed for reproducibility
        """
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
        """
        Apply random monomial transform to all consecutive linear layer pairs.
        """
        linear_layers = [m for m in self.model.modules()
                         if isinstance(m, nn.Linear)]

        if len(linear_layers) < 2:
            return

        for i in range(len(linear_layers) - 1):
            W1 = linear_layers[i].weight       # (n, in)
            W2 = linear_layers[i + 1].weight   # (out, n)
            n = W1.shape[0]  # hidden dimension

            # -- Random Permutation --
            perm = torch.randperm(n, generator=self.rng)
            perm_inv = torch.argsort(perm)

            # -- Random Positive Diagonal Scaling --
            # D_ii = exp(Normal(0, scale_std))
            log_scale = torch.randn(n, generator=self.rng) * self.scale_std
            D = torch.exp(log_scale)          # positive diagonal
            D_inv = 1.0 / D

            # -- Apply M = D * P to W1: W1_new = D * P * W1 --
            W1_permuted = W1.data[perm]               # P * W1
            W1.data.copy_(D.unsqueeze(1) * W1_permuted)  # D * (P * W1)

            # -- Apply M^{-1} = P^T * D^{-1} to W2: W2_new = W2 * P^T * D^{-1} --
            # (W2 * P^T)[:, j] = W2[:, perm[j]]  →  use perm, not perm_inv
            W2_permuted = W2.data[:, perm]             # W2 * P^T
            W2.data.copy_(W2_permuted * D_inv.unsqueeze(0))  # (W2 * P^T) * D^{-1}

            # -- Transform bias: b1_new = M * b1 = D * P * b1 --
            if linear_layers[i].bias is not None:
                b1 = linear_layers[i].bias
                b1_permuted = b1.data[perm]
                b1.data.copy_(D * b1_permuted)

        self.n_teleports += 1

    def step(self):
        """Call after each optimizer step. Applies teleport if interval reached."""
        self.step_count += 1
        if self.step_count % self.teleport_interval == 0:
            self.teleport()

    def verify_invariance(self, model_before, X_sample):
        """Verify that teleportation preserved the function (for debugging)."""
        with torch.no_grad():
            y_before = model_before(X_sample)
            y_after = self.model(X_sample)
            diff = (y_before - y_after).abs().max().item()
            return diff


# -------------------------------------------------------------
# Model Factory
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


# -------------------------------------------------------------
# Data Loading
# -------------------------------------------------------------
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


# -------------------------------------------------------------
# Training & Evaluation
# -------------------------------------------------------------
def train_one_epoch(model, optimizer, X, y, batch_size=256, meit=None):
    """Train one epoch. If meit is provided, call meit.step() after each batch."""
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

        # ME-IT step (teleport if interval reached)
        if meit is not None:
            meit.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, X, y, batch_size=1024):
    """Return (loss, accuracy)."""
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


# -------------------------------------------------------------
# Full Comparison
# -------------------------------------------------------------
def run_full_comparison(X_train, y_train, X_test, y_test,
                        dims, imbalance, n_epochs, lr, seed,
                        teleport_interval=50, scale_std=0.3,
                        test_name="Test"):
    """
    Compare 4 methods:
      1. Adam
      2. ORION (gauge-fix + Adam)
      3. Adam + ME-IT (Adam + monomial teleportation)
      4. ORION + ME-IT (gauge-fix + teleportation + Adam)
    """
    print(f"\n{'='*70}")
    print(f"  {test_name}")
    print(f"  Arch: {dims} | Imbalance: {imbalance}x | LR: {lr}")
    print(f"  ME-IT: teleport every {teleport_interval} steps, scale_std={scale_std}")
    print(f"{'='*70}")

    methods = {
        'Adam':          {'use_orion': False, 'use_meit': False},
        'ORION':         {'use_orion': True,  'use_meit': False},
        'Adam+ME-IT':    {'use_orion': False, 'use_meit': True},
        'ORION+ME-IT':   {'use_orion': True,  'use_meit': True},
    }

    results = {}

    for method_name, cfg in methods.items():
        # Create model from same seed
        model = make_mlp(dims, imbalance=imbalance, seed=seed)

        # Create optimizer
        if cfg['use_orion']:
            optimizer = ORION(model.parameters(), lr=lr,
                              gauge_interval=1, gauge_damping=0.1,
                              model=model)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Create ME-IT handler
        meit = None
        if cfg['use_meit']:
            meit = MEIT(model,
                        teleport_interval=teleport_interval,
                        scale_std=scale_std,
                        seed=seed + 1000)

        # Verify ME-IT invariance on first teleport (debug)
        if meit is not None:
            X_sample = X_test[:10]
            model_copy = copy.deepcopy(model)
            with torch.no_grad():
                y_before = model_copy(X_sample)
            meit.teleport()
            with torch.no_grad():
                y_after = model(X_sample)
            diff = (y_before - y_after).abs().max().item()
            print(f"  [{method_name}] ME-IT invariance check: max diff = {diff:.2e} "
                  f"({'PASS' if diff < 1e-4 else 'FAIL'})")
            # Reset model to original
            model = make_mlp(dims, imbalance=imbalance, seed=seed)
            if cfg['use_orion']:
                optimizer = ORION(model.parameters(), lr=lr,
                                  gauge_interval=1, gauge_damping=0.1,
                                  model=model)
            else:
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            meit = MEIT(model,
                        teleport_interval=teleport_interval,
                        scale_std=scale_std,
                        seed=seed + 1000)

        train_losses = []
        test_losses = []
        test_accs = []

        t0 = time.time()
        for epoch in range(n_epochs):
            tr_loss = train_one_epoch(model, optimizer, X_train, y_train,
                                     meit=meit)
            te_loss, te_acc = evaluate(model, X_test, y_test)

            train_losses.append(tr_loss)
            test_losses.append(te_loss)
            test_accs.append(te_acc)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                extra = ""
                if meit is not None:
                    extra = f" | Teleports: {meit.n_teleports}"
                print(f"  {method_name:14s} | Epoch {epoch+1:3d} | "
                      f"Train: {tr_loss:.4f} | "
                      f"Test Acc: {te_acc*100:.2f}%{extra}")

        wall_time = time.time() - t0
        results[method_name] = {
            'train_losses': train_losses,
            'test_losses': test_losses,
            'test_accs': test_accs,
            'wall_time': wall_time,
            'final_test_acc': test_accs[-1],
            'final_train_loss': train_losses[-1],
            'best_test_acc': max(test_accs),
            'n_teleports': meit.n_teleports if meit else 0,
        }

    # -- Summary Table --
    print(f"\n  {'-'*60}")
    print(f"  SUMMARY: {test_name}")
    print(f"  {'-'*60}")
    print(f"  {'Method':<15} {'Final Acc':>10} {'Best Acc':>10} "
          f"{'Final Loss':>11} {'Time':>7}")
    print(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*11} {'-'*7}")

    adam_best = results['Adam']['best_test_acc']

    for name in methods:
        r = results[name]
        delta = (r['best_test_acc'] - adam_best) * 100
        sign = '+' if delta >= 0 else ''
        print(f"  {name:<15} {r['final_test_acc']*100:>9.2f}% "
              f"{r['best_test_acc']*100:>9.2f}% "
              f"{r['final_train_loss']:>11.4f} "
              f"{r['wall_time']:>6.1f}s  "
              f"({sign}{delta:.2f}% vs Adam)")

    # Speedup analysis
    print(f"\n  Convergence Speedup (epochs to reach Adam's best accuracy):")
    for name in methods:
        if name == 'Adam':
            continue
        accs = results[name]['test_accs']
        hit = next((i for i, a in enumerate(accs) if a >= adam_best), None)
        if hit is not None:
            speedup = n_epochs / (hit + 1)
            print(f"    {name:<14} -> epoch {hit+1}/{n_epochs} ({speedup:.1f}x speedup)")
        else:
            print(f"    {name:<14} -> did not reach Adam's best accuracy")

    return results


# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 70)
    print("  ORION + ME-IT vs Adam — Full 4-Way Comparison")
    print("  Testing on MNIST Classification with ReLU MLPs")
    print("=" * 70)

    # Load data
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"\n  Data loaded: {X_train.shape[0]} train, {X_test.shape[0]} test samples")

    all_results = {}

    # -- Test 1: 3-layer MLP, 10x imbalance (ORION's sweet spot) --
    all_results['T1'] = run_full_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 256, 128, 10],
        imbalance=10.0,
        n_epochs=25,
        lr=1e-3,
        seed=42,
        teleport_interval=50,
        scale_std=0.3,
        test_name="Test 1: 3-layer MLP, 10x imbalance"
    )

    # -- Test 2: Deep 5-layer MLP, 10x imbalance --
    all_results['T2'] = run_full_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 256, 256, 128, 64, 10],
        imbalance=10.0,
        n_epochs=30,
        lr=1e-3,
        seed=42,
        teleport_interval=40,
        scale_std=0.25,
        test_name="Test 2: Deep 5-layer MLP, 10x imbalance"
    )

    # -- Test 3: Standard network, NO imbalance --
    # (Tests whether ME-IT helps even when starting balanced)
    all_results['T3'] = run_full_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 256, 128, 10],
        imbalance=1.0,
        n_epochs=25,
        lr=1e-3,
        seed=42,
        teleport_interval=50,
        scale_std=0.2,
        test_name="Test 3: 3-layer MLP, NO imbalance (natural drift test)"
    )

    # -- Test 4: Wide + Deep, extreme imbalance (stress test) --
    all_results['T4'] = run_full_comparison(
        X_train, y_train, X_test, y_test,
        dims=[784, 512, 256, 128, 64, 10],
        imbalance=20.0,
        n_epochs=30,
        lr=1e-3,
        seed=42,
        teleport_interval=30,
        scale_std=0.3,
        test_name="Test 4: Wide+Deep MLP, 20x imbalance (stress test)"
    )

    # -----------------------------------------------------
    # GRAND SUMMARY
    # -----------------------------------------------------
    print("\n" + "=" * 70)
    print("  GRAND SUMMARY — All Tests")
    print("=" * 70)
    print(f"  {'Test':<35} {'Adam':>8} {'ORION':>8} "
          f"{'A+MEIT':>8} {'O+MEIT':>8}")
    print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    for key, label in [
        ('T1', '3L MLP, 10x imbalance'),
        ('T2', '5L MLP, 10x imbalance'),
        ('T3', '3L MLP, no imbalance'),
        ('T4', '5L MLP, 20x imbalance'),
    ]:
        r = all_results[key]
        vals = []
        for m in ['Adam', 'ORION', 'Adam+ME-IT', 'ORION+ME-IT']:
            vals.append(r[m]['best_test_acc'] * 100)
        print(f"  {label:<35} {vals[0]:>7.2f}% {vals[1]:>7.2f}% "
              f"{vals[2]:>7.2f}% {vals[3]:>7.2f}%")

    # Find overall winner
    print(f"\n  {'-'*60}")
    print("  Delta vs Adam (positive = better):")
    for key, label in [
        ('T1', '3L MLP, 10x imbalance'),
        ('T2', '5L MLP, 10x imbalance'),
        ('T3', '3L MLP, no imbalance'),
        ('T4', '5L MLP, 20x imbalance'),
    ]:
        r = all_results[key]
        adam_acc = r['Adam']['best_test_acc'] * 100
        for m in ['ORION', 'Adam+ME-IT', 'ORION+ME-IT']:
            d = r[m]['best_test_acc'] * 100 - adam_acc
            sign = '+' if d >= 0 else ''
            print(f"    {label:<25} {m:<14} {sign}{d:.2f}%")

    print("\n" + "=" * 70)
    print("  All tests complete.")
    print("=" * 70)

