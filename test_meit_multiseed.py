"""
ME-IT vs Baselines — Multi-Seed Comparison (Paper-Faithful Implementation)
============================================================================
Implements ME-IT as described in:
  "Monomial Matrix Relocation on the Loss Function Level-Set of FNNs"
  (Soysal et al., APSIPA ASC 2025)

Paper algorithm (RELOCATE then DESCEND):
  1. RELOCATE: Use gradient from previous step to compute D (Eq. 16-17),
     apply monomial transform M=D*P to weights (loss-preserving)
  2. DESCEND: Forward pass at relocated point, backward, optimizer step
     → gradient is naturally at the relocated parameterization

Key: D is gradient-guided (not random), clamped to [1-eps, 1+eps]

Run:  python test_meit_multiseed.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================
# ME-IT: Paper-Faithful Implementation
# =============================================================
class MEIT:
    """
    Monomial Equivalence - Interleaved Training.

    RELOCATE-then-DESCEND: Applied BEFORE each forward pass.
    Uses gradient from previous step to guide the diagonal scaling D.
    The gradient at the relocated point is naturally computed by the
    subsequent forward/backward pass.
    """

    def __init__(self, model, epsilon=0.2, apply_every=1, seed=None):
        self.model = model
        self.epsilon = epsilon
        self.apply_every = apply_every
        self.step_count = 0
        self.n_teleports = 0
        if seed is not None:
            self.rng = torch.Generator().manual_seed(seed)
        else:
            self.rng = torch.Generator().manual_seed(
                int(torch.randint(0, 2**31, (1,)).item()))

    @torch.no_grad()
    def _compute_D(self, W1, W2, b1):
        """
        Compute gradient-guided D from previous step's gradient norms.

        For neuron j:
          a_j = ||grad_W2[:, j]||^2  (outgoing gradient norm)
          b_j = ||grad_W1[j, :]||^2 + grad_b1[j]^2  (incoming gradient norm)
          d_j = (b_j / a_j)^{1/8}  (balances gradient flow)
          d_j = clamp(d_j, [1-eps, 1+eps])

        If no gradients available (first step), returns all-ones (no scaling).
        """
        n = W1.shape[0]

        if W1.grad is None or W2.grad is None:
            return torch.ones(n)

        # Outgoing gradient norm per neuron
        a = (W2.grad ** 2).sum(dim=0)  # shape: (n,)

        # Incoming gradient norm per neuron
        b = (W1.grad ** 2).sum(dim=1)  # shape: (n,)
        if b1 is not None and b1.grad is not None:
            b = b + b1.grad ** 2

        # Optimal d_j = (b_j / a_j)^{1/8}
        safe_a = torch.clamp(a, min=1e-12)
        D = (b / safe_a).pow(1.0 / 8.0)

        # Clamp for stability (Eq. 17)
        D = D.clamp(1.0 - self.epsilon, 1.0 + self.epsilon)
        return D

    @torch.no_grad()
    def relocate(self):
        """Apply ME-IT relocation to weights only. Call BEFORE forward pass."""
        linear_layers = [m for m in self.model.modules()
                         if isinstance(m, nn.Linear)]
        if len(linear_layers) < 2:
            return

        for i in range(len(linear_layers) - 1):
            W1 = linear_layers[i].weight       # (n, in)
            W2 = linear_layers[i + 1].weight   # (out, n)
            b1 = linear_layers[i].bias         # (n,) or None
            n = W1.shape[0]

            # Gradient-guided D
            D = self._compute_D(W1, W2, b1)
            D_inv = 1.0 / D

            # Random permutation
            perm = torch.randperm(n, generator=self.rng)

            # W1_new = D * P * W1
            W1.data.copy_(D.unsqueeze(1) * W1.data[perm])

            # W2_new = W2 * P^T * D^{-1}
            W2.data.copy_(W2.data[:, perm] * D_inv.unsqueeze(0))

            # b1_new = D * P * b1
            if b1 is not None:
                b1.data.copy_(D * b1.data[perm])

        self.n_teleports += 1

    def step(self):
        """Call BEFORE each forward pass."""
        self.step_count += 1
        if self.step_count % self.apply_every == 0:
            self.relocate()


# =============================================================
# Helpers
# =============================================================
def make_mlp(dims, imbalance=1.0, seed=42):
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
    try:
        from torchvision import datasets, transforms
        train_ds = datasets.MNIST('./data', train=True, download=True,
                                  transform=transforms.ToTensor())
        test_ds = datasets.MNIST('./data', train=False, download=True,
                                 transform=transforms.ToTensor())
        return (train_ds.data.float().view(-1, 784) / 255.0, train_ds.targets,
                test_ds.data.float().view(-1, 784) / 255.0, test_ds.targets)
    except Exception:
        torch.manual_seed(0)
        W = torch.randn(784, 10) * 0.1
        Xt = torch.randn(10000, 784)
        yt = (Xt @ W + 0.5 * torch.randn(10000, 10)).argmax(1)
        Xe = torch.randn(2000, 784)
        ye = (Xe @ W + 0.5 * torch.randn(2000, 10)).argmax(1)
        return Xt, yt, Xe, ye


def verify_invariance(model, seed=42):
    """Verify ME-IT preserves network output."""
    X = torch.randn(10, model[0].in_features)
    # Populate gradients for gradient-guided D
    model(X).sum().backward()
    with torch.no_grad():
        y_before = model(X).clone()
    meit = MEIT(model, epsilon=0.2, seed=seed)
    meit.relocate()
    with torch.no_grad():
        y_after = model(X)
    return (y_before - y_after).abs().max().item()


# =============================================================
# Training: RELOCATE then DESCEND (paper order)
# =============================================================
def train_one_epoch(model, optimizer, X, y, batch_size=256, meit=None):
    model.train()
    n = X.size(0)
    perm = torch.randperm(n)
    total_loss = 0.0
    n_batches = 0

    for i in range(0, n, batch_size):
        idx = perm[i:i + batch_size]
        xb, yb = X[idx], y[idx]

        # 1. RELOCATE (before forward) — uses grad from previous step
        if meit is not None:
            meit.step()

        # 2. DESCEND — gradient is naturally at relocated point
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
    model.eval()
    correct = 0
    total_loss = 0.0
    nb = 0
    for i in range(0, X.size(0), batch_size):
        xb, yb = X[i:i+batch_size], y[i:i+batch_size]
        pred = model(xb)
        total_loss += F.cross_entropy(pred, yb).item()
        correct += (pred.argmax(1) == yb).sum().item()
        nb += 1
    return total_loss / nb, correct / X.size(0)


# =============================================================
# Single-seed run
# =============================================================
def run_one(X_train, y_train, X_test, y_test,
            dims, imbalance, n_epochs, lr, seed,
            opt_type='sgd', use_meit=False,
            epsilon=0.2, apply_every=1,
            batch_size=256, momentum=0.9):
    model = make_mlp(dims, imbalance=imbalance, seed=seed)
    if opt_type == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    meit = None
    if use_meit:
        meit = MEIT(model, epsilon=epsilon, apply_every=apply_every,
                    seed=seed + 1000)

    train_losses, test_accs = [], []
    t0 = time.time()
    for epoch in range(n_epochs):
        tr_loss = train_one_epoch(model, optimizer, X_train, y_train,
                                  batch_size=batch_size, meit=meit)
        _, te_acc = evaluate(model, X_test, y_test)
        train_losses.append(tr_loss)
        test_accs.append(te_acc)
    wall_time = time.time() - t0
    return {
        'train_losses': train_losses, 'test_accs': test_accs,
        'best_test_acc': max(test_accs), 'final_test_acc': test_accs[-1],
        'final_train_loss': train_losses[-1], 'wall_time': wall_time,
        'n_teleports': meit.n_teleports if meit else 0,
    }


# =============================================================
# Multi-seed experiment
# =============================================================
def run_experiment(X_train, y_train, X_test, y_test, config):
    name = config['name']
    dims = config['dims']
    seeds = config['seeds']
    opt_type = config['opt_type']
    epsilon = config['epsilon']
    apply_every = config.get('apply_every', 1)
    bpe = 60000 // config.get('batch_size', 256)

    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"  Arch: {dims} | Imbalance: {config['imbalance']}x")
    print(f"  {opt_type.upper()} lr={config['lr']} | Epochs: {config['n_epochs']}")
    print(f"  ME-IT: eps={epsilon}, every {apply_every} step(s) "
          f"(~{bpe//apply_every}/epoch)")
    print(f"  Seeds: {seeds}")
    print(f"{'='*70}")

    model_ck = make_mlp(dims, imbalance=config['imbalance'], seed=seeds[0])
    diff = verify_invariance(model_ck, seed=seeds[0])
    print(f"  Invariance: {diff:.2e} ({'PASS' if diff < 1e-4 else 'FAIL'})")

    opt_label = opt_type.upper()
    mn = [opt_label, f'{opt_label}+ME-IT']
    all_res = []

    for i, seed in enumerate(seeds):
        print(f"\n  --- Seed {seed} ({i+1}/{len(seeds)}) ---")
        sr = {}
        for label, use_m in zip(mn, [False, True]):
            sr[label] = run_one(
                X_train, y_train, X_test, y_test,
                dims, config['imbalance'], config['n_epochs'], config['lr'],
                seed, opt_type=opt_type, use_meit=use_m,
                epsilon=epsilon, apply_every=apply_every,
                batch_size=config.get('batch_size', 256),
                momentum=config.get('momentum', 0.9))
        b, m = sr[mn[0]], sr[mn[1]]
        d = (m['best_test_acc'] - b['best_test_acc']) * 100
        s = '+' if d >= 0 else ''
        print(f"  {mn[0]:<12} Best={b['best_test_acc']*100:.2f}%  "
              f"Final={b['final_test_acc']*100:.2f}%  "
              f"Loss={b['final_train_loss']:.4f}  T={b['wall_time']:.1f}s")
        print(f"  {mn[1]:<12} Best={m['best_test_acc']*100:.2f}%  "
              f"Final={m['final_test_acc']*100:.2f}%  "
              f"Loss={m['final_train_loss']:.4f}  T={m['wall_time']:.1f}s  "
              f"({s}{d:.2f}%) Tel={m['n_teleports']}")
        all_res.append(sr)

    return aggregate(all_res, name, config, mn)


def aggregate(all_res, name, config, mn):
    agg = {}
    for m in mn:
        ba = [r[m]['best_test_acc'] for r in all_res]
        fa = [r[m]['final_test_acc'] for r in all_res]
        fl = [r[m]['final_train_loss'] for r in all_res]
        ti = [r[m]['wall_time'] for r in all_res]
        ac = np.array([r[m]['test_accs'] for r in all_res])
        lc = np.array([r[m]['train_losses'] for r in all_res])
        agg[m] = {
            'best_acc_mean': np.mean(ba), 'best_acc_std': np.std(ba),
            'final_acc_mean': np.mean(fa), 'final_acc_std': np.std(fa),
            'final_loss_mean': np.mean(fl), 'final_loss_std': np.std(fl),
            'time_mean': np.mean(ti), 'time_std': np.std(ti),
            'acc_curve_mean': ac.mean(0), 'acc_curve_std': ac.std(0),
            'loss_curve_mean': lc.mean(0), 'loss_curve_std': lc.std(0),
        }
    ns = len(all_res)
    wins = sum(1 for r in all_res if r[mn[1]]['best_test_acc'] > r[mn[0]]['best_test_acc'] + 1e-4)
    ties = sum(1 for r in all_res if abs(r[mn[1]]['best_test_acc'] - r[mn[0]]['best_test_acc']) <= 1e-4)
    agg['meta'] = {'name': name, 'n_seeds': ns, 'wins': wins, 'ties': ties,
                   'losses': ns-wins-ties, 'win_rate': wins/ns, 'config': config,
                   'all_seed_results': all_res, 'method_names': mn}
    return agg


# =============================================================
# Summary & Interpretation
# =============================================================
def print_summary(agg):
    meta = agg['meta']
    mn = meta['method_names']
    ba, me = agg[mn[0]], agg[mn[1]]
    print(f"\n{'='*70}")
    print(f"  RESULTS: {meta['name']}")
    print(f"{'='*70}")
    print(f"\n  {'Metric':<28} {mn[0]:>18} {mn[1]:>18}")
    print(f"  {'-'*28} {'-'*18} {'-'*18}")
    print(f"  {'Best Test Acc':<28} "
          f"{ba['best_acc_mean']*100:>7.2f}% +/- {ba['best_acc_std']*100:.2f}  "
          f"{me['best_acc_mean']*100:>7.2f}% +/- {me['best_acc_std']*100:.2f}")
    print(f"  {'Final Test Acc':<28} "
          f"{ba['final_acc_mean']*100:>7.2f}% +/- {ba['final_acc_std']*100:.2f}  "
          f"{me['final_acc_mean']*100:>7.2f}% +/- {me['final_acc_std']*100:.2f}")
    print(f"  {'Final Train Loss':<28} "
          f"{ba['final_loss_mean']:>8.4f} +/- {ba['final_loss_std']:.4f}  "
          f"{me['final_loss_mean']:>8.4f} +/- {me['final_loss_std']:.4f}")
    print(f"  {'Avg Wall Time':<28} "
          f"{ba['time_mean']:>7.1f}s +/- {ba['time_std']:.1f}   "
          f"{me['time_mean']:>7.1f}s +/- {me['time_std']:.1f}")
    db = (me['best_acc_mean'] - ba['best_acc_mean']) * 100
    df = (me['final_acc_mean'] - ba['final_acc_mean']) * 100
    print(f"\n  ME-IT delta (best acc):  {'+' if db>=0 else ''}{db:.2f}%")
    print(f"  ME-IT delta (final acc): {'+' if df>=0 else ''}{df:.2f}%")
    print(f"  Win/Tie/Loss: {meta['wins']}/{meta['ties']}/{meta['losses']} "
          f"(win rate: {meta['win_rate']*100:.0f}%)")
    print(f"\n  Per-seed breakdown:")
    print(f"  {'':>8}  {mn[0]:>10}  {mn[1]:>10}  {'Delta':>8}  {'Winner':>8}")
    print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*8}")
    for r in meta['all_seed_results']:
        a, m = r[mn[0]]['best_test_acc'], r[mn[1]]['best_test_acc']
        d = (m - a) * 100
        w = 'ME-IT' if d > 0.01 else (mn[0].split('+')[0] if d < -0.01 else 'Tie')
        print(f"  {'':>8}  {a*100:>9.2f}%  {m*100:>9.2f}%  "
              f"{'+' if d>=0 else ''}{d:>6.2f}%  {w:>8}")


def interpret_results(all_exp):
    print(f"\n{'#'*70}")
    print(f"  INTERPRETATION OF RESULTS")
    print(f"{'#'*70}")
    for _, agg in all_exp.items():
        meta = agg['meta']
        mn = meta['method_names']
        cfg = meta['config']
        delta = (agg[mn[1]]['best_acc_mean'] - agg[mn[0]]['best_acc_mean']) * 100
        wr = meta['win_rate']
        opt = cfg['opt_type'].upper()
        print(f"\n  --- {meta['name']} ---")
        print(f"  > {opt} lr={cfg['lr']}, eps={cfg['epsilon']}, "
              f"every {cfg.get('apply_every',1)} step(s)")
        if cfg['imbalance'] > 1:
            print(f"  > {cfg['imbalance']}x weight imbalance")
        if delta > 0.2:
            print(f"  > ME-IT IMPROVES by {delta:+.2f}%  [WIN RATE: {wr*100:.0f}%]")
        elif delta > 0.05:
            print(f"  > ME-IT shows modest improvement: {delta:+.2f}%  "
                  f"[WIN RATE: {wr*100:.0f}%]")
        elif delta > -0.1:
            print(f"  > ME-IT comparable: {delta:+.2f}%  [WIN RATE: {wr*100:.0f}%]")
        else:
            print(f"  > ME-IT underperforms: {delta:+.2f}%  [WIN RATE: {wr*100:.0f}%]")
        ld = agg[mn[1]]['final_loss_mean'] - agg[mn[0]]['final_loss_mean']
        if ld < -0.005:
            print(f"  > Lower training loss ({ld:+.4f}) → better optimization")
        elif ld > 0.005:
            print(f"  > Higher training loss ({ld:+.4f})")
        tp = (agg[mn[1]]['time_mean'] / agg[mn[0]]['time_mean'] - 1) * 100
        print(f"  > Time overhead: {tp:+.1f}%")

    print(f"\n  {'='*60}")
    print(f"  OVERALL CONCLUSION")
    print(f"  {'='*60}")
    for label in ['sgd', 'adam']:
        exps = {k: v for k, v in all_exp.items() if v['meta']['config']['opt_type'] == label}
        if not exps:
            continue
        ds = [(v[v['meta']['method_names'][1]]['best_acc_mean'] -
               v[v['meta']['method_names'][0]]['best_acc_mean']) * 100
              for v in exps.values()]
        avg = np.mean(ds)
        print(f"\n  {label.upper()} ({len(exps)} exps): avg delta = {avg:+.2f}%")

    print(f"\n  Paper ref: ~0.3% over CAWR, SGD lr=0.1, 100 epochs, 784-128-64-10")


# =============================================================
# Plotting
# =============================================================
def plot_all(all_exp, filename='meit_multiseed_results.png'):
    ne = len(all_exp)
    fig, axes = plt.subplots(ne, 2, figsize=(14, 4.5*ne))
    if ne == 1: axes = axes.reshape(1, -1)
    fig.suptitle("ME-IT (Paper-Faithful) — Multi-Seed Comparison",
                 fontsize=14, fontweight='bold', y=1.01)
    for row, (_, agg) in enumerate(all_exp.items()):
        mn = agg['meta']['method_names']
        ba, me, meta = agg[mn[0]], agg[mn[1]], agg['meta']
        ep = np.arange(1, len(ba['acc_curve_mean'])+1)
        ax = axes[row, 0]
        ax.plot(ep, ba['acc_curve_mean']*100, '-', color='#2196F3', lw=2, label=mn[0])
        ax.fill_between(ep, (ba['acc_curve_mean']-ba['acc_curve_std'])*100,
                        (ba['acc_curve_mean']+ba['acc_curve_std'])*100, color='#2196F3', alpha=.15)
        ax.plot(ep, me['acc_curve_mean']*100, '-', color='#F44336', lw=2, label=mn[1])
        ax.fill_between(ep, (me['acc_curve_mean']-me['acc_curve_std'])*100,
                        (me['acc_curve_mean']+me['acc_curve_std'])*100, color='#F44336', alpha=.15)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Test Acc (%)')
        ax.set_title(f"{meta['name']}\nTest Acc ({meta['n_seeds']} seeds)")
        ax.legend(loc='lower right'); ax.grid(True, alpha=.3)
        ax = axes[row, 1]
        ax.plot(ep, ba['loss_curve_mean'], '-', color='#2196F3', lw=2, label=mn[0])
        ax.fill_between(ep, np.maximum(ba['loss_curve_mean']-ba['loss_curve_std'],0),
                        ba['loss_curve_mean']+ba['loss_curve_std'], color='#2196F3', alpha=.15)
        ax.plot(ep, me['loss_curve_mean'], '-', color='#F44336', lw=2, label=mn[1])
        ax.fill_between(ep, np.maximum(me['loss_curve_mean']-me['loss_curve_std'],0),
                        me['loss_curve_mean']+me['loss_curve_std'], color='#F44336', alpha=.15)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
        ax.set_title('Training Loss'); ax.legend(); ax.grid(True, alpha=.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved to: {filename}")


def plot_win(all_exp, filename='meit_win_rates.png'):
    ns, wr, cs = [], [], []
    for _, agg in all_exp.items():
        meta = agg['meta']
        ns.append(meta['name'].replace('Exp ', '').replace(': ', '\n'))
        w = meta['win_rate']*100; wr.append(w)
        cs.append('#4CAF50' if w>=50 else '#FF9800' if w>0 else '#F44336')
    fig, ax = plt.subplots(figsize=(max(10, 3*len(ns)), 5))
    bars = ax.bar(range(len(ns)), wr, color=cs, alpha=.85, edgecolor='black')
    ax.axhline(50, color='gray', ls='--', alpha=.5)
    ax.set_xticks(range(len(ns))); ax.set_xticklabels(ns, fontsize=8)
    ax.set_ylabel('Win Rate (%)'); ax.set_title('ME-IT Win Rate', fontweight='bold')
    ax.set_ylim(0, 105); ax.grid(True, alpha=.3, axis='y')
    for b, w in zip(bars, wr):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+1.5,
                f'{w:.0f}%', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"  Plot saved to: {filename}")


# =============================================================
# MAIN
# =============================================================
if __name__ == '__main__':
    print("=" * 70)
    print("  ME-IT (Paper-Faithful) — Multi-Seed Comparison")
    print("  RELOCATE-then-DESCEND, Gradient-Guided D")
    print("=" * 70)

    X_tr, y_tr, X_te, y_te = load_mnist()
    print(f"\n  Data: {X_tr.shape[0]} train, {X_te.shape[0]} test")

    SEEDS = [42, 123, 7, 2024, 99]

    configs = [
        # Paper-like: SGD lr=0.1, eps=0.15, every step
        {
            'name': 'Exp 1: SGD, no imbalance, eps=0.15',
            'dims': [784, 128, 64, 10],
            'imbalance': 1.0,
            'n_epochs': 30,
            'lr': 0.1,
            'seeds': SEEDS,
            'epsilon': 0.15,
            'apply_every': 1,
            'opt_type': 'sgd',
            'momentum': 0.9,
        },
        # More conservative eps
        {
            'name': 'Exp 2: SGD, no imbalance, eps=0.05',
            'dims': [784, 128, 64, 10],
            'imbalance': 1.0,
            'n_epochs': 30,
            'lr': 0.1,
            'seeds': SEEDS,
            'epsilon': 0.05,
            'apply_every': 1,
            'opt_type': 'sgd',
            'momentum': 0.9,
        },
        # With imbalance
        {
            'name': 'Exp 3: SGD, 10x imbalance, eps=0.1',
            'dims': [784, 128, 64, 10],
            'imbalance': 10.0,
            'n_epochs': 30,
            'lr': 0.1,
            'seeds': SEEDS,
            'epsilon': 0.1,
            'apply_every': 1,
            'opt_type': 'sgd',
            'momentum': 0.9,
        },
        # SGD without momentum (cleanest test)
        {
            'name': 'Exp 4: SGD no momentum, no imbalance, eps=0.1',
            'dims': [784, 128, 64, 10],
            'imbalance': 1.0,
            'n_epochs': 30,
            'lr': 0.01,
            'seeds': SEEDS,
            'epsilon': 0.1,
            'apply_every': 1,
            'opt_type': 'sgd',
            'momentum': 0.0,
        },
    ]

    all_exp = {}
    t0 = time.time()
    for cfg in configs:
        agg = run_experiment(X_tr, y_tr, X_te, y_te, cfg)
        all_exp[cfg['name']] = agg
    total = time.time() - t0

    for _, agg in all_exp.items():
        print_summary(agg)
    interpret_results(all_exp)

    print(f"\n  Generating plots...")
    plot_all(all_exp)
    plot_win(all_exp)
    print(f"\n  Total: {total:.1f}s ({total/60:.1f} min)")
    print(f"  Done!")
