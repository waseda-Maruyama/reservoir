"""
Stochastic Reservoir Computing with Molecular Memristors — Mock Implementation

Phase 1: SDE-based memristor model
Phase 2: Reservoir network (N nodes)
Phase 3: RMT evaluation via Marchenko-Pastur distribution
Phase 4: Mackey-Glass benchmark
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

RNG = np.random.default_rng(42)


# ─── Phase 1: Stochastic Memristor ────────────────────────────────────────────

class StochasticMemristor:
    """
    SDE:  dw = α(β|v| - w)dt + σ dW
    w ∈ [0,1] is the internal state (normalised memristance).
    """

    def __init__(self, alpha: float = 2.0, beta: float = 1.0,
                 sigma: float = 0.05, w0: float = 0.5):
        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma
        self.w = w0

    def step(self, v: float, dt: float = 0.01) -> float:
        drift = self.alpha * (self.beta * abs(v) - self.w)
        noise = self.sigma * RNG.standard_normal() * np.sqrt(dt)
        self.w = float(np.clip(self.w + drift * dt + noise, 0.0, 1.0))
        return self.w

    def current(self, v: float) -> float:
        return self.w * v


def simulate_memristor_hysteresis(sigma: float = 0.05, n_cycles: int = 3):
    """Sweep sinusoidal voltage and record i-v hysteresis loop."""
    dt = 0.005
    t = np.arange(0, n_cycles * 2 * np.pi, dt)
    v = np.sin(t)

    mem = StochasticMemristor(sigma=sigma)
    currents = [mem.current(vi) for vi in [mem.step(vi, dt) or vi for vi in v]]

    # redo cleanly
    mem = StochasticMemristor(sigma=sigma)
    states, currents = [], []
    for vi in v:
        w = mem.step(vi, dt)
        states.append(w)
        currents.append(mem.current(vi))

    return t, v, np.array(states), np.array(currents)


def fading_memory_length(sigma: float = 0.05, pulse_len: int = 50, total: int = 300):
    """Inject a single pulse and measure how long the state persists."""
    dt = 0.01
    mem = StochasticMemristor(sigma=sigma)
    signal = np.zeros(total)
    signal[:pulse_len] = 1.0

    states = [mem.step(vi, dt) for vi in signal]
    return np.array(states)


# ─── Phase 2: Reservoir Network ───────────────────────────────────────────────

class ReservoirNetwork:
    def __init__(self, N: int = 30, sigma: float = 0.05,
                 spectral_radius: float = 0.9, input_scale: float = 0.5):
        self.N = N
        self.sigma = sigma

        W = RNG.standard_normal((N, N))
        W /= np.max(np.abs(np.linalg.eigvals(W))) / spectral_radius
        self.W = W
        self.W_in = RNG.standard_normal((N, 1)) * input_scale

        self.memristors = [StochasticMemristor(sigma=sigma) for _ in range(N)]
        self.state = np.zeros(N)

    def step(self, u: float, dt: float = 0.01) -> np.ndarray:
        new_state = np.empty(self.N)
        for i, mem in enumerate(self.memristors):
            v = float(self.W[i] @ self.state + self.W_in[i, 0] * u)
            w = mem.step(v, dt)
            new_state[i] = np.tanh(v * (0.5 + w))
        self.state = new_state
        return self.state.copy()

    def run(self, inputs: np.ndarray, dt: float = 0.01) -> np.ndarray:
        return np.array([self.step(u, dt) for u in inputs])

    def reset(self):
        self.state = np.zeros(self.N)
        for mem in self.memristors:
            mem.w = 0.5


# ─── Phase 3: RMT Evaluation ──────────────────────────────────────────────────

def marchenko_pastur_pdf(lam: np.ndarray, gamma: float, sigma2: float = 1.0) -> np.ndarray:
    """Marchenko-Pastur density (gamma = N/T, ratio)."""
    lp = sigma2 * (1 + np.sqrt(gamma)) ** 2
    lm = sigma2 * (1 - np.sqrt(gamma)) ** 2
    valid = (lam >= lm) & (lam <= lp)
    pdf = np.zeros_like(lam)
    lv = lam[valid]
    pdf[valid] = np.sqrt((lp - lv) * (lv - lm)) / (2 * np.pi * sigma2 * gamma * lv)
    return pdf


def rmt_analysis(states: np.ndarray):
    """
    Returns eigenvalues of the normalised correlation matrix,
    the MP upper edge λ+, and the count of signal eigenvalues.
    """
    T, N = states.shape
    X = states - states.mean(axis=0)
    std = X.std(axis=0)
    X /= np.where(std > 1e-8, std, 1.0)

    C = X.T @ X / T
    eigvals = np.sort(np.linalg.eigvalsh(C))[::-1]

    gamma = N / T
    lambda_plus = (1 + np.sqrt(gamma)) ** 2

    n_signal = int(np.sum(eigvals > lambda_plus))
    return eigvals, lambda_plus, n_signal


# ─── Phase 4: Benchmark ───────────────────────────────────────────────────────

def mackey_glass(n: int = 2000, tau: int = 17, beta: float = 0.2,
                 gamma: float = 0.1, n_power: int = 10) -> np.ndarray:
    x = np.empty(n + tau)
    x[:tau] = 0.9 + 0.1 * RNG.random(tau)
    for t in range(tau, n + tau - 1):
        x[t + 1] = x[t] + beta * x[t - tau] / (1 + x[t - tau] ** n_power) - gamma * x[t]
    return x[tau:]


def ridge_readout(states: np.ndarray, targets: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    X = np.hstack([states, np.ones((len(states), 1))])
    return np.linalg.solve(X.T @ X + reg * np.eye(X.shape[1]), X.T @ targets)


def predict(states: np.ndarray, W_out: np.ndarray) -> np.ndarray:
    X = np.hstack([states, np.ones((len(states), 1))])
    return X @ W_out


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ─── Main: run all phases and plot ────────────────────────────────────────────

def main():
    sigma_values = np.linspace(0, 0.50, 20)
    n_trials = 8

    # ── Phase 1: hysteresis & fading memory ──────────────────────────────────
    t_hys, v_hys, w_hys, i_hys = simulate_memristor_hysteresis(sigma=0.05)
    fading_states = {s: fading_memory_length(sigma=s) for s in [0.01, 0.15]}

    # ── Phase 2 & 3: sigma sweep — effective dimensions ──────────────────────
    mg_full = mackey_glass(n=3000)
    mg = (mg_full - mg_full.min()) / (mg_full.max() - mg_full.min()) * 2 - 1

    warmup, train_len, test_len = 200, 1500, 300

    results = {}
    for s in sigma_values:
        trial_results = []
        for trial in range(n_trials):
            # Force RNG to advance by generating random numbers to ensure different weights
            _ = RNG.standard_normal(10)
            rc = ReservoirNetwork(N=30, sigma=s)
            all_states = rc.run(mg[: warmup + train_len + test_len])

            train_states = all_states[warmup: warmup + train_len]
            test_states  = all_states[warmup + train_len:]

            train_target = mg[warmup + 1: warmup + train_len + 1]
            test_target  = mg[warmup + train_len + 1: warmup + train_len + test_len + 1]

            W_out = ridge_readout(train_states, train_target)
            pred  = predict(test_states, W_out)
            err   = rmse(test_target, pred)

            eigvals, lp, n_eff = rmt_analysis(train_states)

            trial_results.append(dict(
                train_states=train_states,
                test_target=test_target,
                pred=pred,
                rmse=err,
                eigvals=eigvals,
                lambda_plus=lp,
                n_effective=n_eff,
            ))
        
        rmses = np.array([t["rmse"] for t in trial_results])
        n_effs = np.array([t["n_effective"] for t in trial_results])
        
        results[s] = dict(
            trials=trial_results,
            rmse_mean=rmses.mean(),
            rmse_std=rmses.std(),
            n_effective_mean=n_effs.mean(),
            n_effective_std=n_effs.std(),
            best_trial=trial_results[np.argmin(rmses)],
        )
        print(f"σ={s:.2f}  RMSE={results[s]['rmse_mean']:.4f}±{results[s]['rmse_std']:.4f}  "
              f"effective_dims={results[s]['n_effective_mean']:.1f}±{results[s]['n_effective_std']:.1f}")

    # ── Plotting ─────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # 1a. i-v hysteresis
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(v_hys, i_hys, lw=0.6, color="steelblue")
    ax1.set_title("Phase 1 — Pinched Hysteresis (i-v)")
    ax1.set_xlabel("Voltage v")
    ax1.set_ylabel("Current i")
    ax1.axhline(0, color="k", lw=0.4)
    ax1.axvline(0, color="k", lw=0.4)

    # 1b. fading memory
    ax2 = fig.add_subplot(gs[0, 1])
    for s, st in fading_states.items():
        ax2.plot(st, label=f"σ={s}", lw=1.2)
    ax2.axvline(50, ls="--", color="gray", lw=0.8, label="pulse end")
    ax2.set_title("Phase 1 — Fading Memory")
    ax2.set_xlabel("Time step")
    ax2.set_ylabel("Memristor state w")
    ax2.legend(fontsize=8)

    # 1c. internal state time-series for two sigma
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(t_hys[:500], w_hys[:500], lw=0.8, color="tomato")
    ax3.set_title("Phase 1 — State w(t) under sinusoidal drive")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("State w")

    # 2. reservoir state heatmap (best sigma)
    best_s = min(results, key=lambda s: results[s]["rmse_mean"])
    ax4 = fig.add_subplot(gs[1, 0])
    im = ax4.imshow(
        results[best_s]["best_trial"]["train_states"][:200].T,
        aspect="auto", cmap="RdBu_r", interpolation="nearest"
    )
    fig.colorbar(im, ax=ax4, fraction=0.03)
    ax4.set_title(f"Phase 2 — Reservoir States (σ={best_s})")
    ax4.set_xlabel("Time step")
    ax4.set_ylabel("Node index")

    # 3a. eigenvalue spectrum for each sigma
    ax5 = fig.add_subplot(gs[1, 1])
    colors = plt.cm.viridis(np.linspace(0, 1, len(sigma_values)))
    for color, s in zip(colors, sigma_values):
        ev = results[s]["best_trial"]["eigvals"]
        ax5.plot(np.arange(1, len(ev) + 1), ev, marker="o", ms=2,
                 lw=0.8, color=color, label=f"σ={s}")
    ax5.axhline(results[sigma_values[0]]["best_trial"]["lambda_plus"], ls="--",
                color="k", lw=0.8, label="λ+ (MP edge)")
    ax5.set_title("Phase 3 — Eigenvalue Spectrum")
    ax5.set_xlabel("Index")
    ax5.set_ylabel("Eigenvalue")
    ax5.legend(fontsize=7)
    ax5.set_yscale("log")

    # 3b. MP distribution comparison for best sigma
    ax6 = fig.add_subplot(gs[1, 2])
    ev = results[best_s]["best_trial"]["eigvals"]
    T_len, N_nodes = results[best_s]["best_trial"]["train_states"].shape
    gamma = N_nodes / T_len
    ax6.hist(ev, bins=20, density=True, alpha=0.6, color="steelblue", label="Empirical")
    lam_grid = np.linspace(ev.min() * 0.9, ev.max() * 1.1, 400)
    mp = marchenko_pastur_pdf(lam_grid, gamma)
    ax6.plot(lam_grid, mp, "r-", lw=1.5, label="MP distribution")
    ax6.axvline(results[best_s]["best_trial"]["lambda_plus"], ls="--", color="k",
                lw=0.8, label=f"λ+ = {results[best_s]['best_trial']['lambda_plus']:.2f}")
    ax6.set_title(f"Phase 3 — MP vs Empirical (σ={best_s})")
    ax6.set_xlabel("Eigenvalue")
    ax6.set_ylabel("Density")
    ax6.legend(fontsize=8)

    # 4a. Mackey-Glass prediction (best sigma)
    ax7 = fig.add_subplot(gs[2, :2])
    tgt = results[best_s]["best_trial"]["test_target"]
    prd = results[best_s]["best_trial"]["pred"]
    ax7.plot(tgt, label="True", lw=1.2)
    ax7.plot(prd, ls="--", lw=1.0, label=f"Predicted (RMSE={results[best_s]['rmse_mean']:.4f}±{results[best_s]['rmse_std']:.4f})")
    ax7.set_title(f"Phase 4 — Mackey-Glass Prediction (σ={best_s})")
    ax7.set_xlabel("Time step")
    ax7.set_ylabel("x(t)")
    ax7.legend(fontsize=9)

    # 4b. RMSE & effective dims vs sigma (with error bars)
    ax8 = fig.add_subplot(gs[2, 2])
    sigmas = sorted(results.keys())
    rmses_mean = np.array([results[s]["rmse_mean"] for s in sigmas])
    rmses_std = np.array([results[s]["rmse_std"] for s in sigmas])
    n_effs_mean = np.array([results[s]["n_effective_mean"] for s in sigmas])
    n_effs_std = np.array([results[s]["n_effective_std"] for s in sigmas])

    color_l = "tab:blue"
    color_r = "tab:orange"
    ax8.set_xlabel("Noise σ")
    ax8.set_ylabel("RMSE", color=color_l)
    ax8.errorbar(sigmas, rmses_mean, yerr=rmses_std, fmt="o-", color=color_l, lw=1.5, capsize=3)
    ax8.tick_params(axis="y", labelcolor=color_l)
    ax8b = ax8.twinx()
    ax8b.set_ylabel("Effective dims", color=color_r)
    ax8b.errorbar(sigmas, n_effs_mean, yerr=n_effs_std, fmt="s--", color=color_r, lw=1.5, capsize=3)
    ax8b.tick_params(axis="y", labelcolor=color_r)
    ax8.set_title("Phase 4 — RMSE & Eff. Dims vs σ")

    fig.suptitle(
        "Stochastic Reservoir Computing with Molecular Memristors — Mock",
        fontsize=13, fontweight="bold"
    )
    plt.savefig("result.png", dpi=150, bbox_inches="tight")
    print("Saved result.png")


if __name__ == "__main__":
    main()
