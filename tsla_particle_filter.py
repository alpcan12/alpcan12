"""
TSLA Intraday Particle Filter – Trading Signal Generator
=========================================================
State-space model
-----------------
  Hidden state:  x_t = [price_t, drift_t]
    price_t  = true (latent) price level
    drift_t  = short-term momentum / local trend (per bar)

  Transition (each 5-min bar):
    price_t  = price_{t-1} + drift_{t-1} + η_p,  η_p ~ N(0, σ_p²)
    drift_t  = φ · drift_{t-1}             + η_d,  η_d ~ N(0, σ_d²)
      where φ < 1 makes drift mean-reverting (momentum fades)

  Observation (noisy close price):
    y_t = price_t + ε_t,  ε_t ~ N(0, σ_obs²)

Trading signals
---------------
  BUY  – filtered drift exceeds  +threshold  (strong upward momentum)
  SELL – filtered drift falls below –threshold  (strong downward momentum)
  HOLD – otherwise

Data
----
  No live feed is available in this environment, so we simulate 7 trading
  days of realistic 5-min TSLA bars (390 min / 78 bars per day, Mon-Fri).
  Swap `generate_tsla_data()` for a real yfinance / broker download when a
  network connection is present.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless – saves PNG instead of showing window
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from datetime import datetime, timedelta

# ── Reproducibility ──────────────────────────────────────────────────────────
RNG = np.random.default_rng(42)

# ── Model hyper-parameters ───────────────────────────────────────────────────
N_PARTICLES   = 2_000     # more particles → smoother estimate, slower runtime
PHI           = 0.92      # drift mean-reversion (0 = white noise, 1 = random walk)
SIGMA_PRICE   = 0.35      # process noise on true price ($/bar)
SIGMA_DRIFT   = 0.12      # process noise on drift      ($/bar)
SIGMA_OBS     = 0.55      # observation noise           ($/bar)
SIGNAL_THRESH = 0.18      # |drift| threshold for BUY/SELL ($/bar)
BARS_PER_DAY  = 78        # 9:30–16:00  at 5-min intervals
TRADING_DAYS  = 7


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Synthetic TSLA data generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_tsla_data(seed: int = 42) -> pd.DataFrame:
    """
    Simulate 7 days × 78 bars of realistic TSLA 5-min OHLCV data.

    Dynamics:
      • Geometric Brownian Motion backbone  (annual vol ≈ 70 %, μ ≈ 0)
      • Intraday U-shaped volatility profile (higher at open & close)
      • Overnight gaps drawn from N(0, 1.5 %)
      • Volume proportional to volatility with open-close spikes
    """
    rng  = np.random.default_rng(seed)
    S0   = 245.0           # starting price
    ann_vol   = 0.70
    dt        = 5 / (252 * 390)   # 5-min bar in trading-year units

    # Intraday volatility multiplier (U-shape: high at open/close)
    bar_idx   = np.arange(BARS_PER_DAY)
    vol_shape = 1.0 + 2.5 * np.exp(-bar_idx / 8) + 1.8 * np.exp(-(BARS_PER_DAY - 1 - bar_idx) / 6)

    records = []
    S = S0

    # Build a Monday-Friday week sequence starting 7 trading days back
    today = datetime(2026, 2, 21)
    # walk back to find 7 trading days
    trading_dates = []
    d = today
    while len(trading_dates) < TRADING_DAYS:
        if d.weekday() < 5:          # Mon-Fri
            trading_dates.append(d)
        d -= timedelta(days=1)
    trading_dates = list(reversed(trading_dates))

    for day_i, date in enumerate(trading_dates):
        # Overnight gap
        if day_i > 0:
            gap = rng.normal(0, 0.015) * S
            S   = max(S + gap, 1.0)

        day_open = S
        for bar in range(BARS_PER_DAY):
            sigma_bar = ann_vol * np.sqrt(dt) * vol_shape[bar]
            ret  = rng.normal(0, sigma_bar)
            dS   = S * ret

            o    = S
            c    = max(S + dS, 0.01)
            h    = max(o, c) * (1 + abs(rng.normal(0, sigma_bar * 0.5)))
            l    = min(o, c) * (1 - abs(rng.normal(0, sigma_bar * 0.5)))
            vol_base = 150_000
            volume   = int(vol_base * vol_shape[bar] * (1 + abs(ret) / sigma_bar) * rng.lognormal(0, 0.3))

            bar_time = date.replace(hour=9, minute=30) + timedelta(minutes=bar * 5)
            records.append(dict(datetime=bar_time, open=o, high=h, low=l, close=c, volume=volume))
            S = c

    df = pd.DataFrame(records).set_index("datetime")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Particle Filter
# ─────────────────────────────────────────────────────────────────────────────

class ParticleFilter:
    """
    Bootstrap Particle Filter for the hidden state x = [price, drift].

    Parameters
    ----------
    n_particles : int
    phi         : float   drift mean-reversion coefficient
    sigma_price : float   std-dev of price process noise  ($/bar)
    sigma_drift : float   std-dev of drift process noise  ($/bar)
    sigma_obs   : float   std-dev of observation noise    ($/bar)
    """

    def __init__(self, n_particles, phi, sigma_price, sigma_drift, sigma_obs):
        self.N   = n_particles
        self.phi = phi
        self.sp  = sigma_price
        self.sd  = sigma_drift
        self.so  = sigma_obs

    # ── Gaussian log-likelihood ───────────────────────────────────────────
    @staticmethod
    def _log_likelihood(y, mu, sigma):
        return -0.5 * ((y - mu) / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))

    # ── Systematic resampling (low variance) ─────────────────────────────
    @staticmethod
    def _resample(weights):
        N    = len(weights)
        cdf  = np.cumsum(weights)
        cdf  = cdf / cdf[-1]          # normalise (guard floating-point drift)
        u0   = np.random.uniform(0, 1 / N)
        u    = u0 + np.arange(N) / N
        idx  = np.searchsorted(cdf, u)
        return np.clip(idx, 0, N - 1)

    def run(self, observations: np.ndarray):
        """
        Run the filter over a 1-D array of observed close prices.

        Returns
        -------
        est_price  : np.ndarray  – filtered price estimate  (posterior mean)
        est_drift  : np.ndarray  – filtered drift estimate  (posterior mean)
        std_drift  : np.ndarray  – posterior std of drift   (uncertainty)
        """
        T = len(observations)
        y0 = observations[0]

        # Initialise particles around first observation
        particles_price = RNG.normal(y0, self.so * 2, self.N)
        particles_drift = RNG.normal(0,  self.sd * 2, self.N)
        weights         = np.ones(self.N) / self.N

        est_price = np.empty(T)
        est_drift = np.empty(T)
        std_drift = np.empty(T)

        for t in range(T):
            y = observations[t]

            # ── (a) Propagate particles through state transition ──────────
            noise_p = RNG.normal(0, self.sp, self.N)
            noise_d = RNG.normal(0, self.sd, self.N)

            if t > 0:
                particles_price = particles_price + particles_drift + noise_p
                particles_drift = self.phi * particles_drift          + noise_d
            # (t == 0: particles already initialised)

            # ── (b) Compute weights from observation likelihood ───────────
            log_w = self._log_likelihood(y, particles_price, self.so)
            log_w -= log_w.max()            # numerical stability
            weights = np.exp(log_w)
            weights /= weights.sum()

            # ── (c) Posterior estimates ───────────────────────────────────
            est_price[t] = np.average(particles_price, weights=weights)
            est_drift[t] = np.average(particles_drift, weights=weights)
            std_drift[t] = np.sqrt(np.average((particles_drift - est_drift[t]) ** 2,
                                               weights=weights))

            # ── (d) Resample (effective sample size criterion) ────────────
            n_eff = 1.0 / np.sum(weights ** 2)
            if n_eff < self.N / 2:
                idx = self._resample(weights)
                particles_price = particles_price[idx]
                particles_drift = particles_drift[idx]
                weights         = np.ones(self.N) / self.N

        return est_price, est_drift, std_drift


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Signal generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_signals(est_drift: np.ndarray, threshold: float) -> np.ndarray:
    """
    Map filtered drift to {BUY, SELL, HOLD}.

    Rules
    -----
      drift  >  +threshold  →  BUY
      drift  <  –threshold  →  SELL
      otherwise             →  HOLD
    """
    signals = np.where(est_drift >  threshold, "BUY",
               np.where(est_drift < -threshold, "SELL", "HOLD"))
    return signals


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(df: pd.DataFrame,
                 est_price: np.ndarray,
                 est_drift: np.ndarray,
                 std_drift: np.ndarray,
                 signals:   np.ndarray,
                 threshold: float,
                 out_path:  str = "tsla_particle_filter.png") -> None:

    times     = np.arange(len(df))
    obs_close = df["close"].values
    dates     = df.index

    # Down-sample x-axis labels to daily boundaries
    day_boundaries = []
    day_labels     = []
    cur_day = None
    for i, dt in enumerate(dates):
        if dt.date() != cur_day:
            cur_day = dt.date()
            day_boundaries.append(i)
            day_labels.append(dt.strftime("%b %d"))

    buy_idx  = np.where(signals == "BUY")[0]
    sell_idx = np.where(signals == "SELL")[0]

    fig = plt.figure(figsize=(18, 14), facecolor="#0e1117")
    gs  = gridspec.GridSpec(4, 1, figure=fig, height_ratios=[3, 1.5, 1, 1],
                            hspace=0.08)

    ax_price  = fig.add_subplot(gs[0])
    ax_drift  = fig.add_subplot(gs[1], sharex=ax_price)
    ax_signal = fig.add_subplot(gs[2], sharex=ax_price)
    ax_vol    = fig.add_subplot(gs[3], sharex=ax_price)

    dark_bg   = "#0e1117"
    panel_bg  = "#161b22"
    text_col  = "#e6edf3"
    grid_col  = "#21262d"

    for ax in [ax_price, ax_drift, ax_signal, ax_vol]:
        ax.set_facecolor(panel_bg)
        ax.tick_params(colors=text_col, labelsize=8)
        ax.spines[:].set_color(grid_col)
        ax.yaxis.label.set_color(text_col)
        ax.grid(color=grid_col, linewidth=0.6, linestyle="--", alpha=0.7)

    # ── Panel 1 : Price ───────────────────────────────────────────────────
    ax_price.plot(times, obs_close, color="#58a6ff", lw=0.8, alpha=0.55, label="Observed close")
    ax_price.plot(times, est_price, color="#f0883e", lw=1.4, label="PF estimated price")

    ax_price.scatter(buy_idx,  obs_close[buy_idx],
                     marker="^", color="#3fb950", s=55, zorder=5, label="BUY signal")
    ax_price.scatter(sell_idx, obs_close[sell_idx],
                     marker="v", color="#f85149", s=55, zorder=5, label="SELL signal")

    for xb in day_boundaries:
        ax_price.axvline(xb, color=grid_col, lw=1.2, linestyle=":")

    ax_price.set_ylabel("Price  ($)", color=text_col, fontsize=10)
    ax_price.set_title("TSLA  –  7-Day Intraday Particle Filter  (5-min bars)",
                       color=text_col, fontsize=13, fontweight="bold", pad=10)
    leg = ax_price.legend(facecolor=panel_bg, edgecolor=grid_col,
                          labelcolor=text_col, fontsize=8, loc="upper left")

    # ── Panel 2 : Filtered drift ± 1 std ─────────────────────────────────
    ax_drift.plot(times, est_drift, color="#d2a8ff", lw=1.2, label="Filtered drift")
    ax_drift.fill_between(times,
                          est_drift - std_drift,
                          est_drift + std_drift,
                          color="#d2a8ff", alpha=0.18, label="±1 std (uncertainty)")
    ax_drift.axhline( threshold, color="#3fb950", lw=0.9, ls="--", alpha=0.7)
    ax_drift.axhline(-threshold, color="#f85149", lw=0.9, ls="--", alpha=0.7)
    ax_drift.axhline(0, color=text_col, lw=0.5, alpha=0.4)

    for xb in day_boundaries:
        ax_drift.axvline(xb, color=grid_col, lw=1.2, linestyle=":")

    ax_drift.set_ylabel("Drift  ($/bar)", color=text_col, fontsize=10)
    leg2 = ax_drift.legend(facecolor=panel_bg, edgecolor=grid_col,
                           labelcolor=text_col, fontsize=8, loc="upper left")

    # ── Panel 3 : Signal bar ──────────────────────────────────────────────
    signal_color = np.where(signals == "BUY",  "#3fb950",
                   np.where(signals == "SELL", "#f85149", "#8b949e"))
    signal_val   = np.where(signals == "BUY",  1,
                   np.where(signals == "SELL", -1, 0))

    ax_signal.bar(times, signal_val, color=signal_color, width=1.0, alpha=0.85)
    ax_signal.axhline(0, color=text_col, lw=0.5, alpha=0.4)

    for xb in day_boundaries:
        ax_signal.axvline(xb, color=grid_col, lw=1.2, linestyle=":")

    ax_signal.set_yticks([-1, 0, 1])
    ax_signal.set_yticklabels(["SELL", "HOLD", "BUY"], fontsize=7)
    ax_signal.set_ylabel("Signal", color=text_col, fontsize=10)

    legend_patches = [Patch(color="#3fb950", label="BUY"),
                      Patch(color="#f85149", label="SELL"),
                      Patch(color="#8b949e", label="HOLD")]
    ax_signal.legend(handles=legend_patches, facecolor=panel_bg,
                     edgecolor=grid_col, labelcolor=text_col,
                     fontsize=8, loc="upper left", ncol=3)

    # ── Panel 4 : Volume ─────────────────────────────────────────────────
    ax_vol.bar(times, df["volume"].values, color="#30363d", width=1.0, alpha=0.9)
    for xb in day_boundaries:
        ax_vol.axvline(xb, color=grid_col, lw=1.2, linestyle=":")

    ax_vol.set_ylabel("Volume", color=text_col, fontsize=10)
    ax_vol.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}K"))

    # x-axis labels on bottom panel only
    ax_vol.set_xticks(day_boundaries)
    ax_vol.set_xticklabels(day_labels, color=text_col, fontsize=8)
    ax_vol.set_xlim(0, len(times) - 1)

    for ax in [ax_price, ax_drift, ax_signal]:
        plt.setp(ax.get_xticklabels(), visible=False)

    fig.patch.set_facecolor(dark_bg)
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=dark_bg)
    print(f"Chart saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Summary statistics
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame,
                  signals: np.ndarray,
                  est_drift: np.ndarray,
                  est_price: np.ndarray) -> None:

    total = len(signals)
    n_buy  = (signals == "BUY").sum()
    n_sell = (signals == "SELL").sum()
    n_hold = (signals == "HOLD").sum()

    # Simple backtest: enter at BUY close, exit at next SELL close
    obs   = df["close"].values
    pnl   = []
    entry = None
    for i, sig in enumerate(signals):
        if sig == "BUY"  and entry is None:
            entry = obs[i]
        elif sig == "SELL" and entry is not None:
            pnl.append(obs[i] - entry)
            entry = None

    print("\n" + "═" * 58)
    print("  TSLA Particle Filter  –  7-Day Intraday Summary")
    print("═" * 58)
    print(f"  Bars analysed    : {total}  ({total // BARS_PER_DAY} days × {BARS_PER_DAY} bars)")
    print(f"  BUY  signals     : {n_buy:>5}  ({100*n_buy/total:.1f} %)")
    print(f"  SELL signals     : {n_sell:>5}  ({100*n_sell/total:.1f} %)")
    print(f"  HOLD signals     : {n_hold:>5}  ({100*n_hold/total:.1f} %)")
    print()
    print(f"  Price range      : ${obs.min():.2f} – ${obs.max():.2f}")
    print(f"  Est. price range : ${est_price.min():.2f} – ${est_price.max():.2f}")
    print(f"  Max filtered drift: {est_drift.max():+.4f} $/bar")
    print(f"  Min filtered drift: {est_drift.min():+.4f} $/bar")
    print(f"  Signal threshold  : ±{SIGNAL_THRESH:.3f} $/bar")
    print()
    if pnl:
        wins  = [p for p in pnl if p > 0]
        total_pnl = sum(pnl)
        win_rate  = len(wins) / len(pnl) * 100
        print(f"  Round-trip trades : {len(pnl)}")
        print(f"  Win rate          : {win_rate:.1f} %")
        print(f"  Total P&L (naive) : ${total_pnl:+.2f}")
        print(f"  Avg trade P&L     : ${total_pnl/len(pnl):+.2f}")
    else:
        print("  No completed round-trip trades in this window.")
    print("═" * 58)

    # Last 20 signal transitions
    print("\n  Recent signal transitions (last 20 bars):\n")
    print(f"  {'Time':<20} {'Close':>8} {'Est Price':>10} {'Drift':>9} {'Signal':>6}")
    print("  " + "-" * 57)
    for i in range(max(0, total - 20), total):
        ts  = df.index[i].strftime("%Y-%m-%d %H:%M")
        sig = signals[i]
        marker = " ◀" if sig in ("BUY", "SELL") else ""
        print(f"  {ts:<20} {obs[i]:>8.2f} {est_price[i]:>10.2f} {est_drift[i]:>+9.4f} {sig:>6}{marker}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Generating 7-day TSLA intraday data …")
    df = generate_tsla_data()
    print(f"  {len(df)} bars  |  {df.index[0]}  →  {df.index[-1]}")

    observations = df["close"].values

    print(f"\nRunning Particle Filter  (N={N_PARTICLES} particles) …")
    pf = ParticleFilter(
        n_particles = N_PARTICLES,
        phi         = PHI,
        sigma_price = SIGMA_PRICE,
        sigma_drift = SIGMA_DRIFT,
        sigma_obs   = SIGMA_OBS,
    )
    est_price, est_drift, std_drift = pf.run(observations)
    print("  Done.")

    signals = generate_signals(est_drift, SIGNAL_THRESH)

    print_summary(df, signals, est_drift, est_price)

    print("\nRendering chart …")
    plot_results(df, est_price, est_drift, std_drift, signals,
                 SIGNAL_THRESH, out_path="tsla_particle_filter.png")


if __name__ == "__main__":
    main()
