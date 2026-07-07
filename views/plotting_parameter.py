"""Fig.14 再現用プロット（パラメータ依存性 3 パネル）。

(a) 移動距離 A vs h0（log-log, ∝ h0^1.9 のガイド線）
(b) 減衰時定数 τ vs h0（線形, 原点を通る系列別フィット線）
(c) τ vs h0/(K_µ E0)（スケーリング則の collapse, 式22）

論文はシミュレーション点を開いたシンボルで描く（実験点は塗りつぶし。
実験データは入手不能のためシミュレーション点のみ描画する）。
"""

import pathlib
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from modules.material_properties.public import get_default_constants

__all__ = ["SweepPoint", "plot_parameter_sweep"]


@dataclass
class SweepPoint:
    """パラメータスイープ 1 点の測定結果（SI 単位）。"""

    h0: float      # 初期膜厚 [m]
    E0: float      # 純溶媒蒸発速度 [m/s]
    mu_ini: float  # 初期粘度 [Pa·s]
    A: float       # 内側ビード移動距離 [m]
    tau: float     # 減衰時定数 [s]


# 系列 (E0 [m/s], µ_ini [Pa·s]) → (色, マーカー, 凡例) — 論文 Fig.14 の対応
_SERIES_STYLE: dict[tuple[float, float], tuple[str, str, str]] = {
    (2.8e-8, 0.112): ("#0000f0", "o", r"$E_0$=2.8e-8, $\mu_\mathrm{ini}$=112 mPa·s"),
    (3.4e-8, 0.112): ("#009000", "D", r"$E_0$=3.4e-8, $\mu_\mathrm{ini}$=112 mPa·s"),
    (1.1e-7, 0.112): ("#f07000", "p", r"$E_0$=1.1e-7, $\mu_\mathrm{ini}$=112 mPa·s"),
    (3.4e-8, 0.216): ("#009000", "s", r"$E_0$=3.4e-8, $\mu_\mathrm{ini}$=216 mPa·s"),
}


def plot_parameter_sweep(
    points: list[SweepPoint],
    output_dir: str | pathlib.Path = "output/plots",
) -> None:
    """Fig.14 の 3 パネルを描画して保存する。"""
    output_dir = pathlib.Path(output_dir)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))

    _plot_travel_distance(axes[0], points)
    _plot_time_constant(axes[1], points)
    _plot_scaling_collapse(axes[2], points)

    axes[0].legend(fontsize=7, loc="upper left", framealpha=1.0, edgecolor="black")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "fig14_parameter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# プライベート: 各パネル
# ---------------------------------------------------------------------------


def _grouped(points: list[SweepPoint]) -> dict[tuple[float, float], list[SweepPoint]]:
    """(E0, µ_ini) 系列ごとにグループ化する。"""
    groups: dict[tuple[float, float], list[SweepPoint]] = {}
    for p in points:
        groups.setdefault(_series_key(p), []).append(p)
    return groups


def _series_key(p: SweepPoint) -> tuple[float, float]:
    """スタイル表のキーに最も近い系列キーを返す。"""
    keys = list(_SERIES_STYLE)
    dists = [abs(k[0] - p.E0) / k[0] + abs(k[1] - p.mu_ini) / k[1] for k in keys]
    return keys[int(np.argmin(dists))]


def _plot_travel_distance(ax: plt.Axes, points: list[SweepPoint]) -> None:
    """(a) A vs h0 の log-log プロットと ∝h0^1.9 ガイド線。"""
    for key, pts in _grouped(points).items():
        color, marker, label = _SERIES_STYLE[key]
        h0 = np.array([p.h0 for p in pts]) * 1e6
        A = np.array([p.A for p in pts]) * 1e3
        ax.loglog(h0, A, marker, mfc="none", mec=color, ms=7, ls="", label=label)

    h_guide = np.array([6.0, 90.0])
    for A50 in (5.0, 1.5):  # 論文の 2 本のガイド線（50 µm での A 値でアンカー）
        ax.loglog(h_guide, A50 * (h_guide / 50.0) ** 1.9, "--", color="0.6", lw=1.0)
    ax.text(0.62, 0.30, r"$\propto h_0^{1.9}$", transform=ax.transAxes, fontsize=10)

    ax.set_xlim(5, 100)
    ax.set_ylim(0.05, 10)
    ax.set_xlabel(r"Initial thickness  $h_0$  [µm]")
    ax.set_ylabel(r"Move distance  $A$  [mm]")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, color="0.55")
    ax.set_title("(a)", loc="left", fontsize=11)


def _plot_time_constant(ax: plt.Axes, points: list[SweepPoint]) -> None:
    """(b) τ vs h0 の線形プロット。系列ごとに原点を通る直線をフィットする。"""
    for key, pts in _grouped(points).items():
        color, marker, _ = _SERIES_STYLE[key]
        h0 = np.array([p.h0 for p in pts]) * 1e6
        tau = np.array([p.tau for p in pts])
        ok = np.isfinite(tau)
        ax.plot(h0[ok], tau[ok], marker, mfc="none", mec=color, ms=7, ls="")
        _plot_origin_fit(ax, h0[ok], tau[ok], color)

    ax.set_xlim(0, 70)
    ax.set_ylim(0, 140)
    ax.set_xlabel(r"Initial thickness  $h_0$  [µm]")
    ax.set_ylabel(r"Time constant for motion decay  $\tau$  [s]")
    ax.grid(True, linestyle=":", linewidth=0.6, color="0.55")
    ax.set_title("(b)", loc="left", fontsize=11)


def _plot_origin_fit(
    ax: plt.Axes,
    h0_um: np.ndarray,
    tau: np.ndarray,
    color: str,
) -> None:
    """原点を通る最小二乗直線 τ = k·h0 を破線で描く。"""
    if len(h0_um) < 2:
        return
    k = float(np.sum(h0_um * tau) / np.sum(h0_um**2))
    x = np.array([0.0, 70.0])
    ax.plot(x, k * x, "--", color=color, lw=1.0)


def _plot_scaling_collapse(ax: plt.Axes, points: list[SweepPoint]) -> None:
    """(c) τ vs h0/(K_µ E0)。式(22) のスケーリング則（対角線が目安）。"""
    K_mu = get_default_constants().K_mu
    for key, pts in _grouped(points).items():
        color, marker, _ = _SERIES_STYLE[key]
        x = np.array([p.h0 / (K_mu * p.E0) for p in pts])
        tau = np.array([p.tau for p in pts])
        ok = np.isfinite(tau)
        ax.plot(x[ok], tau[ok], marker, mfc="none", mec=color, ms=7, ls="")

    diag = np.array([0.0, 120.0])
    ax.plot(diag, diag, "--", color="0.6", lw=1.0)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 120)
    ax.set_xlabel(r"$h_0 \,/\, (K_\mu E_0)$  [s]")
    ax.set_ylabel(r"Time constant for motion decay  $\tau$  [s]")
    ax.grid(True, linestyle=":", linewidth=0.6, color="0.55")
    ax.set_title("(c)", loc="left", fontsize=11)
