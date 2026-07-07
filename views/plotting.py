"""Fig.10/11/13/15 再現用プロット関数（論文のスタイル・色・スケールに準拠）。

座標系:
  r → mm  (r * 1e3)
  h → µm  (h * 1e6)
  t → s

フラックス Q の無次元化（§8）:
  Q* = Q / (σ0 h0 / µ0)
  論文 Fig.13 の縦軸は Q* の 10⁻⁴ 単位（±0.4 = ±0.4×10⁻⁴。
  キャプションの σ0h0/µ0 規格化を字義通りに取ると次元的に 4 桁合わないため、
  gnuplot の軸倍率表記が刷版で欠落したと解釈する）。

Fig.14 のプロットは views/plotting_parameter.py に分離。
"""

import pathlib

import matplotlib.pyplot as plt
import numpy as np

from modules.lubrication.public import SimulationResult, SimulationSnapshot
from modules.material_properties.public import get_default_constants

from .analysis import fit_exp_decay, track_extrema

__all__ = [
    "PAPER_TIME_COLORS",
    "plot_snapshots",
    "plot_extrema",
    "plot_flux",
    "plot_ablation",
]

# ---------------------------------------------------------------------------
# プロット共通設定（色は論文 PDF からピクセルサンプリングした値）
# ---------------------------------------------------------------------------

# Fig.10/15 の時刻系列 6 色（t = 0, 40, 60, 80, 120, 200 s の順）
PAPER_TIME_COLORS: list[str] = [
    "#0000f0",  # blue
    "#0090c0",  # teal
    "#30f048",  # green
    "#c0f000",  # yellow-green
    "#f09000",  # orange
    "#f00000",  # red
]

# Fig.13 の 3 時刻用（blue / green / orange）
_FLUX_COLORS: list[str] = ["#0000f0", "#30f048", "#f09000"]

# Fig.11 のトラジェクトリ色
_EXTREMA_COLORS: dict[str, str] = {
    "inner_bottom": "#000080",  # navy
    "mid_min": "#00d8d8",       # cyan
    "inner_top": "#000000",     # black
    "outer_top": "#006000",     # dark green
}

_props = get_default_constants()
_Q_SCALE = _props.sigma0 * 35.7e-6 / _props.mu0  # [m²/s] Q 無次元化スケール
_Q_AXIS_UNIT = 1.0e-4  # Fig.13 縦軸の表示単位（Q*/10⁻⁴）


def _save(fig: plt.Figure, output_dir: pathlib.Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _paper_grid(ax: plt.Axes) -> None:
    """論文（gnuplot）風の点線グリッド。"""
    ax.grid(True, linestyle=":", linewidth=0.6, color="0.55")
    ax.tick_params(direction="in", top=True, right=True)


def _select_snapshots(
    result: SimulationResult, times: tuple[float, ...]
) -> list[SimulationSnapshot]:
    """指定時刻に最も近いスナップショットを順に返す。"""
    t_arr = np.array([s.t for s in result.snapshots])
    return [result.snapshots[int(np.argmin(np.abs(t_arr - t)))] for t in times]


def _plot_thickness_panel(
    ax: plt.Axes,
    result: SimulationResult,
    times: tuple[float, ...],
) -> None:
    """h(r) スナップショットを論文 Fig.10/15 スタイルで 1 パネル分描画する。"""
    r_mm = result.grid.r * 1e3
    for snap, color in zip(_select_snapshots(result, times), PAPER_TIME_COLORS):
        ax.plot(r_mm, snap.h * 1e6, color=color, lw=1.8,
                label=f"t = {snap.t:3.0f} s")
    ax.set_xlim(65, 75)
    ax.set_ylim(0, 100)
    ax.set_xticks([65, 70, 75])
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Radial position  r  [mm]")
    _paper_grid(ax)


# ---------------------------------------------------------------------------
# Fig.10 — 膜厚スナップショット
# ---------------------------------------------------------------------------


def plot_snapshots(
    result: SimulationResult,
    output_dir: str | pathlib.Path = "output/plots",
    times: tuple[float, ...] = (0.0, 40.0, 60.0, 80.0, 120.0, 200.0),
) -> None:
    """Fig.10: 膜厚分布のスナップショット（r: 65–75 mm, h: 0–100 µm）。"""
    output_dir = pathlib.Path(output_dir)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    _plot_thickness_panel(ax, result, times)
    ax.set_ylabel("Thickness  h  [µm]")
    ax.legend(loc="upper left", fontsize=10, framealpha=1.0, edgecolor="black")
    ax.annotate(
        "time",
        xy=(69.0, 42.0), xytext=(72.6, 60.0),
        arrowprops={"arrowstyle": "->", "lw": 1.0},
        fontsize=12,
    )
    fig.tight_layout()
    _save(fig, output_dir, "fig10_snapshots.png")


# ---------------------------------------------------------------------------
# Fig.11 — 極値トラジェクトリ（x: r, y: t の論文配置）
# ---------------------------------------------------------------------------


def plot_extrema(
    result: SimulationResult,
    output_dir: str | pathlib.Path = "output/plots",
) -> None:
    """Fig.11: 極値位置の時間発展。内側ビード底には指数減衰をフィットする。"""
    output_dir = pathlib.Path(output_dir)
    trajectories = track_extrema(result)

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    for name, traj in trajectories.items():
        t_arr, r_arr = traj.as_arrays()
        if len(t_arr) == 0:
            continue
        ax.plot(r_arr * 1e3, t_arr, color=_EXTREMA_COLORS[name], lw=1.5)

    _annotate_exp_fit(ax, trajectories)
    ax.set_xlim(67, 75)
    ax.set_ylim(0, 350)
    ax.set_xticks(range(67, 76))
    ax.set_yticks(range(0, 351, 50))
    ax.set_xlabel("Radial position  r  [mm]")
    ax.set_ylabel("Time  t  [s]")
    _paper_grid(ax)
    fig.tight_layout()
    _save(fig, output_dir, "fig11_extrema.png")


def _annotate_exp_fit(
    ax: plt.Axes,
    trajectories: dict,
) -> None:
    """内側ビード底の指数減衰フィット結果を左下に注記する（論文の凡例位置）。"""
    t_arr, r_arr = trajectories["inner_bottom"].as_arrays()
    if len(t_arr) < 4:
        return
    fit = fit_exp_decay(t_arr, r_arr)
    print(f"  Fig.11 inner-bead fit: tau = {fit.tau:.1f} s, A = {fit.A*1e3:.2f} mm")
    ax.text(
        0.03, 0.03,
        rf"r(t) $\propto$ exp(-t / $\tau$)" + "\n" + rf"$\tau$ = {fit.tau:.1f}",
        transform=ax.transAxes,
        fontsize=9, verticalalignment="bottom",
        bbox={"boxstyle": "square,pad=0.4", "facecolor": "white", "edgecolor": "black", "lw": 0.6},
    )


# ---------------------------------------------------------------------------
# Fig.13 — c / h / Q の 2 パネル×2 段プロット
# ---------------------------------------------------------------------------


def plot_flux(
    result: SimulationResult,
    output_dir: str | pathlib.Path = "output/plots",
) -> None:
    """Fig.13: (a) 分離前 t=20/50/80 s と (b) 内側移動期 t=100/120/140 s。

    上段: 無次元フラックス Q*（10⁻⁴ 単位）
    下段: 樹脂分率 c（左軸, 破線）と膜厚 h（右軸, 実線）
    """
    output_dir = pathlib.Path(output_dir)
    fig, axes = plt.subplots(
        2, 2, figsize=(11.0, 5.6), sharex="col",
        height_ratios=[1.0, 1.5],
    )
    _plot_flux_panel(
        axes[0][0], axes[1][0], result,
        times=(20.0, 50.0, 80.0), xlim=(65.0, 75.0),
        q_lim=0.4, c_lim=(0.54, 0.68), c_ticks=(0.55, 0.60, 0.65),
        h_lim=(20.0, 80.0), h_ticks=(25, 50, 75), label="(a)",
    )
    _plot_flux_panel(
        axes[0][1], axes[1][1], result,
        times=(100.0, 120.0, 140.0), xlim=(68.0, 72.0),
        q_lim=0.2, c_lim=(0.58, 0.72), c_ticks=(0.60, 0.65, 0.70),
        h_lim=(23.0, 47.0), h_ticks=(25, 35, 45), label="(b)",
    )
    fig.tight_layout()
    _save(fig, output_dir, "fig13_flux.png")


def _plot_flux_panel(
    ax_q: plt.Axes,
    ax_c: plt.Axes,
    result: SimulationResult,
    times: tuple[float, ...],
    xlim: tuple[float, float],
    q_lim: float,
    c_lim: tuple[float, float],
    c_ticks: tuple[float, ...],
    h_lim: tuple[float, float],
    h_ticks: tuple[int, ...],
    label: str,
) -> None:
    """Fig.13 の 1 パネル（Q 上段 + c/h 下段）を描画する。"""
    r_mm = result.grid.r * 1e3
    snaps = _select_snapshots(result, times)
    ax_h = ax_c.twinx()

    for snap, color in zip(snaps, _FLUX_COLORS):
        q_star = snap.Q / _Q_SCALE / _Q_AXIS_UNIT
        ax_q.plot(r_mm, q_star, color=color, lw=1.6)
        ax_c.plot(r_mm, snap.c, color=color, lw=1.6, ls="--")
        ax_h.plot(r_mm, snap.h * 1e6, color=color, lw=1.6,
                  label=f"t = {snap.t:3.0f}")

    _style_flux_axes(ax_q, ax_c, ax_h, xlim, q_lim, c_lim, c_ticks, h_lim, h_ticks)
    ax_h.legend(loc="lower right", fontsize=8, framealpha=1.0, edgecolor="black")
    ax_c.text(0.05, 0.70, "resin fraction", transform=ax_c.transAxes, fontsize=9)
    ax_c.text(0.05, 0.22, "thickness", transform=ax_c.transAxes, fontsize=9)
    ax_c.set_xlabel(f"Radial position  r  [mm]\n{label}")


def _style_flux_axes(
    ax_q: plt.Axes,
    ax_c: plt.Axes,
    ax_h: plt.Axes,
    xlim: tuple[float, float],
    q_lim: float,
    c_lim: tuple[float, float],
    c_ticks: tuple[float, ...],
    h_lim: tuple[float, float],
    h_ticks: tuple[int, ...],
) -> None:
    """Fig.13 パネルの軸範囲・目盛・ラベルを論文に合わせる。"""
    ax_q.set_xlim(*xlim)
    ax_q.set_ylim(-q_lim, q_lim)
    ax_q.set_ylabel(r"Normalized flux $Q$ [$10^{-4}$]")
    _paper_grid(ax_q)

    ax_c.set_xlim(*xlim)
    ax_c.set_ylim(*c_lim)
    ax_c.set_yticks(list(c_ticks))
    ax_c.set_ylabel("Resin fraction  c [-]")
    _paper_grid(ax_c)

    ax_h.set_ylim(*h_lim)
    ax_h.set_yticks(list(h_ticks))
    ax_h.set_ylabel(r"Thickness  h  [µm]")


# ---------------------------------------------------------------------------
# Fig.15 — アブレーション: (a) σ_c = 0、(b) F(r) = 1
# ---------------------------------------------------------------------------


def plot_ablation(
    result_no_soluto: SimulationResult,
    result_uniform_evap: SimulationResult,
    output_dir: str | pathlib.Path = "output/plots",
    times: tuple[float, ...] = (0.0, 40.0, 60.0, 80.0, 120.0, 200.0),
) -> None:
    """Fig.15: (a) solutocapillary なし、(b) 一様蒸発 F(r)=1 のスナップショット。"""
    output_dir = pathlib.Path(output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)

    _plot_thickness_panel(axes[0], result_no_soluto, times)
    axes[0].set_ylabel("Thickness  h  [µm]")
    axes[0].set_title(r"(a)  $\sigma_c = 0$", fontsize=11)
    axes[0].legend(loc="upper left", fontsize=8, framealpha=1.0, edgecolor="black")

    _plot_thickness_panel(axes[1], result_uniform_evap, times)
    axes[1].set_title(r"(b)  $\mathcal{F}(r) = 1$", fontsize=11)

    fig.tight_layout()
    _save(fig, output_dir, "fig15_ablation.png")
