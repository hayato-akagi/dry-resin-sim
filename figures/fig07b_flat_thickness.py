"""Fig.7(b) 再現スクリプト: 平坦領域の平均膜厚 h_ave の時間変化。

論文 Fig.7(b) は実験（干渉計）データだが、本スクリプトは同条件の
シミュレーション対応物を描く: 平坦膜（β=0）を乾燥させ、
エッジビード未到達領域（r < 65 mm）の平均膜厚と早期線形フィット
h = h_ini − E0 t を論文と同じ軸（t: 0–700 s, h: 0–60 µm）で表示する。

2 ケース（論文の凡例に対応）:
  Ω=600 rpm, Ts = 6.9 s  → h_ini ≈ 50.5 µm（青丸）
  Ω=600 rpm, Ts = 29.0 s → h_ini ≈ 24.5 µm（緑四角）
"""

import pathlib
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from modules import DrivingForce
from modules.lubrication.public import (
    GridConfig,
    InitialCondition,
    LubricationConfig,
    SimulationResult,
    TimeConfig,
    run_simulation,
)

from .common import PaperMaterialProps

__all__ = ["run"]

_R_FLAT_MM: float = 65.0   # 平坦領域外縁 [mm]: エッジビード（r > 65 mm）を除外
_T_FIT_MAX: float = 150.0  # 線形フィット適用上限 [s]（論文: early time range）


@dataclass
class _Case:
    label: str
    h0: float     # 初期膜厚 [m]
    color: str
    marker: str


_CASES: list[_Case] = [
    _Case(label=r"$\Omega$=600 rpm, $T_\mathrm{s}$ =  6.9 s",
          h0=50.5e-6, color="#0000a0", marker="o"),
    _Case(label=r"$\Omega$=600 rpm, $T_\mathrm{s}$ = 29.0 s",
          h0=24.5e-6, color="#007800", marker="s"),
]


def run(output_dir: str | pathlib.Path = "output/plots") -> None:
    """Fig.7(b) を生成して output_dir に保存する。"""
    output_dir = pathlib.Path(output_dir)

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for case in _CASES:
        result = _simulate(case)
        t_arr, h_ave = _extract_flat_average(result)
        h_ini, E0_fit = _fit_linear(t_arr, h_ave)
        _plot_case(ax, t_arr, h_ave, h_ini, E0_fit, case)
        print(f"  {case.label}: h_ini={h_ini:.1f} µm, E0_fit={E0_fit*1e-6:.2e} m/s")

    _finalize_axes(ax)
    _save_fig(fig, output_dir, "fig07b_flat_thickness.png")
    print(f"Fig.7(b) saved to {output_dir}/fig07b_flat_thickness.png")


# ---------------------------------------------------------------------------
# プライベート: シミュレーション実行
# ---------------------------------------------------------------------------


def _simulate(case: _Case) -> SimulationResult:
    """平坦膜（β=0）1 ケース分のシミュレーションを実行する。"""
    config = LubricationConfig(
        grid=GridConfig(N_r=300, R=75e-3),
        time=TimeConfig(dt=0.05, t_end=700.0, save_interval=10.0),
        ic=InitialCondition(h0=case.h0, beta=0.0),
        driving_force=DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY,
    )
    return run_simulation(config, PaperMaterialProps())


# ---------------------------------------------------------------------------
# プライベート: h_ave 抽出と線形フィット
# ---------------------------------------------------------------------------


def _extract_flat_average(
    result: SimulationResult,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """平坦領域（r < _R_FLAT_MM）の空間平均 h_ave [µm] を各スナップショットから抽出する。"""
    r_mm = result.grid.r * 1e3
    mask = r_mm < _R_FLAT_MM
    t_arr = np.array([s.t for s in result.snapshots])
    h_arr = np.array([np.mean(s.h[mask]) * 1e6 for s in result.snapshots])
    return t_arr, h_arr


def _fit_linear(
    t_arr: NDArray[np.float64],
    h_ave: NDArray[np.float64],
) -> tuple[float, float]:
    """早期線形域（t ≤ _T_FIT_MAX）に h = h_ini - E0*t をフィットする。

    返値: h_ini [µm], E0_fit [µm/s]（正値、蒸発速度に対応）
    """
    mask = t_arr <= _T_FIT_MAX
    coeffs = np.polyfit(t_arr[mask], h_ave[mask], 1)
    return coeffs[1], -coeffs[0]


# ---------------------------------------------------------------------------
# プライベート: 描画（論文 Fig.7(b) スタイル）
# ---------------------------------------------------------------------------


def _plot_case(
    ax: plt.Axes,
    t_arr: NDArray[np.float64],
    h_ave: NDArray[np.float64],
    h_ini: float,
    E0_fit: float,
    case: _Case,
) -> None:
    """開いたシンボル（間引き）と黒破線フィットを 1 ケース分描画する。"""
    step = max(1, len(t_arr) // 70)
    ax.plot(t_arr[::step], h_ave[::step], case.marker, ms=4,
            mfc="none", mec=case.color, label=case.label)
    t_fit = np.linspace(0.0, 700.0, 50)
    ax.plot(t_fit, h_ini - E0_fit * t_fit, "--", color="black", lw=1.0)


def _finalize_axes(ax: plt.Axes) -> None:
    ax.set_xlim(0, 700)
    ax.set_ylim(0, 60)
    ax.set_xticks(range(0, 701, 100))
    ax.set_yticks(range(0, 61, 10))
    ax.set_xlabel("Time  t  [s]")
    ax.set_ylabel(r"Average thickness  $h_\mathrm{ave}$  [µm]")
    ax.grid(True, linestyle=":", linewidth=0.6, color="0.55")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(loc="upper right", fontsize=9, framealpha=1.0, edgecolor="black")
    ax.text(0.06, 0.10, "(b)", transform=ax.transAxes, fontsize=13)


def _save_fig(fig: plt.Figure, output_dir: pathlib.Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
