"""Fig.14 再現スクリプト: 内側ビード運動のパラメータ依存性。

系列（論文 Fig.14 のシミュレーション点＝開いたシンボルに対応）:
  E0 = 2.8e-8 / 3.4e-8 / 1.1e-7 m/s  ×  µ_ini = 112 mPa·s（c0 ≈ 0.500）
  E0 = 3.4e-8 m/s                    ×  µ_ini = 216 mPa·s（c0 ≈ 0.534）

各点で h0 を振り、内側ビード底の軌跡に r(t) = r_inf + A exp(-t/τ) を
フィットして移動距離 A と時定数 τ を測定する（論文 Sec.V, 式22）。
"""

import pathlib
from dataclasses import dataclass

from modules import DrivingForce
from modules.lubrication.public import (
    GridConfig,
    InitialCondition,
    LubricationConfig,
    TimeConfig,
    run_simulation,
)
from modules.material_properties.public import get_default_constants
from views.analysis import fit_exp_decay, track_extrema
from views.plotting_parameter import SweepPoint, plot_parameter_sweep

from .common import PaperMaterialProps, c0_from_initial_viscosity, make_paper_constants


@dataclass(frozen=True)
class _Series:
    E0: float      # 純溶媒蒸発速度 [m/s]
    mu_ini: float  # 初期粘度 [Pa·s]


_SERIES: list[_Series] = [
    _Series(E0=2.8e-8, mu_ini=0.112),
    _Series(E0=3.4e-8, mu_ini=0.112),
    _Series(E0=1.1e-7, mu_ini=0.112),
    _Series(E0=3.4e-8, mu_ini=0.216),
]

# 初期膜厚の掃引値 [m]（論文 (a) の横軸範囲 10–60 µm に対応）
_H0_VALS: list[float] = [15e-6, 25e-6, 35e-6, 45e-6, 55e-6]


def run(output_dir: str | pathlib.Path = "output/plots") -> None:
    """Fig.14 を生成して output_dir に保存する。"""
    points: list[SweepPoint] = []
    for series in _SERIES:
        points.extend(_measure_series(series))
    plot_parameter_sweep(points, output_dir=output_dir)
    print(f"Fig.14 saved to {output_dir}/fig14_parameter.png")


# ---------------------------------------------------------------------------
# プライベート: 1 系列の掃引と測定
# ---------------------------------------------------------------------------


def _measure_series(series: _Series) -> list[SweepPoint]:
    """1 系列（E0, µ_ini 固定）で h0 を掃引し A, τ を測定する。"""
    points: list[SweepPoint] = []
    for h0 in _H0_VALS:
        point = _measure_point(series, h0)
        points.append(point)
        print(
            f"  E0={series.E0:.1e}, mu_ini={series.mu_ini*1e3:.0f}mPa·s, "
            f"h0={h0*1e6:.0f}µm → A={point.A*1e3:.2f}mm, tau={point.tau:.1f}s"
        )
    return points


def _measure_point(series: _Series, h0: float) -> SweepPoint:
    """1 点分のシミュレーションを実行し、内側ビード底の指数フィットで A, τ を得る。"""
    result = run_simulation(_build_config(series, h0), _build_props(series))
    traj = track_extrema(result)["inner_bottom"]
    t_arr, r_arr = traj.as_arrays()
    fit = fit_exp_decay(t_arr, r_arr)
    return SweepPoint(
        h0=h0, E0=series.E0, mu_ini=series.mu_ini, A=abs(fit.A), tau=fit.tau
    )


def _build_config(series: _Series, h0: float) -> LubricationConfig:
    """τ = h0/(K_µ E0) の 4–5 倍まで追跡できる t_end を選ぶ（式22）。"""
    K_mu = get_default_constants().K_mu
    tau_scale = h0 / (K_mu * series.E0)  # [s]
    t_end = float(min(400.0, max(150.0, 4.5 * tau_scale)))
    return LubricationConfig(
        grid=GridConfig(N_r=300, R=75e-3),
        time=TimeConfig(dt=5e-3, t_end=t_end, save_interval=2.0),
        ic=InitialCondition(
            h0=h0,
            c0=c0_from_initial_viscosity(series.mu_ini, get_default_constants()),
        ),
        driving_force=DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY,
    )


def _build_props(series: _Series) -> PaperMaterialProps:
    return PaperMaterialProps(constants=make_paper_constants(E0=series.E0))
