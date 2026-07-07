"""Fig.10 再現スクリプト: 膜厚 h(r,t) のスナップショット（Table II パラメータ）。

シミュレーション結果は output/results/fig10.npz に保存し、
Fig.11（極値追跡, t ≤ 350 s）と Fig.13（フラックス, t = 20–140 s）が再利用する。
そのため t_end=350 s・保存間隔 2 s で計算する。
"""

import pathlib

from modules import DrivingForce
from modules.lubrication.public import (
    GridConfig,
    InitialCondition,
    LubricationConfig,
    SimulationResult,
    TimeConfig,
    run_simulation,
)
from views.io import save_result
from views.plotting import plot_snapshots

from .common import PaperMaterialProps

NPZ_PATH = pathlib.Path("output/results/fig10.npz")

# 論文 Fig.10 のスナップショット時刻 [s]
_PAPER_TIMES: tuple[float, ...] = (0.0, 40.0, 60.0, 80.0, 120.0, 200.0)


def run(output_dir: str | pathlib.Path = "output/plots") -> None:
    """Fig.10 を生成して output_dir に保存する。"""
    result = simulate_table2_case()
    save_result(result, NPZ_PATH)
    plot_snapshots(result, output_dir=output_dir, times=_PAPER_TIMES)
    print(f"Fig.10 saved to {output_dir}/fig10_snapshots.png")


def simulate_table2_case() -> SimulationResult:
    """Table II の条件で t=350 s まで計算する（Fig.10/11/13 共通データ）。"""
    config = LubricationConfig(
        grid=GridConfig(N_r=1000, R=75e-3),
        time=TimeConfig(dt=2e-3, t_end=350.0, save_interval=2.0),
        ic=InitialCondition(),
        driving_force=DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY,
    )
    return run_simulation(config, PaperMaterialProps())
