"""Fig.15 再現スクリプト: アブレーション実験（2 パネル, 論文と同時刻・同配色）。

(a) σ_c = 0: solutocapillary 効果なし → 単一ビードのまま減衰（分離しない）
(b) F(r) = 1: 一様蒸発 → 分離と内側移動は起こるが外側ビードは不明瞭

他のパラメータは Table II（Fig.10 と同一）。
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
from views.plotting import plot_ablation

from .common import PaperMaterialProps, make_paper_constants


def run(output_dir: str | pathlib.Path = "output/plots") -> None:
    """Fig.15 を生成して output_dir に保存する。"""
    result_no_soluto = _run_case(
        PaperMaterialProps(constants=make_paper_constants(sigma_c=0.0))
    )
    result_uniform = _run_case(
        PaperMaterialProps(uniform_evaporation=True)
    )
    plot_ablation(result_no_soluto, result_uniform, output_dir=output_dir)
    print(f"Fig.15 saved to {output_dir}/fig15_ablation.png")


def _run_case(props: PaperMaterialProps) -> SimulationResult:
    config = LubricationConfig(
        grid=GridConfig(N_r=500, R=75e-3),
        time=TimeConfig(dt=2e-3, t_end=200.0, save_interval=10.0),
        ic=InitialCondition(),
        driving_force=DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY,
    )
    return run_simulation(config, props)
