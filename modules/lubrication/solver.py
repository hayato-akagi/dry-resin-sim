"""メインタイムループと結果型。

run_simulation がエントリーポイント。solver_mode で完全陰解法
（"full_implicit", NK+CN, 論文 Sec.III C, デフォルト）と半陰解法
（"semi_implicit", 検証用高速モード, §15.1）を切り替える。
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from modules.concentration.public import ConcentrationConfig
from modules.numerics.public import GridResult, make_grid
from modules.thickness.public import ThicknessConfig, compute_flux

from .config import LubricationConfig
from .implicit import full_implicit_step, semi_implicit_step
from .initial import make_initial_concentration, make_initial_thickness
from .protocols import LubricationMaterialPropsProtocol

__all__ = ["SimulationSnapshot", "SimulationResult", "run_simulation"]


@dataclass
class SimulationSnapshot:
    """1 タイムポイントのシミュレーション状態。"""

    t: float                   # 時刻 [s]
    h: NDArray[np.float64]     # 膜厚 [m], shape (N_r,)
    c: NDArray[np.float64]     # 樹脂体積分率 [-], shape (N_r,)
    Q: NDArray[np.float64]     # 半径方向フラックス [m²/s], shape (N_r,)


class SimulationResult(BaseModel):
    """run_simulation の戻り値。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    snapshots: list[SimulationSnapshot]
    grid: GridResult


def run_simulation(
    config: LubricationConfig,
    props: LubricationMaterialPropsProtocol,
) -> SimulationResult:
    """ルブリケーション方程式を config で指定した時間範囲で数値積分する。

    スナップショットを save_interval ごとに記録して SimulationResult で返す。
    """
    grid = make_grid(config.grid.N_r, config.grid.R)
    h = make_initial_thickness(grid, config.ic)
    c = make_initial_concentration(grid, config.ic)

    thickness_config = ThicknessConfig(driving_force=config.driving_force)
    conc_config = ConcentrationConfig()
    step_fn = (
        full_implicit_step
        if config.solver_mode == "full_implicit"
        else semi_implicit_step
    )

    snapshots: list[SimulationSnapshot] = []
    t = 0.0
    t_next_save = 0.0

    while True:
        if t >= t_next_save - 1e-10 * config.time.dt:
            Q = compute_flux(h, c, grid, props, thickness_config)
            snapshots.append(
                SimulationSnapshot(t=t, h=h.copy(), c=c.copy(), Q=Q.copy())
            )
            t_next_save += config.time.save_interval

        if t >= config.time.t_end:
            break

        dt = min(config.time.dt, config.time.t_end - t)
        h, c = step_fn(h, c, grid, props, thickness_config, conc_config, dt)
        t += dt

    return SimulationResult(snapshots=snapshots, grid=grid)
