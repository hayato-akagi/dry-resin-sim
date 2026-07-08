"""LubricationConfig: グリッド・時間・初期条件・ソルバーモードの設定。"""

from typing import Literal

from pydantic import BaseModel, Field

from modules import DrivingForce

__all__ = ["GridConfig", "TimeConfig", "InitialCondition", "LubricationConfig"]


class GridConfig(BaseModel):
    """計算グリッドの設定。"""

    N_r: int = 200    # 検証用デフォルト（最終本番は 3000）
    R: float = 75e-3  # 基板半径 [m]


class TimeConfig(BaseModel):
    """時間積分の設定。"""

    dt: float = 1.0e-2         # 時間刻み [s]
    t_end: float = 300.0       # 終了時刻 [s]
    save_interval: float = 10.0  # スナップショット保存間隔 [s]


class InitialCondition(BaseModel):
    """初期条件パラメータ（Table II, 式18）。"""

    c0: float = 0.56       # 初期樹脂体積分率 [-]
    h0: float = 35.7e-6    # 初期平均膜厚 [m]
    L_in: float = 2.0e-3   # 内側特性長 [m]
    L_out: float = 1.5e-3  # 外側特性長 [m]
    beta: float = 1.2      # 初期ビード振幅 [-]


class LubricationConfig(BaseModel):
    """ルブリケーションシミュレーション全体の設定。"""

    grid: GridConfig = Field(default_factory=GridConfig)
    time: TimeConfig = Field(default_factory=TimeConfig)
    ic: InitialCondition = Field(default_factory=InitialCondition)
    driving_force: DrivingForce = DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY
    # 完全陰解法（NK+CN, 論文 Sec.III C）がデフォルト。semi_implicit は検証用の
    # 高速モード（陽解法 CFL 制約 Δt ∝ Δr² あり・正値性保証なし, §15.1）。
    solver_mode: Literal["semi_implicit", "full_implicit"] = "full_implicit"
