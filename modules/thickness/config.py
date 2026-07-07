"""thickness ソルバー固有の設定。グリッドは GridResult で別途渡す。"""

from pydantic import BaseModel

from modules import DrivingForce

__all__ = ["ThicknessConfig"]


class ThicknessConfig(BaseModel):
    """フラックス Q の計算に含める物理駆動力を制御する設定。

    driving_force で DrivingForce フラグを組み合わせることで、
    Fig.15 の ablation 実験（Laplace 項のみ / solutocapillary 項のみ）を再現できる。
    """

    driving_force: DrivingForce = (
        DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY
    )
