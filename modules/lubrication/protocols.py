"""lubrication ソルバーの DI 境界 Protocol 定義。

thickness.MaterialPropsProtocol と concentration.ConcentrationMaterialPropsProtocol
を統合したスーパーセット。thickness/solver.py と concentration/solver.py が要求する
全メソッドを含む。
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = ["LubricationMaterialPropsProtocol"]


class LubricationMaterialPropsProtocol(Protocol):
    """lubrication solver が material_properties モジュールに要求するインターフェース。

    属性:
        sigma_c: ∂σ/∂c [N/m] — solutocapillary 係数（定数）
    メソッド:
        compute_surface_tension: σ(c) [N/m]   式(2)
        compute_viscosity:       µ(c) [Pa·s]   式(3)
        compute_diffusivity:     D(c) [m²/s]   式(4)
        compute_evaporation:     E(c, r) [m/s] 式(5)
    """

    sigma_c: float  # ∂σ/∂c [N/m]

    def compute_surface_tension(
        self, c: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """表面張力 σ(c) [N/m]。式(2)。"""
        ...

    def compute_viscosity(
        self, c: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """粘度 µ(c) [Pa·s]。式(3)。"""
        ...

    def compute_diffusivity(
        self, c: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """拡散係数 D(c) [m²/s]。式(4)。"""
        ...

    def compute_evaporation(
        self, c: NDArray[np.float64], r: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """蒸発速度 E(c, r) [m/s]。式(5)。"""
        ...
