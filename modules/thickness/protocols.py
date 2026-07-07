"""thickness ソルバーの DI 境界 Protocol 定義。

solver.py は MaterialPropsProtocol 型を引数で受け取る。
本番では lubrication がアダプタを注入し、テストでは軽量なモック実装を注入する。
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = ["MaterialPropsProtocol"]


class MaterialPropsProtocol(Protocol):
    """thickness solver が材料物性に要求する構造的インターフェース。

    属性:
        sigma_c: ∂σ/∂c [N/m] — solutocapillary 係数（定数）
    メソッド:
        compute_surface_tension: σ(c) [N/m]
        compute_viscosity:       µ(c) [Pa·s]
        compute_evaporation:     E(c, r) [m/s]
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

    def compute_evaporation(
        self, c: NDArray[np.float64], r: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """蒸発速度 E(c, r) [m/s]。式(5)。"""
        ...
