"""concentration ソルバーの DI 境界 Protocol 定義。

thickness.protocols.MaterialPropsProtocol より要求が少ない（σ, µ 不要）。
"""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = ["ConcentrationMaterialPropsProtocol"]


class ConcentrationMaterialPropsProtocol(Protocol):
    """concentration solver が材料物性に要求する構造的インターフェース。

    メソッド:
        compute_diffusivity: D(c) [m²/s]
        compute_evaporation: E(c, r) [m/s]
    """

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
