"""positivity-preserving スキーム（§12）。

Laplace 圧項の h³ 係数に適用し、h < 0 由来の人工不安定を防止する。
h < 0 を 0 にクリップしてから累乗することで正値性を保証する。
"""

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "h_cubed_pos",
    "h_squared_pos",
]


def h_cubed_pos(h: NDArray[np.float64]) -> NDArray[np.float64]:
    """Positivity-preserving h³: h < 0 を 0 にクリップしてから 3 乗する。

    フラックス Q の Laplace 圧係数 σh³/3µ に使用する（式11）。

    h: (N,) — 膜厚 [m]
    返値: (N,) — max(h, 0)³  [m³]
    """
    return np.maximum(h, 0.0) ** 3


def h_squared_pos(h: NDArray[np.float64]) -> NDArray[np.float64]:
    """Positivity-preserving h²: h < 0 を 0 にクリップしてから 2 乗する。

    フラックス Q の solutocapillary 係数 σ_c h²/2µ に使用する（式11）。

    h: (N,) — 膜厚 [m]
    返値: (N,) — max(h, 0)²  [m²]
    """
    return np.maximum(h, 0.0) ** 2
