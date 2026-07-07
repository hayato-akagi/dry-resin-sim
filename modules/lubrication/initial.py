"""式(18) の初期膜厚プロファイル（Mexican hat ψ 関数）と初期濃度場。

h(r, 0) = h0 * [1 + β * ψ((R - L_out - r) / L_in) * tanh(π (R-r) / L_out)]
ψ(ξ) = (1 - ξ²) * exp(-2 ξ²)

c(r, 0) = c0  （一様）
"""

import numpy as np
from numpy.typing import NDArray

from modules.numerics.public import GridResult

from .config import InitialCondition

__all__ = ["make_initial_thickness", "make_initial_concentration"]


def make_initial_thickness(
    grid: GridResult, ic: InitialCondition
) -> NDArray[np.float64]:
    """式(18) の初期膜厚 h(r, 0) を返す [m]。

    Mexican hat ψ 関数が接触線近傍 (r ~ R - L_out) に単一ビードを形成する。
    """
    xi = (grid.R - ic.L_out - grid.r) / ic.L_in  # 式(18) の無次元引数
    psi = _mexican_hat(xi)
    taper = np.tanh(np.pi * (grid.R - grid.r) / ic.L_out)
    return ic.h0 * (1.0 + ic.beta * psi * taper)


def make_initial_concentration(
    grid: GridResult, ic: InitialCondition
) -> NDArray[np.float64]:
    """初期濃度 c(r, 0) = c0（一様）を返す [-]。"""
    return np.full(grid.N_r, ic.c0)


# ---------------------------------------------------------------------------
# プライベート
# ---------------------------------------------------------------------------


def _mexican_hat(xi: NDArray[np.float64]) -> NDArray[np.float64]:
    """ψ(ξ) = (1 - ξ²) exp(-2 ξ²)。式(18)。"""
    return (1.0 - xi ** 2) * np.exp(-2.0 * xi ** 2)
