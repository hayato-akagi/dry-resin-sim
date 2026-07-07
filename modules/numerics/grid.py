"""グリッド生成とゴースト点拡張。

セル中心配置: r_i = (i + 1/2) * Δr, i = 0..N_r-1 （§12）。
r = R を踏まないことで F(r) の発散と h=0 の特異点を回避する。
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "GridResult",
    "make_grid",
    "extend_neumann",
    "extend_dirichlet_right",
]


@dataclass(frozen=True)
class GridResult:
    """グリッドの座標・間隔をまとめた不変コンテナ。"""

    r: NDArray[np.float64]        # セル中心半径 [m], shape (N_r,)
    r_faces: NDArray[np.float64]  # フェース半径 [m], shape (N_r+1,)  r=0 から r=R まで
    dr: float                     # グリッド間隔 [m]
    N_r: int                      # セル数 [-]
    R: float                      # 基板半径 [m]


def make_grid(N_r: int, R: float) -> GridResult:
    """セル中心グリッドを生成する。

    r_i = (i + 0.5) * dr,  i = 0..N_r-1   （§12）
    フェース: r_{i+1/2} = (i+1) * dr,  i = 0..N_r-1 （r=0 を含む N_r+1 点）
    """
    dr = R / N_r
    r = (np.arange(N_r, dtype=np.float64) + 0.5) * dr
    r_faces = np.arange(N_r + 1, dtype=np.float64) * dr  # 0, dr, 2dr, ..., R
    return GridResult(r=r, r_faces=r_faces, dr=dr, N_r=N_r, R=R)


def extend_neumann(f: NDArray[np.float64]) -> NDArray[np.float64]:
    """両端ゼロ勾配（Neumann）ゴースト点を付加する。

    左端（r=0）: 軸対称 ∂f/∂r = 0 → ghost = f[0]
    右端（r=R）: Neumann ∂f/∂r = 0 → ghost = f[-1]

    f: (N,) → 返値: (N+2,)
    """
    return np.concatenate(([f[0]], f, [f[-1]]))


def extend_dirichlet_right(
    f: NDArray[np.float64],
    val: float = 0.0,
) -> NDArray[np.float64]:
    """左端 Neumann・右端 Dirichlet ゴースト点を付加する。

    左端（r=0）: 軸対称 → ghost = f[0]
    右端（r=R）: 線形補間でフェース値が val になるよう ghost = 2*val - f[-1]

    膜厚 h の境界条件 h(R)=0 に使用する。

    f: (N,) → 返値: (N+2,)
    """
    ghost_right = 2.0 * val - f[-1]
    return np.concatenate(([f[0]], f, [ghost_right]))
