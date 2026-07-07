"""有限差分演算子（純粋関数）。

全関数はゴースト点付き拡張配列 f_ext (shape N+2) を受け取り、
N 個のセル中心値を返す。ゴースト点の構築は呼び出し側（grid.py）が担う。
"""

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "diff1",
    "laplacian_cyl",
    "divergence_cyl_faces",
    "gradient_faces_interior",
    "mean_faces_interior",
]


def diff1(f_ext: NDArray[np.float64], dr: float) -> NDArray[np.float64]:
    """中央差分 1 階微分 df/dr。

    f_ext: (N+2,) — ゴースト点を含む配列
    dr: グリッド間隔 [m]
    返値: (N,) — セル中心での df/dr

    精度: O(Δr²)
    """
    return (f_ext[2:] - f_ext[:-2]) / (2.0 * dr)


def laplacian_cyl(
    f_ext: NDArray[np.float64],
    r: NDArray[np.float64],
    r_faces: NDArray[np.float64],
    dr: float,
) -> NDArray[np.float64]:
    """保存型 FV 離散化による円筒ラプラシアン (1/r) d/dr(r df/dr)。

    f_ext:   (N+2,) — ゴースト点を含む配列
    r:       (N,)   — セル中心半径 [m]
    r_faces: (N+1,) — フェース半径 [m]  (r_faces[0]=0, r_faces[-1]=R)
    dr:      グリッド間隔 [m]
    返値:    (N,)

    離散化:
        κ_i = [r_{i+1/2}*(f_{i+1}-f_i) - r_{i-1/2}*(f_i-f_{i-1})] / (r_i * Δr²)

    r=0 では r_faces[0]=0 なので左フラックス項が自動的に消え、
    軸対称の特異点が回避される。精度: O(Δr²)
    """
    flux_right = r_faces[1:] * (f_ext[2:] - f_ext[1:-1])    # r_{i+1/2}*(f_{i+1}-f_i)
    flux_left  = r_faces[:-1] * (f_ext[1:-1] - f_ext[:-2])  # r_{i-1/2}*(f_i-f_{i-1})
    return (flux_right - flux_left) / (r * dr ** 2)


def gradient_faces_interior(
    f: NDArray[np.float64],
    dr: float,
) -> NDArray[np.float64]:
    """内部フェース i+1/2 (i=0..N-2) での勾配 (f_{i+1} - f_i) / Δr。

    f:  (N,) — セル中心値
    dr: グリッド間隔 [m]
    返値: (N-1,) — 内部フェースでの df/dr

    フェースを挟む 2 セルの差分なので、格子最高波数（ソートゥース）モード
    にも応答する（中央差分 diff1 はソートゥースで厳密に 0 になる）。
    精度: O(Δr²)（フェース中心で評価）
    """
    return (f[1:] - f[:-1]) / dr


def mean_faces_interior(f: NDArray[np.float64]) -> NDArray[np.float64]:
    """内部フェース i+1/2 (i=0..N-2) での算術平均 (f_i + f_{i+1}) / 2。

    f: (N,) — セル中心値
    返値: (N-1,) — 内部フェースでの補間値

    フェースモビリティ（α, h²/µ 等）の補間に使用する。精度: O(Δr²)
    """
    return 0.5 * (f[:-1] + f[1:])


def divergence_cyl_faces(
    flux_faces: NDArray[np.float64],
    r: NDArray[np.float64],
    r_faces: NDArray[np.float64],
    dr: float,
) -> NDArray[np.float64]:
    """フェース中心フラックスから円筒発散 (1/r) d/dr(r Q) を計算する。

    flux_faces: (N+1,) — フェース中心でのフラックス Q [m²/s]
    r:          (N,)   — セル中心半径 [m]
    r_faces:    (N+1,) — フェース半径 [m]
    dr:         グリッド間隔 [m]
    返値:       (N,)

    離散化:
        div_i = (r_{i+1/2} Q_{i+1/2} - r_{i-1/2} Q_{i-1/2}) / (r_i * Δr)

    r=0 では r_faces[0]=0 なので左フラックス項が自動的に消える。
    精度: O(Δr²)（フラックスが 2 次精度で与えられる場合）
    """
    return (
        r_faces[1:] * flux_faces[1:] - r_faces[:-1] * flux_faces[:-1]
    ) / (r * dr)
