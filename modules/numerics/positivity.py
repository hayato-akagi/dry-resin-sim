"""positivity-preserving スキーム（§12, Diez & Kondic 2002 / Zhornitskaya & Bertozzi 2000）。

Laplace 圧項のモビリティ h³ を、セル中心値の平均ではなくフェースで
    ã(h_i, h_{i+1}) = (h_{i+1} - h_i) / (G'(h_{i+1}) - G'(h_i)),   G'(h) = -1/(2h²)
                    = 2 h_i² h_{i+1}² / (h_i + h_{i+1})
と評価する（調和平均型）。どちらかの隣接セルで h→0 ならフェースモビリティが
0 に落ちるため、乾いたセルから液を吸い出すフラックスが立たず、h ≥ 0 が
スキームレベルで保たれる。算術平均では片側 h=0 でもモビリティが残り、
h < 0 の非物理解とそれに由来する人工不安定を生む（論文 Sec.III C, ref.17）。

solutocapillary 項の h² は論文では QUICK 適用対象（PPS の対象外）。
h < 0 由来の負係数を防ぐ安全策としてクリップ版 h_squared_pos を用いる。
"""

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "mobility_faces_pps",
    "h_squared_pos",
]


def mobility_faces_pps(h: NDArray[np.float64]) -> NDArray[np.float64]:
    """Positivity-preserving フェースモビリティ ã（式11 第1項の h³）。

    ã_{i+1/2} = 2 h_i² h_{i+1}² / (h_i + h_{i+1})   （h は 0 でクリップ）

    性質:
      - 一様膜で厳密: ã(h, h) = h³
      - 隣接どちらかが h=0 なら ã=0 → 乾きセルからの吸い出しフラックスが消滅

    h: (N,) — セル中心膜厚 [m]
    返値: (N-1,) — 内部フェース値 [m³]
    """
    h_pos = np.maximum(h, 0.0)
    left = h_pos[:-1]
    right = h_pos[1:]
    denom = left + right
    denom_safe = np.where(denom > 0.0, denom, 1.0)
    return np.where(denom > 0.0, 2.0 * left**2 * right**2 / denom_safe, 0.0)


def h_squared_pos(h: NDArray[np.float64]) -> NDArray[np.float64]:
    """Positivity クリップ版 h²: h < 0 を 0 にクリップしてから 2 乗する。

    フラックス Q の solutocapillary 係数 σ_c h²/2µ に使用する（式11 第2項）。

    h: (N,) — 膜厚 [m]
    返値: (N,) — max(h, 0)²  [m²]
    """
    return np.maximum(h, 0.0) ** 2
