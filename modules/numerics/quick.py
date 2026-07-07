"""QUICK スキーム（Quadratic Upstream Interpolation for Convective Kinematics）。

Leonard (1979) の 3 次精度風上バイアス補間をフェース値計算に適用する（§12）。
式12 の solutocapillary 項と式15 の対流項に使用する。

フェース i+1/2 での補間式:
  u_{i+1/2} >= 0（左→右方向）:
      φ_{i+1/2} = (-φ_{i-1} + 6φ_i + 3φ_{i+1}) / 8

  u_{i+1/2} < 0（右→左方向）:
      φ_{i+1/2} = (3φ_i + 6φ_{i+1} - φ_{i+2}) / 8

境界フェース（r=0, r=R）の処理は呼び出し側が担う。
"""

import numpy as np
from numpy.typing import NDArray

__all__ = ["interp_face_quick_interior"]


def interp_face_quick_interior(
    f_ext: NDArray[np.float64],
    u_interior_faces: NDArray[np.float64],
) -> NDArray[np.float64]:
    """QUICK スキームで N-1 個の内部フェース値を補間する。

    f_ext:              (N+2,) — ゴースト点を含む配列
                         f_ext[0]  = ghost_left
                         f_ext[1]  = f[0]
                         ...
                         f_ext[N]  = f[N-1]
                         f_ext[N+1] = ghost_right
    u_interior_faces:   (N-1,) — 内部フェース i+1/2 (i=0..N-2) での速度 [m/s]
                         正値 = 左から右への流れ

    返値: (N-1,) — フェース i+1/2 (i=0..N-2) での補間値

    精度: O(Δr³)（速度場が滑らかな場合）
    ゴースト点を用いるため、i=0 および i=N-2 の境界セルでも
    同じ QUICK ステンシルが適用される。
    """
    N = len(f_ext) - 2  # 内部セル数

    # フェース k+1/2 (k=0..N-2) に対応する f_ext インデックス:
    #   far_up  = f_ext[k]     (u>=0: 遠上流)
    #   up      = f_ext[k+1]   (u>=0: 上流)
    #   down    = f_ext[k+2]   (u>=0: 下流)
    #   far_dn  = f_ext[k+3]   (u<0:  遠下流)
    k = np.arange(N - 1)  # shape (N-1,)

    face_pos = (-f_ext[k] + 6.0 * f_ext[k + 1] + 3.0 * f_ext[k + 2]) / 8.0
    face_neg = (3.0 * f_ext[k + 1] + 6.0 * f_ext[k + 2] - f_ext[k + 3]) / 8.0

    return np.where(u_interior_faces >= 0.0, face_pos, face_neg)
