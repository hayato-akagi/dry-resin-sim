from enum import IntFlag

__all__ = ["DrivingForce"]


class DrivingForce(IntFlag):
    """フラックス Q (式11) に含める物理駆動力の選択フラグ。

    アブレーション実験 (Fig.15) で個別に無効化するために使用する。
    """

    NONE = 0
    LAPLACE = 1          # Laplace 圧項: (σ h³/3µ) ∂/∂r[(1/r)∂/∂r(r ∂h/∂r)]
    SOLUTOCAPILLARY = 2  # 溶質毛管項: (σ_c h²/2µ) ∂c/∂r
