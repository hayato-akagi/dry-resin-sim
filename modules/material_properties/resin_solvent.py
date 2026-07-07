"""樹脂-溶媒系の物性純粋関数群。

全関数は副作用なし。引数 c は樹脂の体積分率 [-]。
"""

import numpy as np
from numpy.typing import NDArray

from .constants import PhysicalConstants

__all__ = [
    "compute_surface_tension",
    "compute_viscosity",
    "compute_diffusivity",
    "compute_evaporation_shape",
    "compute_solvent_activity",
    "compute_evaporation",
    "compute_volume_fraction_from_weight",
]


def compute_surface_tension(
    c: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """表面張力 σ(c) [N/m]。式(2), 線形近似。

    σ(c) = σ0 + σ_c (c - c_b)
    """
    return props.sigma0 + props.sigma_c * (c - props.c_b)


def compute_viscosity(
    c: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """粘度 µ(c) [Pa·s]。式(3), 指数型。

    µ(c) = µ0 exp[ K_µ (c - c_b) ]
    """
    return props.mu0 * np.exp(props.K_mu * (c - props.c_b))


def compute_diffusivity(
    c: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """拡散係数 D(c) [m²/s]。式(4), 指数型。

    D(c) = D0 exp[ -K_D (c - c_b) ]
    """
    return props.D0 * np.exp(-props.K_D * (c - props.c_b))


def compute_evaporation_shape(
    r: NDArray[np.float64],
    props: PhysicalConstants,
    normalized: bool = False,
) -> NDArray[np.float64]:
    """蒸発形状関数 F(r) [-]。式(16), Deegan 型 (λ=1/2)。

    F(r) = [1 - (r/R)²]^(-1/2)

    デフォルト (normalized=False) は論文式(16) をそのまま使用する。
    E0 = 3.4e-8 m/s は「r=0 での純溶媒蒸発速度」（Table I）。
    面積平均は ∫F·2r/R²dr = 2 なので，平坦膜の平均蒸発速度は 2·E0·χs であり，
    h0=50.5µm が ~800s で乾燥する論文 Fig.7(b) と整合する。

    normalized=True（非推奨）は F/2 を返し，面積平均を 1 に揃える設定。

    注: r=R で発散するが、グリッドは r<R のみを踏む（§12 参照）。
    """
    shape = 1.0 / np.sqrt(1.0 - (r / props.R) ** 2)
    return shape / 2.0 if normalized else shape


def compute_solvent_activity(
    c: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """溶媒モル分率 χ_s(c) [-]。式(6), Raoult 則。

    χ_s(c) = (1-c)(ρ_s/M_s) / [ c(ρ_r/M_r) + (1-c)(ρ_s/M_s) ]

    c=0（純溶媒）→ 1、c=1（純樹脂）→ 0。
    """
    solvent_molar = (1.0 - c) * (props.rho_s / props.M_s)  # [mol/m³] 比例量
    resin_molar = c * (props.rho_r / props.M_r)             # [mol/m³] 比例量
    return solvent_molar / (resin_molar + solvent_molar)


def compute_evaporation(
    c: NDArray[np.float64],
    r: NDArray[np.float64],
    props: PhysicalConstants,
    normalized_shape: bool = False,
) -> NDArray[np.float64]:
    """蒸発速度 E(c, r) [m/s]。式(5)。

    E(c, r) = E0 · χ_s(c) · F(r)

    normalized_shape=True で F を面積平均 1 に規格化する
    （論文図の再現に使用。compute_evaporation_shape 参照）。
    """
    chi_s = compute_solvent_activity(c, props)
    shape = compute_evaporation_shape(r, props, normalized=normalized_shape)
    return props.E0 * chi_s * shape


def compute_volume_fraction_from_weight(
    w: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """重量分率 w から体積分率 c への変換 [−]。式(1)。

    c(w) = (w/ρ_r) / [ w/ρ_r + (1-w)/ρ_s ]

    w=0（純溶媒）→ c=0、w=1（純樹脂）→ c=1。
    """
    resin_vol = w / props.rho_r
    solvent_vol = (1.0 - w) / props.rho_s
    return resin_vol / (resin_vol + solvent_vol)
