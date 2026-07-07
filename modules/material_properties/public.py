"""material_properties モジュールの公開 API。

他モジュールはこのファイル経由でのみ本モジュールにアクセスする。
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from .constants import PhysicalConstants, get_default_constants
from . import resin_solvent as _rs

__all__ = [
    "PhysicalConstants",
    "get_default_constants",
    "MaterialPropertiesResult",
    "compute_surface_tension",
    "compute_viscosity",
    "compute_diffusivity",
    "compute_evaporation_shape",
    "compute_solvent_activity",
    "compute_evaporation",
    "compute_volume_fraction_from_weight",
    "compute_all_properties",
]


class MaterialPropertiesResult(BaseModel):
    """一点の濃度場・座標場における全物性の計算結果。

    全フィールドは入力と同形の NDArray。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    sigma: NDArray[np.float64]        # 表面張力 [N/m]
    mu: NDArray[np.float64]           # 粘度 [Pa·s]
    diffusivity: NDArray[np.float64]  # 拡散係数 [m²/s]
    evaporation: NDArray[np.float64]  # 蒸発速度 [m/s]
    chi_s: NDArray[np.float64]        # 溶媒モル分率 [-]


def compute_surface_tension(
    c: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """表面張力 σ(c) [N/m]。式(2)。"""
    return _rs.compute_surface_tension(c, props)


def compute_viscosity(
    c: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """粘度 µ(c) [Pa·s]。式(3)。"""
    return _rs.compute_viscosity(c, props)


def compute_diffusivity(
    c: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """拡散係数 D(c) [m²/s]。式(4)。"""
    return _rs.compute_diffusivity(c, props)


def compute_evaporation_shape(
    r: NDArray[np.float64],
    props: PhysicalConstants,
    normalized: bool = False,
) -> NDArray[np.float64]:
    """蒸発形状関数 F(r) [-]。式(16)。

    normalized=True で円板面積平均 1 に規格化（論文図の再現用）。
    """
    return _rs.compute_evaporation_shape(r, props, normalized=normalized)


def compute_solvent_activity(
    c: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """溶媒モル分率 χ_s(c) [-]。式(6)。"""
    return _rs.compute_solvent_activity(c, props)


def compute_evaporation(
    c: NDArray[np.float64],
    r: NDArray[np.float64],
    props: PhysicalConstants,
    normalized_shape: bool = False,
) -> NDArray[np.float64]:
    """蒸発速度 E(c, r) [m/s]。式(5)。

    normalized_shape=True で F(r) を面積平均 1 に規格化（論文図の再現用）。
    """
    return _rs.compute_evaporation(c, r, props, normalized_shape=normalized_shape)


def compute_volume_fraction_from_weight(
    w: NDArray[np.float64],
    props: PhysicalConstants,
) -> NDArray[np.float64]:
    """重量分率 w → 体積分率 c の変換 [-]。式(1)。"""
    return _rs.compute_volume_fraction_from_weight(w, props)


def compute_all_properties(
    c: NDArray[np.float64],
    r: NDArray[np.float64],
    props: PhysicalConstants,
) -> MaterialPropertiesResult:
    """濃度場 c・半径座標 r における全物性を一括計算する。

    ソルバーが各タイムステップで呼び出す統合インターフェース。
    """
    return MaterialPropertiesResult(
        sigma=_rs.compute_surface_tension(c, props),
        mu=_rs.compute_viscosity(c, props),
        diffusivity=_rs.compute_diffusivity(c, props),
        evaporation=_rs.compute_evaporation(c, r, props),
        chi_s=_rs.compute_solvent_activity(c, props),
    )
