"""figures/ 共有の物性アダプタとパラメータ変換ヘルパ。

各図スクリプトが lubrication に注入する MaterialProps アダプタを一元化する。
論文の式(5) E(c,r) = E0·χs(c)·F(r)，式(16) F(r) = [1-(r/R)²]^(-1/2) をそのまま
適用する（非規格化 F, normalize_evaporation_shape=False がデフォルト）。

E0=3.4e-8 m/s は「r=0 での純溶媒蒸発速度」（論文 Table I の定義）であり，
面積平均は ∫F·2r/R²dr = 2 倍になるが，これが論文 Fig.7(b) の乾燥曲線と整合する
（h0=50.5µm が ~800s で乾燥 ← unnormalized F で dh/dt=6.28e-8 m/s）。
"""

import dataclasses
import math

import numpy as np
from numpy.typing import NDArray

from modules.material_properties.public import (
    PhysicalConstants,
    compute_diffusivity,
    compute_evaporation,
    compute_solvent_activity,
    compute_surface_tension,
    compute_viscosity,
    get_default_constants,
)

__all__ = [
    "PaperMaterialProps",
    "make_paper_constants",
    "c0_from_initial_viscosity",
]


@dataclasses.dataclass
class PaperMaterialProps:
    """論文図再現用の LubricationMaterialPropsProtocol 実装。

    normalize_evaporation_shape: True にすると F(r)/2 を使用（非推奨, 研究用）
                                 False（デフォルト）= 論文式(16) のまま非規格化 F
    uniform_evaporation:         F(r) = 1 の一様蒸発（Fig.15(b) アブレーション用）
    """

    constants: PhysicalConstants = dataclasses.field(
        default_factory=get_default_constants
    )
    normalize_evaporation_shape: bool = False
    uniform_evaporation: bool = False

    @property
    def sigma_c(self) -> float:
        """表面張力の濃度係数 ∂σ/∂c [N/m]。"""
        return self.constants.sigma_c

    def compute_surface_tension(
        self, c: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return compute_surface_tension(c, self.constants)

    def compute_viscosity(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        return compute_viscosity(c, self.constants)

    def compute_diffusivity(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        return compute_diffusivity(c, self.constants)

    def compute_evaporation(
        self, c: NDArray[np.float64], r: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """蒸発速度 E(c, r) [m/s]。式(5)。"""
        if self.uniform_evaporation:
            return self.constants.E0 * compute_solvent_activity(c, self.constants)
        return compute_evaporation(
            c, r, self.constants,
            normalized_shape=self.normalize_evaporation_shape,
        )


def make_paper_constants(
    E0: float | None = None,
    sigma_c: float | None = None,
) -> PhysicalConstants:
    """Table I 定数の一部（E0, σ_c）を差し替えた PhysicalConstants を返す。

    Fig.14 の E0 スイープと Fig.15(a) の σ_c=0 アブレーションに使用する。
    """
    overrides: dict[str, float] = {}
    if E0 is not None:
        overrides["E0"] = E0
    if sigma_c is not None:
        overrides["sigma_c"] = sigma_c
    return dataclasses.replace(get_default_constants(), **overrides)


def c0_from_initial_viscosity(mu_ini: float, props: PhysicalConstants) -> float:
    """初期粘度 µ_ini [Pa·s] から初期樹脂体積分率 c0 を逆算する。

    式(3): µ(c) = µ0 exp[K_µ (c - c_b)]  →  c0 = c_b + ln(µ_ini/µ0)/K_µ

    論文 Fig.14 の µ_ini = 112e-3 / 216e-3 Pa·s 系列
    （それぞれ c0 ≈ 0.500 / 0.534）に対応する。
    """
    return props.c_b + math.log(mu_ini / props.mu0) / props.K_mu
