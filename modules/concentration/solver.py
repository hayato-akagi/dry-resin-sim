"""式(15) の濃度発展方程式 ∂c/∂t の RHS 計算。

∂c/∂t = -(Q/h) ∂c/∂r                          ← 対流項
       + (1/(r h)) ∂/∂r (D r h ∂c/∂r)          ← 拡散項
       + E c / h                                ← 蒸発ソース項

全関数は副作用なし。時間積分は lubrication モジュールが担う。

対流項は QUICK スキームで離散化する（論文 Sec.III.C）。
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from modules.numerics.public import (
    GridResult,
    extend_neumann,
    interp_face_quick_interior,
)

from .config import ConcentrationConfig
from .protocols import ConcentrationMaterialPropsProtocol

__all__ = ["ConcentrationRHSResult", "compute_concentration_rhs"]


class ConcentrationRHSResult(BaseModel):
    """compute_concentration_rhs の計算結果。各項を個別に保持する。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dc_dt: NDArray[np.float64]      # ∂c/∂t [1/s]  = advection + diffusion + source
    advection: NDArray[np.float64]  # -(Q/h) ∂c/∂r [1/s]
    diffusion: NDArray[np.float64]  # (1/(rh)) ∂/∂r(Drh ∂c/∂r) [1/s]
    source: NDArray[np.float64]     # E c / h [1/s]


# ---------------------------------------------------------------------------
# 公開関数
# ---------------------------------------------------------------------------


def compute_concentration_rhs(
    c: NDArray[np.float64],
    h: NDArray[np.float64],
    Q: NDArray[np.float64],
    grid: GridResult,
    props: ConcentrationMaterialPropsProtocol,
    config: ConcentrationConfig,
) -> ConcentrationRHSResult:
    """式(15) の右辺 ∂c/∂t を各項ごとに計算する。

    c: 樹脂体積分率 [-], shape (N_r,)
    h: 膜厚 [m], shape (N_r,)
    Q: 半径方向フラックス [m²/s]（thickness モジュールから渡す）, shape (N_r,)
    """
    D = props.compute_diffusivity(c)
    E = props.compute_evaporation(c, grid.r)

    advection = _compute_advection(c, h, Q, grid, config.h_floor)
    diffusion = _compute_diffusion(c, h, D, grid, config.h_floor)
    source = _compute_source(c, h, E, config.h_floor)

    return ConcentrationRHSResult(
        dc_dt=advection + diffusion + source,
        advection=advection,
        diffusion=diffusion,
        source=source,
    )


# ---------------------------------------------------------------------------
# プライベート: 各項の計算
# ---------------------------------------------------------------------------


def _compute_advection(
    c: NDArray[np.float64],
    h: NDArray[np.float64],
    Q: NDArray[np.float64],
    grid: GridResult,
    h_floor: float,
) -> NDArray[np.float64]:
    """対流項 -(Q/h) ∂c/∂r [1/s]。式(15) 第 1 項。

    QUICK スキームで c をフェースに補間し、フェース差分で ∂c/∂r を近似する。
    フェース速度符号は算術平均 Q で決定する（論文 Sec.III.C）。
    境界フェース（r=0, r=R）は Neumann BC: c_face = c_cell。
    """
    c_ext = extend_neumann(c)
    Q_interior_faces = (Q[:-1] + Q[1:]) / 2.0  # 内部フェース速度（N-1,）
    c_face_interior = interp_face_quick_interior(c_ext, Q_interior_faces)  # (N-1,)

    N = grid.N_r
    c_faces = np.empty(N + 1)
    c_faces[0] = c[0]              # Neumann r=0: ∂c/∂r=0
    c_faces[1:-1] = c_face_interior
    c_faces[-1] = c[-1]            # Neumann r=R: ∂c/∂r=0

    dc_dr = (c_faces[1:] - c_faces[:-1]) / grid.dr  # (N,) [1/m]
    h_safe = np.maximum(h, h_floor)
    return -(Q / h_safe) * dc_dr   # [m²/s / m * 1/m] = [1/s]


def _compute_diffusion(
    c: NDArray[np.float64],
    h: NDArray[np.float64],
    D: NDArray[np.float64],
    grid: GridResult,
    h_floor: float,
) -> NDArray[np.float64]:
    """拡散項 (1/(r h)) ∂/∂r(D r h ∂c/∂r) [1/s]。式(15) 第 2 項。

    保存型有限体積離散化:
        diff_i = [D_{i+1/2} r_{i+1/2} h_{i+1/2} (c_{i+1}-c_i)/Δr
                - D_{i-1/2} r_{i-1/2} h_{i-1/2} (c_i-c_{i-1})/Δr] / (r_i h_i Δr)

    D と h のフェース値は算術平均。
    r_faces[0]=0 により r=0 でのフラックスが自動的に消滅する（軸対称）。
    Neumann BC (∂c/∂r=0 at r=R) によりフェース [N] でのフラックスが消滅する。
    """
    c_ext = extend_neumann(c)
    h_safe = np.maximum(h, h_floor)
    D_h_ext = extend_neumann(D * h_safe)                            # (N+2,)

    D_h_faces = (D_h_ext[:-1] + D_h_ext[1:]) / 2.0                # (N+1,) フェース D*h
    dc_dr_faces = (c_ext[1:] - c_ext[:-1]) / grid.dr               # (N+1,) フェース ∂c/∂r

    diff_flux = D_h_faces * grid.r_faces * dc_dr_faces              # (N+1,) [m²/s * m/m] = [m²/s]
    return (diff_flux[1:] - diff_flux[:-1]) / (grid.r * h_safe * grid.dr)  # [1/s]


def _compute_source(
    c: NDArray[np.float64],
    h: NDArray[np.float64],
    E: NDArray[np.float64],
    h_floor: float,
) -> NDArray[np.float64]:
    """蒸発ソース項 E c / h [1/s]。式(15) 第 3 項。

    溶媒蒸発によって膜厚が減少するとき、樹脂体積分率が増加することを表す。
    h→0 で発散するため h_floor でクリップする。
    """
    h_safe = np.maximum(h, h_floor)
    return E * c / h_safe  # [m/s * 1 / m] = [1/s]
