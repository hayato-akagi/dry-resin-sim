"""式(11)/(12) のフラックス Q と ∂h/∂t RHS 計算。

全関数は副作用なし。時間積分は lubrication モジュールが担う。

フラックスはフェース（セル境界 r_{i+1/2}）で直接評価する:
    Q_lap_{i+1/2} = (σ/3µ)_{i+1/2} · ã_{i+1/2} · (κ_{i+1} - κ_i) / Δr  （式11 第1項）
    ã_{i+1/2}     = 2 h_i² h_{i+1}² / (h_i + h_{i+1})   positivity-preserving（§12）
    Q_sol_{i+1/2} = v_{i+1/2} · QUICK(h²)_{i+1/2}          （式11 第2項）
    v_{i+1/2}     = σ_c (c_{i+1} - c_i) / (2 µ_{i+1/2} Δr)  [1/s]

「セル中心で Q を計算 → フェースへ算術平均」する方式は禁止:
∂κ/∂r・∂c/∂r の中央差分（2Δr 幅）が格子最高波数（ソートゥース）モードで
厳密に 0 になるため、4階微分項の平滑化がグリッドスケールで消失し、
数値振動が無減衰で成長する（本プロジェクトで実際に発生した不安定の原因）。
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from modules import DrivingForce
from modules.numerics.public import (
    GridResult,
    divergence_cyl_faces,
    extend_dirichlet_right,
    extend_neumann,
    gradient_faces_interior,
    h_squared_pos,
    interp_face_quick_interior,
    laplacian_cyl,
    mean_faces_interior,
    mobility_faces_pps,
)

from .config import ThicknessConfig
from .protocols import MaterialPropsProtocol

__all__ = ["ThicknessRHSResult", "compute_flux", "compute_thickness_rhs"]


class ThicknessRHSResult(BaseModel):
    """compute_thickness_rhs の計算結果。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dh_dt: NDArray[np.float64]       # ∂h/∂t [m/s]
    flux: NDArray[np.float64]        # Q セル中心 [m²/s]（フェース値の算術平均）
    evaporation: NDArray[np.float64] # E [m/s]


# ---------------------------------------------------------------------------
# 公開関数
# ---------------------------------------------------------------------------


def compute_flux(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: MaterialPropsProtocol,
    config: ThicknessConfig,
) -> NDArray[np.float64]:
    """式(11) のフラックス Q [m²/s] をセル中心で返す。

    Q = (σ h³/3µ) ∂κ/∂r + (σ_c h²/2µ) ∂c/∂r,  κ = (1/r) ∂/∂r(r ∂h/∂r)

    内部計算はフェースで行い、セル中心値は両側フェースの算術平均。
    スナップショット出力と濃度式（式15）の対流速度 ū = Q/h に使用する。
    """
    Q_faces = _compute_face_fluxes(h, c, grid, props, config)
    return _faces_to_cells(Q_faces)


def compute_thickness_rhs(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: MaterialPropsProtocol,
    config: ThicknessConfig,
) -> ThicknessRHSResult:
    """式(12) の右辺 ∂h/∂t = -(1/r)∂/∂r(rQ) - E を計算する。

    発散はフェースフラックスから保存型で評価する（体積保存が厳密に成立）。
    """
    Q_faces = _compute_face_fluxes(h, c, grid, props, config)
    div_Q = divergence_cyl_faces(Q_faces, grid.r, grid.r_faces, grid.dr)
    E = props.compute_evaporation(c, grid.r)
    return ThicknessRHSResult(
        dh_dt=-div_Q - E,
        flux=_faces_to_cells(Q_faces),
        evaporation=E,
    )


# ---------------------------------------------------------------------------
# プライベート: フェースフラックスの組み立て
# ---------------------------------------------------------------------------


def _compute_face_fluxes(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: MaterialPropsProtocol,
    config: ThicknessConfig,
) -> NDArray[np.float64]:
    """フェースフラックス Q_{i+1/2} (N+1,) [m²/s] を組み立てる。

    境界フェースは常に 0:
      face[0]  (r=0): 軸対称 → フラックスなし（式17a）
      face[-1] (r=R): h(R)=0 ピン留め → h³, h² が消滅（式17b）
    """
    sigma = props.compute_surface_tension(c)
    mu = props.compute_viscosity(c)

    Q_faces = np.zeros(grid.N_r + 1)
    if config.driving_force & DrivingForce.LAPLACE:
        Q_faces[1:-1] += _laplace_flux_interior_faces(h, sigma, mu, grid)
    if config.driving_force & DrivingForce.SOLUTOCAPILLARY:
        Q_faces[1:-1] += _solutocapillary_flux_interior_faces(
            h, c, mu, props.sigma_c, grid
        )
    return Q_faces


def _laplace_flux_interior_faces(
    h: NDArray[np.float64],
    sigma: NDArray[np.float64],
    mu: NDArray[np.float64],
    grid: GridResult,
) -> NDArray[np.float64]:
    """Laplace 圧フラックス（式11 第1項）の内部フェース値 (N-1,) [m²/s]。

    Q_lap_{i+1/2} = (σ/3µ)_{i+1/2} · ã_{i+1/2} · (κ_{i+1} - κ_i)/Δr
    ã = 2 h_i² h_{i+1}² / (h_i + h_{i+1})
      — positivity-preserving フェースモビリティ（§12, Diez & Kondic 2002）。
        隣接どちらかで h=0 ならフェースフラックスが消え、h ≥ 0 が保たれる。
    σ/(3µ) のフェース値は算術平均。κ の勾配は隣接セル差分なので
    ソートゥースモードにも減衰が働く。

    h の境界条件: 左 Neumann（軸対称）, 右 Dirichlet h(R)=0（式17）。
    """
    h_ext = extend_dirichlet_right(h, val=0.0)
    kappa = laplacian_cyl(h_ext, grid.r, grid.r_faces, grid.dr)  # [1/m]
    dkappa_faces = gradient_faces_interior(kappa, grid.dr)        # [1/m²]

    coeff_faces = mean_faces_interior(sigma / (3.0 * mu))  # [m/s]
    mob_faces = mobility_faces_pps(h)                      # [m³]
    return coeff_faces * mob_faces * dkappa_faces          # [m²/s]


def _solutocapillary_flux_interior_faces(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    mu: NDArray[np.float64],
    sigma_c: float,
    grid: GridResult,
) -> NDArray[np.float64]:
    """Solutocapillary フラックス（式11 第2項）の内部フェース値 (N-1,) [m²/s]。

    Q_sol_{i+1/2} = v_{i+1/2} · (h²)_{i+1/2}
    v_{i+1/2} = σ_c (c_{i+1} - c_i) / (2 µ_{i+1/2} Δr)  [1/s]

    移流される量 h² は QUICK で v の符号に応じて風上補間する
    （論文 Sec.III.C: QUICK は式12 の solutocapillary 項に適用）。
    h² のゴースト点は Neumann 拡張（右端は h(R)=0 でフラックス自体が
    境界フェースで 0 になるため補間誤差の影響は残らない）。
    """
    mu_faces = mean_faces_interior(mu)
    dc_faces = gradient_faces_interior(c, grid.dr)  # [1/m]
    v_faces = sigma_c * dc_faces / (2.0 * mu_faces)  # [1/s]

    h2_ext = extend_neumann(h_squared_pos(h))
    h2_faces = interp_face_quick_interior(h2_ext, v_faces)  # [m²]
    return v_faces * h2_faces  # [m²/s]


# ---------------------------------------------------------------------------
# プライベート: フェース値 → セル中心値
# ---------------------------------------------------------------------------


def _faces_to_cells(Q_faces: NDArray[np.float64]) -> NDArray[np.float64]:
    """フェースフラックス (N+1,) をセル中心値 (N,) に平均する。"""
    return 0.5 * (Q_faces[:-1] + Q_faces[1:])
