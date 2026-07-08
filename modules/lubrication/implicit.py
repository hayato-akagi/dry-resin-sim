"""セミ陰解法と完全陰解法（CN + Newton-Kantorovich）の1タイムステップ実装。

セミ陰解法（semi_implicit, §15.1）:
  Laplace 係数 α^n を時刻 n で固定した線形 CN、solutocapillary と蒸発は陽解法。
  濃度: 陽解法 Euler。

完全陰解法（full_implicit, §12, Diez & Kondic 2002）:
  h と c を同時に CN で扱う非線形系 G(u^{n+1}) = 0 を
  Newton-Kantorovich 法で反復求解する。

蒸発制限（両モード共通, §12）: E_eff = min(E, (1-c) max(h,0) / dt)
"""

import warnings

import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sp

from modules import DrivingForce
from modules.numerics.public import GridResult, mean_faces_interior, mobility_faces_pps
from modules.thickness.public import ThicknessConfig, compute_flux, compute_thickness_rhs
from modules.concentration.public import ConcentrationConfig, compute_concentration_rhs

from .jacobian import (
    build_laplace_matrix,
    build_nk_jacobian,
    compute_nk_residual,
    eval_f,
)
from .linsolve import solve_linear
from .protocols import LubricationMaterialPropsProtocol

__all__ = ["semi_implicit_step", "full_implicit_step"]

_NK_MAX_ITER: int = 20
_NK_TOL: float = 1.0e-8


# ===========================================================================
# 完全陰解法: Newton-Kantorovich + Crank-Nicolson
# ===========================================================================


def full_implicit_step(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
    thickness_config: ThicknessConfig,
    conc_config: ConcentrationConfig,
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """1 タイムステップの完全陰解法（Newton-Kantorovich + Crank-Nicolson）。

    保存形 CN:
      G_h = h^{n+1} - h^n - (dt/2)(F_h^n + F_h^{n+1}) = 0
      G_s = c^{n+1}h^{n+1} - c^n h^n - (dt/2)(F_s^n + F_s^{n+1}) = 0
    を NK 反復で解く。F_s = c·F_h_no_E + h·(adv+diff) （Ec/h なし）。
    """
    F_h_n, F_s_n = eval_f(h, c, grid, props, thickness_config, conc_config, dt)
    h_new, c_new = _run_nk_iterations(
        h, c, h, c, F_h_n, F_s_n, grid, props, thickness_config, conc_config, dt
    )
    return h_new, np.clip(c_new, 0.0, 1.0)


def _run_nk_iterations(
    h_k: NDArray[np.float64],
    c_k: NDArray[np.float64],
    h_n: NDArray[np.float64],
    c_n: NDArray[np.float64],
    F_h_n: NDArray[np.float64],
    F_s_n: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
    thickness_config: ThicknessConfig,
    conc_config: ConcentrationConfig,
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """収束または最大反復数まで NK 反復ループを実行する。

    収束判定: ||G|| ≤ _NK_TOL · ref_norm
    G = [G_h (m), G_s (m)] は両成分ともメートル単位（保存形）。
    ref_norm = ||(h^n, c^n h^n)|| で正規化する。
    """
    N = grid.N_r
    ref_norm = np.linalg.norm(np.concatenate([h_n, c_n * h_n])) + 1e-30
    args = (h_n, c_n, F_h_n, F_s_n, grid, props, thickness_config, conc_config, dt)

    G = np.empty(2 * N)
    for _ in range(_NK_MAX_ITER):
        G = compute_nk_residual(h_k, c_k, *args)
        if np.linalg.norm(G) <= _NK_TOL * ref_norm:
            return h_k, c_k
        J = build_nk_jacobian(h_k, c_k, *args)
        h_k, c_k = _apply_nk_update(h_k, c_k, G, J, N)

    warnings.warn(
        f"NK 法が {_NK_MAX_ITER} 回の反復で収束しませんでした。"
        f"残差ノルム比: {np.linalg.norm(G) / ref_norm:.2e}",
        RuntimeWarning,
        stacklevel=4,
    )
    return h_k, c_k


_H_FLOOR_NK: float = 1.0e-9  # NK 反復中の h 下限 [m]（h→0 での Jacobian 特異化を防ぐ）


def _apply_nk_update(
    h_k: NDArray[np.float64],
    c_k: NDArray[np.float64],
    G: NDArray[np.float64],
    J: sp.csr_matrix,
    N: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """J δu = -G を解いて u^{k+1} = u^k + δu を返す。

    h は _H_FLOOR_NK 以上（h→0 で Jacobian 特異化を防ぐ）、
    c は [-0.1, 1.1] にクリップ（exp overflow 防止。最終クリップは full_implicit_step で実施）。
    """
    delta_u = solve_linear(J, -G)
    h_new = np.maximum(h_k + delta_u[:N], _H_FLOOR_NK)
    c_new = np.clip(c_k + delta_u[N:], -0.1, 1.1)
    return h_new, c_new


# ===========================================================================
# セミ陰解法: CN（Laplace のみ陰） + 陽解法 Euler（c）
# ===========================================================================


def semi_implicit_step(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
    thickness_config: ThicknessConfig,
    conc_config: ConcentrationConfig,
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """1 タイムステップの半陰解法を実行する（§15.1）。

    手順:
      1. フェース係数 α_f^n = (σ/3µ)_f · ã_f を計算して Laplace 行列 L を構築
         （ã: positivity-preserving モビリティ, §12）
      2. CN で h^{n+1} を解く
      3. 保存形で c^{n+1} を更新（h^n と h^{n+1} の両方を使用）
    """
    alpha_faces = _compute_alpha_faces(h, c, grid, props)
    L = build_laplace_matrix(alpha_faces, grid)

    h_new = _advance_thickness(h, c, grid, props, thickness_config, L, dt)
    c_new = _advance_concentration(h, c, h_new, grid, props, thickness_config, conc_config, dt)
    return h_new, c_new


# ---------------------------------------------------------------------------
# プライベート: 膜厚更新（セミ陰解法）
# ---------------------------------------------------------------------------


def _compute_alpha_faces(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
) -> NDArray[np.float64]:
    """CN 固定フェース係数 α_f^n = (σ/3µ)_f · ã_f  (N+1,) [m⁴/s]。

    ã = 2h_i²h_{i+1}²/(h_i+h_{i+1}) — positivity-preserving モビリティ
    （§12, Diez & Kondic 2002）。thickness/solver.py のフラックス離散化と同一。
    境界フェース [0], [N] は 0（フラックスなし, 式17）。
    """
    sigma = props.compute_surface_tension(c)
    mu = props.compute_viscosity(c)
    alpha_faces = np.zeros(grid.N_r + 1)
    alpha_faces[1:-1] = mean_faces_interior(sigma / (3.0 * mu)) * mobility_faces_pps(h)
    return alpha_faces


def _advance_thickness(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
    thickness_config: ThicknessConfig,
    L: sp.csr_matrix,
    dt: float,
) -> NDArray[np.float64]:
    """膜厚を 1 ステップ進める。

    CN: (I - dt/2 L) h^{n+1} = h^n + dt/2 L h^n + dt * rhs_explicit^n
    rhs_explicit = -div(Q_sol) - E_eff  （Laplace 以外の項）
    """
    rhs_explicit = _compute_explicit_rhs_h(h, c, grid, props, thickness_config, dt)

    b = h + (dt / 2.0) * (L @ h) + dt * rhs_explicit
    A = sp.eye(grid.N_r, format="csr") - (dt / 2.0) * L
    return solve_linear(A, b)


def _compute_explicit_rhs_h(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
    thickness_config: ThicknessConfig,
    dt: float,
) -> NDArray[np.float64]:
    """Laplace 以外の ∂h/∂t 寄与（solutocapillary + 蒸発制限済み）を返す [m/s]。"""
    sol_driving = DrivingForce(int(thickness_config.driving_force) & int(DrivingForce.SOLUTOCAPILLARY))
    explicit_config = ThicknessConfig(driving_force=sol_driving)
    result = compute_thickness_rhs(h, c, grid, props, explicit_config)

    # 蒸発制限: E_eff = min(E, (1-c)*h/dt)  —  式(12) §12
    E_eff = _clip_evaporation(result.evaporation, c, h, dt)

    # result.dh_dt = -div(Q_sol) - E  →  -div(Q_sol) - E_eff
    return result.dh_dt + result.evaporation - E_eff


def _clip_evaporation(
    E: NDArray[np.float64],
    c: NDArray[np.float64],
    h: NDArray[np.float64],
    dt: float,
) -> NDArray[np.float64]:
    """蒸発制限: E_eff = min(E, (1-c) h / dt)  [m/s]。§12。"""
    E_max = (1.0 - c) * np.maximum(h, 0.0) / dt
    return np.minimum(E, E_max)


# ---------------------------------------------------------------------------
# プライベート: 濃度更新（セミ陰解法）
# ---------------------------------------------------------------------------


def _advance_concentration(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    h_new: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
    thickness_config: ThicknessConfig,
    conc_config: ConcentrationConfig,
    dt: float,
) -> NDArray[np.float64]:
    """濃度を保存形で 1 ステップ進め、[0, 1] にクリップする。

    保存形の恒等式（§8 式15 から導出）:
        ∂(ch)/∂t = -(1/r)∂(rcQ)/∂r + (1/r)∂/∂r(Drh ∂c/∂r)
                 = c · F_h_no_E + h · (adv + diff)
    ここで F_h_no_E = -(1/r)∂(rQ)/∂r（蒸発なし）

    Ec/h ソース項を陽的に計算しない。蒸発による c 増加は、
    h^{n+1} < h^n（分母が小さくなること）で自然に表現される。
    これにより h→0 近傍でのソース項発散と急峻な dc/dr 形成を回避する。
    """
    rhs_h = compute_thickness_rhs(h, c, grid, props, thickness_config)
    F_h_no_E = rhs_h.dh_dt + rhs_h.evaporation  # = -(1/r)∂(rQ)/∂r  [m/s]

    result = compute_concentration_rhs(c, h, rhs_h.flux, grid, props, conc_config)

    ds_dt = c * F_h_no_E + h * (result.advection + result.diffusion)  # [m/s]
    s_new = c * h + dt * ds_dt  # s = ch [m]

    h_safe = np.maximum(h_new, conc_config.h_floor)
    return np.clip(s_new / h_safe, 0.0, 1.0)
