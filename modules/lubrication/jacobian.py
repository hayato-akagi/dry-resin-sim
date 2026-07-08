"""Laplace 圧の線形演算子行列と NK ヤコビアン構築。

セミ陰解法（§15.1）用:
  Laplace 圧のフェース係数 α_f = (σ/3µ)_f · ã_f を時刻 n で固定した線形演算子
      L h = -div_cyl( α_f · ∂κ/∂r |_faces ),  κ = (1/r)∂/∂r(r ∂h/∂r)
  をフェースベース離散化の疎行列合成 L = -Dv · diag(α_f) · Gf · K で構築する。
  ã = 2h_i²h_{i+1}²/(h_i+h_{i+1}) は positivity-preserving モビリティ
  （§12, Diez & Kondic 2002）。thickness/solver.py のフラックス離散化と同一。
  （セル中心フラックスのフェース平均はソートゥースモードを素通しするため禁止。
    thickness/solver.py のモジュール docstring 参照。）

完全陰解法（§12, Diez & Kondic 2002）用:
  NK 残差 G = u - u^n - (dt/2)(F^n + F(u)) の 2N×2N ヤコビアン J = ∂G/∂u
  を列ごとの数値差分で構築する。
"""

import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sp

from modules.numerics.public import GridResult
from modules.thickness.public import ThicknessConfig, compute_thickness_rhs
from modules.concentration.public import ConcentrationConfig, compute_concentration_rhs

from .protocols import LubricationMaterialPropsProtocol

__all__ = [
    "build_laplace_matrix",
    "eval_f",
    "compute_nk_residual",
    "build_nk_jacobian",
]

# 数値ヤコビアン有限差分幅 [m or -]（各変数の典型値と比べて 0.1% 程度）
_NK_FD_EPS: float = 1.0e-7


# ---------------------------------------------------------------------------
# セミ陰解法用: Laplace 行列
# ---------------------------------------------------------------------------


def build_laplace_matrix(
    alpha_faces: NDArray[np.float64],
    grid: GridResult,
) -> sp.csr_matrix:
    """Laplace 圧演算子 L の疎行列（ペンタ対角）を解析的に構築する。

    alpha_faces: フェース係数 (N+1,) [m⁴/s]（時刻 n で固定）
      α_f = (σ/3µ)_f · ã_f,  ã = 2h_i²h_{i+1}²/(h_i+h_{i+1})
      （positivity-preserving モビリティ, §12。境界フェース [0],[N] は 0 =
        フラックスなし, 式17。implicit._compute_alpha_faces が構築する。）

    L = -Dv · diag(α_f) · Gf · K   （式11 第1項 + 式12 の発散）
      K:  h → κ（円筒ラプラシアン, 境界条件込み）        (N×N)
      Gf: κ → 内部フェース勾配 (κ_{i+1}-κ_i)/Δr          (N+1×N, 境界フェース 0)
      Dv: フェースフラックス → 円筒発散 (1/r)∂(rQ)/∂r    (N×N+1)
    """
    K = _build_kappa_matrix(grid)
    Gf = _build_face_gradient_matrix(grid)
    Dv = _build_divergence_matrix(grid)
    return (-Dv @ sp.diags(alpha_faces) @ Gf @ K).tocsr()


# ---------------------------------------------------------------------------
# 完全陰解法用: F 評価・NK 残差・2N×2N ヤコビアン
# ---------------------------------------------------------------------------


def eval_f(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
    thickness_config: ThicknessConfig,
    conc_config: ConcentrationConfig,
    dt: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """RHS の (F_h, F_s) を評価する（保存形, F_s = d(ch)/dt）。

    式(12): F_h = -(1/r)∂(rQ)/∂r - E_eff        [m/s]
    保存形: F_s = c · F_h_no_E + h · (adv + diff)  [m/s]
      F_h_no_E = -(1/r)∂(rQ)/∂r（蒸発なし）
      Ec/h ソース項を持ち込まないことで h→0 近傍の特異性を回避する。
    蒸発制限（§12）: E_eff = min(E, (1-c) max(h,0) / dt)
    """
    th = compute_thickness_rhs(h, c, grid, props, thickness_config)
    E_eff = np.minimum(th.evaporation, (1.0 - c) * np.maximum(h, 0.0) / dt)
    F_h = th.dh_dt + th.evaporation - E_eff  # = -(div Q) - E_eff

    F_h_no_E = th.dh_dt + th.evaporation  # = -(1/r)∂(rQ)/∂r [蒸発なし]
    con = compute_concentration_rhs(c, h, th.flux, grid, props, conc_config)
    F_s = c * F_h_no_E + h * (con.advection + con.diffusion)  # 式(15) 保存形
    return F_h, F_s


def compute_nk_residual(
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
) -> NDArray[np.float64]:
    """NK 残差 G = [G_h, G_s] を計算する [2N]（保存形 CN）。

    G_h = h^k - h^n - (dt/2)(F_h^n + F_h^k)              [m]
    G_s = c^k h^k - c^n h^n - (dt/2)(F_s^n + F_s^k)      [m]
    """
    F_h_k, F_s_k = eval_f(h_k, c_k, grid, props, thickness_config, conc_config, dt)
    G_h = h_k - h_n - (dt / 2.0) * (F_h_n + F_h_k)
    G_s = c_k * h_k - c_n * h_n - (dt / 2.0) * (F_s_n + F_s_k)
    return np.concatenate([G_h, G_s])


def build_nk_jacobian(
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
) -> sp.csr_matrix:
    """J = ∂G/∂u の 2N×2N 疎行列を列ごとの数値差分で構築する。

    J = ∂G/∂[h,c]（CN 完全陰解法, §12, Diez & Kondic 2002）
    u = [h^{n+1}, c^{n+1}] の 2N 成分を順次摂動して各列を計算する。
    """
    N = grid.N_r
    args = (h_n, c_n, F_h_n, F_s_n, grid, props, thickness_config, conc_config, dt)
    G0 = compute_nk_residual(h_k, c_k, *args)

    data: list[float] = []
    rows: list[int] = []
    cols: list[int] = []

    for j in range(2 * N):
        col = _nk_fd_column(j, h_k, c_k, G0, N, *args)
        _append_nk_nonzero(col, j, data, rows, cols)

    return sp.csr_matrix((data, (rows, cols)), shape=(2 * N, 2 * N))


# ---------------------------------------------------------------------------
# プライベート: フェースベース Laplace 演算子の構成行列
# ---------------------------------------------------------------------------


def _build_kappa_matrix(grid: GridResult) -> sp.csr_matrix:
    """h → κ = (1/r)∂/∂r(r ∂h/∂r) の三重対角行列 (N×N) を返す。

    κ_i = [r_{i+1/2}(h_{i+1}-h_i) - r_{i-1/2}(h_i-h_{i-1})] / (r_i Δr²)

    境界条件（式17）をゴースト点消去で行に織り込む:
      左 (i=0):   Neumann ∂h/∂r=0 → h_{-1} = h_0
      右 (i=N-1): Dirichlet h(R)=0 → h_N = -h_{N-1}
    """
    N, dr = grid.N_r, grid.dr
    r, rf = grid.r, grid.r_faces

    main = -(rf[1:] + rf[:-1]) / (r * dr**2)
    lower = rf[1:-1] / (r[1:] * dr**2)
    upper = rf[1:-1] / (r[:-1] * dr**2)
    main = main.copy()
    main[0] += rf[0] / (r[0] * dr**2)     # 左ゴースト h_{-1}=h_0
    main[-1] -= rf[-1] / (r[-1] * dr**2)  # 右ゴースト h_N=-h_{N-1}
    return sp.diags([lower, main, upper], [-1, 0, 1], format="csr")


def _build_face_gradient_matrix(grid: GridResult) -> sp.csr_matrix:
    """κ → フェース勾配 (κ_{i+1}-κ_i)/Δr の疎行列 (N+1×N) を返す。

    境界フェース（行 0 と N）は 0 行（フラックスなし, 式17）。
    """
    N, dr = grid.N_r, grid.dr
    rows = np.repeat(np.arange(1, N), 2)
    cols = np.empty(2 * (N - 1), dtype=np.int64)
    cols[0::2] = np.arange(N - 1)
    cols[1::2] = np.arange(1, N)
    vals = np.tile([-1.0 / dr, 1.0 / dr], N - 1)
    return sp.csr_matrix((vals, (rows, cols)), shape=(N + 1, N))


def _build_divergence_matrix(grid: GridResult) -> sp.csr_matrix:
    """フェースフラックス → 円筒発散 (1/r)∂(rQ)/∂r の疎行列 (N×N+1) を返す。

    div_i = (r_{i+1/2} Q_{i+1/2} - r_{i-1/2} Q_{i-1/2}) / (r_i Δr)
    """
    N, dr = grid.N_r, grid.dr
    r, rf = grid.r, grid.r_faces
    rows = np.repeat(np.arange(N), 2)
    cols = np.empty(2 * N, dtype=np.int64)
    cols[0::2] = np.arange(N)
    cols[1::2] = np.arange(1, N + 1)
    vals = np.empty(2 * N)
    vals[0::2] = -rf[:-1] / (r * dr)
    vals[1::2] = rf[1:] / (r * dr)
    return sp.csr_matrix((vals, (rows, cols)), shape=(N, N + 1))


# ---------------------------------------------------------------------------
# プライベート: NK 数値差分
# ---------------------------------------------------------------------------


def _nk_fd_column(
    j: int,
    h_k: NDArray[np.float64],
    c_k: NDArray[np.float64],
    G0: NDArray[np.float64],
    N: int,
    h_n: NDArray[np.float64],
    c_n: NDArray[np.float64],
    F_h_n: NDArray[np.float64],
    F_s_n: NDArray[np.float64],
    grid: GridResult,
    props: LubricationMaterialPropsProtocol,
    thickness_config: ThicknessConfig,
    conc_config: ConcentrationConfig,
    dt: float,
) -> NDArray[np.float64]:
    """G の j 列 ∂G/∂u_j を順方向差分で計算する。"""
    h_p = h_k.copy()
    c_p = c_k.copy()
    if j < N:
        h_p[j] += _NK_FD_EPS
    else:
        c_p[j - N] += _NK_FD_EPS
    G_p = compute_nk_residual(h_p, c_p, h_n, c_n, F_h_n, F_s_n, grid, props, thickness_config, conc_config, dt)
    return (G_p - G0) / _NK_FD_EPS


def _append_nk_nonzero(
    col: NDArray[np.float64],
    j: int,
    data: list[float],
    rows: list[int],
    cols: list[int],
    tol: float = 1e-14,
) -> None:
    """abs(v) > tol の要素のみ COO 形式に追加する。"""
    for i, v in enumerate(col):
        if abs(v) > tol:
            data.append(float(v))
            rows.append(i)
            cols.append(j)
