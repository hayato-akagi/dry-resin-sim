"""BiCGStab + ILU 前処理の線形ソルバ ラッパ（§12, BiCGStab + ILU 前処理）。

収束失敗時は直接法 spsolve にフォールバックする。
"""

import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, bicgstab, spilu, spsolve

__all__ = ["solve_linear"]


def solve_linear(
    A: sp.csr_matrix,
    b: NDArray[np.float64],
    rtol: float = 1e-10,
) -> NDArray[np.float64]:
    """疎連立一次方程式 A x = b を BiCGStab + ILU 前処理で解く。

    行スケーリング（D A x = D b）を適用してから ILU を構築する。
    これにより保存形 NK の G_s ブロック（O(h) スケール）と
    Laplace ブロック（O(1/Δr²) スケール）の極端なスケール差を緩和する。
    ILU 構築失敗時は spsolve（直接法）にフォールバックする。
    """
    A_sc, b_sc, _ = _row_scale(A, b)
    try:
        M = _build_ilu_preconditioner(A_sc)
        x, info = bicgstab(A_sc, b_sc, M=M, rtol=rtol)
        if info == 0:
            return np.asarray(x, dtype=np.float64)
    except (RuntimeError, ValueError):
        pass
    return np.asarray(spsolve(A_sc, b_sc), dtype=np.float64)


# ---------------------------------------------------------------------------
# プライベート
# ---------------------------------------------------------------------------


def _row_scale(
    A: sp.csr_matrix,
    b: NDArray[np.float64],
) -> tuple[sp.csr_matrix, NDArray[np.float64], NDArray[np.float64]]:
    """行スケーリング D A x = D b を計算する。

    各行を無限大ノルム（最大絶対値）の逆数でスケールする。
    これにより全行の最大要素が 1 になり、極端なスケール差に起因する
    ILU 失敗（保存形 NK の G_s/G_h スケール比 ~10^7 など）を回避する。
    x は変わらないので solve_linear の戻り値には影響しない。

    Returns:
        (A_scaled, b_scaled, row_scales): row_scales[i] = 1 / max|A_ij|
    """
    # 各行の最大絶対値 (CSR の indptr + reduceat で O(nnz))
    A_csr = A.tocsr()
    abs_data = np.abs(A_csr.data)
    nonempty = np.diff(A_csr.indptr) > 0
    row_norms = np.zeros(A_csr.shape[0], dtype=np.float64)
    if abs_data.size > 0:
        starts = A_csr.indptr[:-1][nonempty]
        row_norms[nonempty] = np.maximum.reduceat(abs_data, starts)
    row_scales = np.where(row_norms > 0.0, 1.0 / row_norms, 1.0)
    D = sp.diags(row_scales, format="csr")
    return (D @ A).tocsr(), D @ b, row_scales


def _build_ilu_preconditioner(A: sp.csr_matrix) -> LinearOperator:
    """不完全 LU 分解を用いた前処理演算子を構築する。"""
    ilu = spilu(A.tocsc(), fill_factor=2)
    return LinearOperator(A.shape, dtype=np.float64, matvec=ilu.solve)
