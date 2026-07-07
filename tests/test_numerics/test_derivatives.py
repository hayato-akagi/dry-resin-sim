"""微分演算子の精度・収束次数テスト。

diff1:            中央差分 O(Δr²) 収束を確認。
laplacian_cyl:    円筒ラプラシアン O(Δr²) 収束・解析解との一致を確認。
divergence_cyl_faces: 線形フラックスの発散が定数になることを確認。
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from modules.numerics.public import (
    GridResult,
    diff1,
    divergence_cyl_faces,
    extend_dirichlet_right,
    extend_neumann,
    laplacian_cyl,
    make_grid,
)


# ---------------------------------------------------------------------------
# ヘルパー: 解析解付きゴースト点拡張（テスト用、BCs に依存しない純粋精度測定）
# ---------------------------------------------------------------------------


def _extend_exact(
    f_interior: NDArray[np.float64],
    f_analytical: object,  # callable
    grid: GridResult,
) -> NDArray[np.float64]:
    """解析関数から正確なゴースト点を計算して拡張配列を構築する。"""
    ghost_left = float(f_analytical(-grid.dr / 2.0))
    ghost_right = float(f_analytical(grid.R + grid.dr / 2.0))
    return np.concatenate(([ghost_left], f_interior, [ghost_right]))


def _convergence_order(
    errors: NDArray[np.float64],
    n_values: NDArray[np.float64],
) -> float:
    """Richardson 外挿による収束次数を推定する。"""
    log_err = np.log(errors)
    log_n = np.log(n_values)
    order = -np.polyfit(log_n, log_err, 1)[0]
    return order


# ---------------------------------------------------------------------------
# diff1
# ---------------------------------------------------------------------------


class TestDiff1:
    def test_constant_function_zero_derivative(self) -> None:
        """定数関数の導数は 0。"""
        grid = make_grid(100, 1.0)
        f = np.ones(grid.N_r)
        f_ext = extend_neumann(f)
        result = diff1(f_ext, grid.dr)
        np.testing.assert_allclose(result, 0.0, atol=1e-14)

    def test_linear_function_exact(self) -> None:
        """f(r) = a*r + b の導数は a（中央差分で厳密）。"""
        a, b = 3.7, -1.2
        grid = make_grid(100, 1.0)
        f = a * grid.r + b
        f_ext = _extend_exact(f, lambda r: a * r + b, grid)
        result = diff1(f_ext, grid.dr)
        np.testing.assert_allclose(result, a, rtol=1e-12)

    def test_quadratic_second_order_convergence(self) -> None:
        """f(r) = sin(r) で収束次数が 2 以上であることを確認。"""
        R = np.pi / 2.0
        n_cells = [50, 100, 200, 400]
        errors = []
        for N in n_cells:
            grid = make_grid(N, R)
            f = np.sin(grid.r)
            f_ext = _extend_exact(f, np.sin, grid)
            numerical = diff1(f_ext, grid.dr)
            analytical = np.cos(grid.r)
            errors.append(np.max(np.abs(numerical - analytical)))

        order = _convergence_order(np.array(errors), np.array(n_cells))
        assert order >= 1.9, f"収束次数が低い: {order:.2f} < 2"

    def test_output_shape_matches_interior(self) -> None:
        grid = make_grid(80, 1.0)
        f = np.random.default_rng(0).random(grid.N_r)
        f_ext = extend_neumann(f)
        result = diff1(f_ext, grid.dr)
        assert result.shape == (grid.N_r,)


# ---------------------------------------------------------------------------
# laplacian_cyl
# ---------------------------------------------------------------------------


class TestLaplacianCyl:
    def test_r_squared_gives_four(self) -> None:
        """f(r) = r² → (1/r) d/dr(r * 2r) = 4（全点で厳密）。"""
        grid = make_grid(200, 1.0)
        f = grid.r ** 2
        f_ext = _extend_exact(f, lambda r: r ** 2, grid)
        result = laplacian_cyl(f_ext, grid.r, grid.r_faces, grid.dr)
        # FV 離散化は 2 次精度なので全点厳密ではないが、r²は特殊: 厳密に 4
        np.testing.assert_allclose(result, 4.0, rtol=1e-10)

    def test_constant_function_zero(self) -> None:
        """定数関数のラプラシアンは 0。"""
        grid = make_grid(100, 1.0)
        f = 5.0 * np.ones(grid.N_r)
        f_ext = extend_neumann(f)
        result = laplacian_cyl(f_ext, grid.r, grid.r_faces, grid.dr)
        np.testing.assert_allclose(result, 0.0, atol=1e-13)

    def test_second_order_convergence_with_r4(self) -> None:
        """f(r) = r⁴ → (1/r) d/dr(r * 4r³) = 16r² で収束次数 ≥ 2。"""
        R = 1.0
        n_cells = [50, 100, 200, 400]
        errors = []
        for N in n_cells:
            grid = make_grid(N, R)
            f = grid.r ** 4
            analytical_lap = 16.0 * grid.r ** 2
            f_ext = _extend_exact(f, lambda r: r ** 4, grid)
            numerical = laplacian_cyl(f_ext, grid.r, grid.r_faces, grid.dr)
            # 境界付近は精度低下するため中央 50% のみ評価
            mid = slice(N // 4, 3 * N // 4)
            errors.append(np.max(np.abs(numerical[mid] - analytical_lap[mid])))

        order = _convergence_order(np.array(errors), np.array(n_cells))
        assert order >= 1.9, f"収束次数が低い: {order:.2f} < 2"

    def test_axis_flux_is_zero(self) -> None:
        """r=0 のフェース（r_faces[0]=0）で左フラックス項が消えることを確認。

        f(r) = r² の場合、内部実装が r_faces[0]=0 を利用して r=0 特異点を回避する。
        """
        grid = make_grid(100, 1.0)
        f = grid.r ** 2
        f_ext = _extend_exact(f, lambda r: r ** 2, grid)
        result = laplacian_cyl(f_ext, grid.r, grid.r_faces, grid.dr)
        # r=0 最近傍セルでも 4 が返ること
        np.testing.assert_allclose(result[0], 4.0, rtol=1e-10)

    def test_output_shape_matches_interior(self) -> None:
        grid = make_grid(80, 1.0)
        f = np.random.default_rng(1).random(grid.N_r)
        f_ext = extend_neumann(f)
        result = laplacian_cyl(f_ext, grid.r, grid.r_faces, grid.dr)
        assert result.shape == (grid.N_r,)


# ---------------------------------------------------------------------------
# divergence_cyl_faces
# ---------------------------------------------------------------------------


class TestDivergenceCylFaces:
    def test_linear_flux_gives_constant_two(self) -> None:
        """Q(r) = r → (1/r) d/dr(r² ) = 2（全点で厳密）。"""
        grid = make_grid(200, 1.0)
        # フェースでの Q: Q_{face k} = r_faces[k]
        flux_faces = grid.r_faces.copy()  # Q(r) = r, flux at faces = r_face
        result = divergence_cyl_faces(flux_faces, grid.r, grid.r_faces, grid.dr)
        np.testing.assert_allclose(result, 2.0, rtol=1e-10)

    def test_zero_flux_gives_zero_divergence(self) -> None:
        """フラックスが全点 0 なら発散も 0。"""
        grid = make_grid(100, 1.0)
        flux_faces = np.zeros(grid.N_r + 1)
        result = divergence_cyl_faces(flux_faces, grid.r, grid.r_faces, grid.dr)
        np.testing.assert_allclose(result, 0.0, atol=1e-14)

    def test_left_boundary_flux_zero_contributes_nothing(self) -> None:
        """r_faces[0]=0 なので左境界フラックスがどんな値でも発散に寄与しない。"""
        grid = make_grid(50, 1.0)
        flux_faces = grid.r_faces.copy()
        result_ref = divergence_cyl_faces(flux_faces, grid.r, grid.r_faces, grid.dr)

        flux_modified = flux_faces.copy()
        flux_modified[0] = 1e10  # 左境界フラックスを巨大に変更
        result_mod = divergence_cyl_faces(
            flux_modified, grid.r, grid.r_faces, grid.dr
        )
        np.testing.assert_array_equal(result_ref, result_mod)

    def test_second_order_convergence(self) -> None:
        """Q(r)=sin(r)/r の発散で収束次数 ≥ 2 を確認。"""
        R = np.pi / 2.0
        n_cells = [50, 100, 200, 400]
        errors = []
        for N in n_cells:
            grid = make_grid(N, R)
            # Q(r) = sin(r)/r → (1/r) d/dr(r * sin(r)/r) = (1/r) d/dr(sin(r)) = cos(r)/r
            # ここでは Q_face = sin(r_face)/r_face を設定（r=0 は除く）
            flux_faces = np.where(
                grid.r_faces > 0,
                np.sin(grid.r_faces) / grid.r_faces,
                1.0,  # r=0 でのリミット値 = 1（lim sin(r)/r=1）
            )
            # 解析発散: (1/r) d/dr(sin(r)) = cos(r)/r
            analytical = np.cos(grid.r) / grid.r
            result = divergence_cyl_faces(flux_faces, grid.r, grid.r_faces, grid.dr)
            mid = slice(N // 4, 3 * N // 4)
            errors.append(np.max(np.abs(result[mid] - analytical[mid])))

        order = _convergence_order(np.array(errors), np.array(n_cells))
        assert order >= 1.9, f"収束次数が低い: {order:.2f} < 2"

    def test_output_shape_matches_interior(self) -> None:
        grid = make_grid(80, 1.0)
        flux_faces = np.random.default_rng(2).random(grid.N_r + 1)
        result = divergence_cyl_faces(flux_faces, grid.r, grid.r_faces, grid.dr)
        assert result.shape == (grid.N_r,)


# ---------------------------------------------------------------------------
# extend_neumann / extend_dirichlet_right（grid 関数）
# ---------------------------------------------------------------------------


class TestExtendFunctions:
    def test_extend_neumann_shape(self) -> None:
        f = np.ones(50)
        f_ext = extend_neumann(f)
        assert f_ext.shape == (52,)

    def test_extend_neumann_ghost_values(self) -> None:
        f = np.arange(10, dtype=float)
        f_ext = extend_neumann(f)
        assert f_ext[0] == f[0]   # 左ゴースト = f[0]
        assert f_ext[-1] == f[-1]  # 右ゴースト = f[-1]

    def test_extend_dirichlet_right_zero_bc(self) -> None:
        f = np.array([1.0, 2.0, 3.0])
        f_ext = extend_dirichlet_right(f, val=0.0)
        # 右ゴースト: 2*0 - f[-1] = -3
        assert f_ext[-1] == pytest.approx(-3.0)
        assert f_ext[0] == f[0]  # 左ゴースト = 対称

    def test_extend_dirichlet_face_interpolates_to_val(self) -> None:
        """(f[-1] + ghost) / 2 = val が成立することを確認。"""
        f = np.array([1.0, 2.0, 5.0])
        val = 3.0
        f_ext = extend_dirichlet_right(f, val=val)
        face_value = (f_ext[-2] + f_ext[-1]) / 2.0
        assert face_value == pytest.approx(val)
