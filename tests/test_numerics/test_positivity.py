"""Positivity-preserving スキームのユニットテスト（§12, Diez & Kondic 2002）。"""

import numpy as np
import pytest

from modules.numerics.public import h_squared_pos, mobility_faces_pps


class TestMobilityFacesPPS:
    def test_uniform_h_reduces_to_h_cubed(self) -> None:
        """一様膜では ã(h,h) = 2h⁴/(2h) = h³ に厳密一致（整合性）。"""
        h = np.full(10, 35.7e-6)
        result = mobility_faces_pps(h)
        np.testing.assert_allclose(result, 35.7e-6 ** 3, rtol=1e-12)

    def test_exact_value_two_cells(self) -> None:
        """ã(1,2) = 2·1²·2²/(1+2) = 8/3。"""
        h = np.array([1.0, 2.0])
        result = mobility_faces_pps(h)
        np.testing.assert_allclose(result, [8.0 / 3.0], rtol=1e-12)

    def test_zero_neighbor_kills_face_mobility(self) -> None:
        """隣接どちらかが h=0 ならフェースモビリティは 0（正値性保証の核心）。"""
        h = np.array([1.0, 0.0, 2.0])
        result = mobility_faces_pps(h)
        np.testing.assert_allclose(result, 0.0, atol=1e-30)

    def test_negative_h_clipped_to_zero(self) -> None:
        """h < 0 はクリップされ、隣接フェースのモビリティが 0 になる。"""
        h = np.array([1.0, -0.5, 2.0, -1.0])
        result = mobility_faces_pps(h)
        np.testing.assert_allclose(result, 0.0, atol=1e-30)

    def test_all_zero_input_gives_zero(self) -> None:
        """h 全ゼロでもゼロ除算せず ã = 0。"""
        h = np.zeros(5)
        result = mobility_faces_pps(h)
        np.testing.assert_allclose(result, 0.0, atol=1e-30)

    def test_symmetric_in_neighbors(self) -> None:
        """ã(a,b) = ã(b,a)（フェース値は隣接順序に依存しない）。"""
        h = np.array([1.0, 3.0])
        h_rev = h[::-1].copy()
        np.testing.assert_allclose(
            mobility_faces_pps(h), mobility_faces_pps(h_rev), rtol=1e-12
        )

    def test_always_non_negative(self) -> None:
        rng = np.random.default_rng(42)
        h = rng.uniform(-5.0, 5.0, 500)
        result = mobility_faces_pps(h)
        assert np.all(result >= 0.0)

    def test_output_shape_is_interior_faces(self) -> None:
        """入力 (N,) に対し内部フェース (N-1,) を返す。"""
        h = np.linspace(0.0, 1.0, 77)
        result = mobility_faces_pps(h)
        assert result.shape == (76,)


class TestHSquaredPos:
    def test_negative_h_becomes_zero(self) -> None:
        """h < 0 のセルは max(h,0)² = 0 になる。"""
        h = np.array([-3.0, -0.001])
        result = h_squared_pos(h)
        np.testing.assert_allclose(result, 0.0, atol=1e-30)

    def test_positive_h_is_squared(self) -> None:
        """h > 0 のセルは h² のまま。"""
        h = np.array([0.5, 1.0, 4.0])
        result = h_squared_pos(h)
        np.testing.assert_allclose(result, h ** 2, rtol=1e-12)

    def test_mixed_array(self) -> None:
        h = np.array([-1.0, 0.0, 2.0, -0.5, 3.0])
        result = h_squared_pos(h)
        expected = np.array([0.0, 0.0, 4.0, 0.0, 9.0])
        np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_always_non_negative(self) -> None:
        rng = np.random.default_rng(7)
        h = rng.uniform(-5.0, 5.0, 500)
        result = h_squared_pos(h)
        assert np.all(result >= 0.0)

    def test_output_shape_matches_input(self) -> None:
        h = np.linspace(-2.0, 2.0, 100)
        result = h_squared_pos(h)
        assert result.shape == h.shape


class TestQuickInterior:
    """QUICK スキームの基本精度テスト。"""

    def test_import_and_callable(self) -> None:
        from modules.numerics.public import interp_face_quick_interior
        assert callable(interp_face_quick_interior)

    def test_linear_function_exact(self) -> None:
        """線形関数 f(r) = a*r + b は QUICK で厳密に補間される。"""
        from modules.numerics.public import interp_face_quick_interior, make_grid

        grid = make_grid(20, 1.0)
        a, b = 2.0, 1.0
        f = a * grid.r + b
        # ゴースト点: 両端 Neumann
        ghost_left = a * (-grid.dr / 2.0) + b
        ghost_right = a * (grid.R + grid.dr / 2.0) + b
        f_ext = np.concatenate(([ghost_left], f, [ghost_right]))

        # 内部フェース i+1/2: 解析値 = a*(r[i] + dr/2) + b
        face_analytical = a * (grid.r[:-1] + grid.dr / 2.0) + b
        u_faces = np.ones(grid.N_r - 1)  # 全て正（左→右）

        result = interp_face_quick_interior(f_ext, u_faces)
        np.testing.assert_allclose(result, face_analytical, rtol=1e-12)

    def test_output_shape(self) -> None:
        from modules.numerics.public import interp_face_quick_interior, make_grid

        grid = make_grid(30, 1.0)
        f = np.ones(grid.N_r)
        f_ext = np.concatenate(([f[0]], f, [f[-1]]))
        u = np.ones(grid.N_r - 1)
        result = interp_face_quick_interior(f_ext, u)
        assert result.shape == (grid.N_r - 1,)

    def test_direction_dependence(self) -> None:
        """流れ方向が変わると面値が変わる（上流バイアス確認）。"""
        from modules.numerics.public import interp_face_quick_interior, make_grid

        grid = make_grid(10, 1.0)
        f = grid.r ** 3  # 非線形関数で差異が出る
        f_ext = np.concatenate(([(-grid.dr / 2.0) ** 3], f, [(grid.R + grid.dr / 2.0) ** 3]))
        u_pos = np.ones(grid.N_r - 1)
        u_neg = -np.ones(grid.N_r - 1)
        result_pos = interp_face_quick_interior(f_ext, u_pos)
        result_neg = interp_face_quick_interior(f_ext, u_neg)
        # 非線形関数では両方向で面値が異なる（上流バイアス）
        assert not np.allclose(result_pos, result_neg)
