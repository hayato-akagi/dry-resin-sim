"""concentration モジュール ∂c/∂t の各項ユニットテスト。

ConcentrationMaterialPropsProtocol を実装した 2 種類のアダプタを使い分ける:
  - _DefaultMaterialProps: Table I 定数を使った実装（物理挙動テスト）
  - _ConstantMaterialProps: 定数 D・定数 E を使う軽量モック（解析解テスト）
"""

from dataclasses import dataclass, field

import numpy as np
import pytest
from numpy.typing import NDArray

from modules.material_properties.public import (
    PhysicalConstants,
    compute_diffusivity,
    compute_evaporation,
    get_default_constants,
)
from modules.numerics.public import GridResult, make_grid
from modules.concentration.public import (
    ConcentrationConfig,
    ConcentrationMaterialPropsProtocol,
    ConcentrationRHSResult,
    compute_concentration_rhs,
)


# ---------------------------------------------------------------------------
# テスト用アダプタ
# ---------------------------------------------------------------------------


@dataclass
class _DefaultMaterialProps:
    """Table I 定数を ConcentrationMaterialPropsProtocol にラップするアダプタ。"""

    _props: PhysicalConstants

    def compute_diffusivity(
        self, c: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return compute_diffusivity(c, self._props)

    def compute_evaporation(
        self, c: NDArray[np.float64], r: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return compute_evaporation(c, r, self._props)


@dataclass
class _ConstantMaterialProps:
    """定数 D・定数 E を返す軽量モック（解析解検証用）。"""

    D_val: float = 9.8e-11   # 拡散係数 [m²/s]
    E_val: float = 0.0        # 蒸発速度 [m/s]（デフォルトは蒸発なし）

    def compute_diffusivity(
        self, c: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.full_like(c, self.D_val)

    def compute_evaporation(
        self, c: NDArray[np.float64], r: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.full_like(c, self.E_val)


# ---------------------------------------------------------------------------
# フィクスチャ
# ---------------------------------------------------------------------------


@pytest.fixture
def grid() -> GridResult:
    props = get_default_constants()
    return make_grid(200, props.R)


@pytest.fixture
def real_props() -> _DefaultMaterialProps:
    return _DefaultMaterialProps(_props=get_default_constants())


@pytest.fixture
def const_props() -> _ConstantMaterialProps:
    return _ConstantMaterialProps(D_val=9.8e-11, E_val=0.0)


@pytest.fixture
def config() -> ConcentrationConfig:
    return ConcentrationConfig()


# ---------------------------------------------------------------------------
# 出力の形状・型
# ---------------------------------------------------------------------------


class TestOutputShape:
    def test_result_is_concentration_rhs_result(
        self,
        grid: GridResult,
        real_props: _DefaultMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, real_props, config)
        assert isinstance(result, ConcentrationRHSResult)

    def test_all_fields_have_grid_shape(
        self,
        grid: GridResult,
        real_props: _DefaultMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, real_props, config)
        for arr in (result.dc_dt, result.advection, result.diffusion, result.source):
            assert arr.shape == (grid.N_r,)

    def test_dc_dt_equals_sum_of_terms(
        self,
        grid: GridResult,
        real_props: _DefaultMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """dc_dt = advection + diffusion + source の線形性を確認。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = 0.5 + 0.05 * (grid.r / grid.R)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, real_props, config)
        expected = result.advection + result.diffusion + result.source
        np.testing.assert_allclose(result.dc_dt, expected, rtol=1e-14)


# ---------------------------------------------------------------------------
# 対流項のテスト
# ---------------------------------------------------------------------------


class TestAdvectionTerm:
    def test_zero_flow_gives_zero_advection(
        self,
        grid: GridResult,
        const_props: _ConstantMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """Q = 0 のとき対流項はゼロ。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = 0.5 + 0.1 * (grid.r / grid.R)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, const_props, config)
        np.testing.assert_allclose(result.advection, 0.0, atol=1e-30)

    def test_uniform_c_gives_zero_advection(
        self,
        grid: GridResult,
        const_props: _ConstantMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """c が一様なら ∂c/∂r = 0 なので対流項はゼロ。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = np.ones(grid.N_r) * 1e-9  # 非ゼロ流れ
        result = compute_concentration_rhs(c, h, Q, grid, const_props, config)
        np.testing.assert_allclose(result.advection, 0.0, atol=1e-20)

    def test_outward_flow_with_positive_gradient_gives_negative_advection(
        self,
        grid: GridResult,
        const_props: _ConstantMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """Q > 0（外向き）かつ dc/dr > 0 なら対流項は負（c を減少させる）。

        -(Q/h) dc/dr < 0 when Q > 0, dc/dr > 0.
        """
        h = np.full(grid.N_r, 35.7e-6)
        c = 0.5 + 0.1 * (grid.r / grid.R)  # dc/dr > 0
        Q = np.full(grid.N_r, 1e-9)          # Q > 0（外向き）
        result = compute_concentration_rhs(c, h, Q, grid, const_props, config)
        # 境界を除く内部全点で対流項 < 0
        assert np.all(result.advection[1:-1] < 0.0)

    def test_inward_flow_with_positive_gradient_gives_positive_advection(
        self,
        grid: GridResult,
        const_props: _ConstantMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """Q < 0（内向き）かつ dc/dr > 0 なら対流項は正（c を増加させる）。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = 0.5 + 0.1 * (grid.r / grid.R)
        Q = np.full(grid.N_r, -1e-9)  # Q < 0（内向き）
        result = compute_concentration_rhs(c, h, Q, grid, const_props, config)
        assert np.all(result.advection[1:-1] > 0.0)


# ---------------------------------------------------------------------------
# 拡散項のテスト
# ---------------------------------------------------------------------------


class TestDiffusionTerm:
    def test_uniform_c_gives_zero_diffusion(
        self,
        grid: GridResult,
        const_props: _ConstantMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """c が一様なら ∂c/∂r = 0 → 拡散フラックスゼロ → 拡散項ゼロ。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, const_props, config)
        np.testing.assert_allclose(result.diffusion, 0.0, atol=1e-20)

    def test_quadratic_c_gives_constant_diffusion_in_interior(
        self,
        grid: GridResult,
        config: ConcentrationConfig,
    ) -> None:
        """c(r) = α r² のとき定数 D・定数 h で (1/(rh)) d/dr(Drh * 2αr) = 4αD。

        解析解: (1/(r h)) d/dr(D h r * 2αr) = (1/(r h)) D h * 4αr = 4αD （定数）
        内部（境界 5% を除く）で 5% 以内の一致を確認する。
        """
        D_val = 1.0e-10
        h_val = 35.7e-6
        alpha = 1.0 / grid.R ** 2  # c ~ r² が [0,1] に収まるよう正規化

        props = _ConstantMaterialProps(D_val=D_val, E_val=0.0)
        h = np.full(grid.N_r, h_val)
        c = alpha * grid.r ** 2
        Q = np.zeros(grid.N_r)

        result = compute_concentration_rhs(c, h, Q, grid, props, config)
        expected_diffusion = 4.0 * alpha * D_val  # [1/s]

        mid = slice(grid.N_r // 20, 19 * grid.N_r // 20)
        np.testing.assert_allclose(
            result.diffusion[mid], expected_diffusion, rtol=5e-2
        )

    def test_diffusion_is_zero_at_left_boundary_face(
        self,
        grid: GridResult,
        const_props: _ConstantMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """r_faces[0]=0 により左境界フラックスが消滅し、軸対称が保たれる。

        c = α r² のとき r=0 近傍でも拡散項の値は有限に収まる。
        """
        alpha = 1.0 / grid.R ** 2
        h = np.full(grid.N_r, 35.7e-6)
        c = alpha * grid.r ** 2
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, const_props, config)
        assert np.isfinite(result.diffusion[0])


# ---------------------------------------------------------------------------
# ソース項のテスト
# ---------------------------------------------------------------------------


class TestSourceTerm:
    def test_zero_evaporation_gives_zero_source(
        self,
        grid: GridResult,
        config: ConcentrationConfig,
    ) -> None:
        """E = 0 のとき蒸発ソース項はゼロ。"""
        props = _ConstantMaterialProps(D_val=9.8e-11, E_val=0.0)
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, props, config)
        np.testing.assert_allclose(result.source, 0.0, atol=1e-30)

    def test_zero_c_gives_zero_source(
        self,
        grid: GridResult,
        config: ConcentrationConfig,
    ) -> None:
        """c = 0（純溶媒）のとき Ec/h = 0。"""
        props = _ConstantMaterialProps(D_val=9.8e-11, E_val=3.4e-8)
        h = np.full(grid.N_r, 35.7e-6)
        c = np.zeros(grid.N_r)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, props, config)
        np.testing.assert_allclose(result.source, 0.0, atol=1e-30)

    def test_positive_evaporation_gives_positive_source(
        self,
        grid: GridResult,
        real_props: _DefaultMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """溶媒蒸発（E > 0, 0 < c < 1）でソース項が正になる（濃度増加）。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, real_props, config)
        assert np.all(result.source > 0.0)

    def test_source_proportional_to_c(
        self,
        grid: GridResult,
        config: ConcentrationConfig,
    ) -> None:
        """E 一定のとき source ∝ c（H 一定、c 比で 2 倍なら source も 2 倍）。"""
        props = _ConstantMaterialProps(D_val=9.8e-11, E_val=3.4e-8)
        h = np.full(grid.N_r, 35.7e-6)
        c1 = np.full(grid.N_r, 0.3)
        c2 = np.full(grid.N_r, 0.6)
        Q = np.zeros(grid.N_r)

        r1 = compute_concentration_rhs(c1, h, Q, grid, props, config)
        r2 = compute_concentration_rhs(c2, h, Q, grid, props, config)
        np.testing.assert_allclose(r2.source, 2.0 * r1.source, rtol=1e-12)

    def test_source_increases_toward_contact_line(
        self,
        grid: GridResult,
        real_props: _DefaultMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """蒸発速度 F(r) が外側で大きくなるため source も外側で増加する。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, real_props, config)
        # 内部（Deegan 発散域を除く最外 10% を除く）で source 単調増加
        inner = result.source[: int(0.9 * grid.N_r)]
        assert np.all(np.diff(inner) > 0.0)


# ---------------------------------------------------------------------------
# 物理的整合性テスト（real_props を使った組み合わせ）
# ---------------------------------------------------------------------------


class TestPhysicalConsistency:
    def test_uniform_film_uniform_c_dc_dt_equals_source_only(
        self,
        grid: GridResult,
        real_props: _DefaultMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """均一膜・均一 c・Q=0 では advection=0, diffusion=0 なので dc_dt=source。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, real_props, config)

        np.testing.assert_allclose(result.advection, 0.0, atol=1e-20)
        np.testing.assert_allclose(result.diffusion, 0.0, atol=1e-20)
        np.testing.assert_allclose(result.dc_dt, result.source, rtol=1e-14)

    def test_pure_resin_c_equal_one_has_zero_evaporation(
        self,
        grid: GridResult,
        real_props: _DefaultMaterialProps,
        config: ConcentrationConfig,
    ) -> None:
        """c = 1（純樹脂）では χ_s = 0 → E = 0 → source = 0 かつ dc_dt ≈ 0。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.ones(grid.N_r)
        Q = np.zeros(grid.N_r)
        result = compute_concentration_rhs(c, h, Q, grid, real_props, config)
        np.testing.assert_allclose(result.source, 0.0, atol=1e-30)
        # 均一 c=1 かつ蒸発なしなら dc_dt ≈ 0
        np.testing.assert_allclose(result.dc_dt, 0.0, atol=1e-20)
