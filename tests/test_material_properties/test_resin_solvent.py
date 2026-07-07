"""material_properties 物性関数のユニットテスト。

Table I 基準値の確認、単調性、χ_s の値域、変換関数の端点、
NDArray 入出力の整合性を検証する。
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from modules.material_properties.public import (
    PhysicalConstants,
    MaterialPropertiesResult,
    compute_all_properties,
    compute_diffusivity,
    compute_evaporation,
    compute_evaporation_shape,
    compute_solvent_activity,
    compute_surface_tension,
    compute_viscosity,
    compute_volume_fraction_from_weight,
)


# ---------------------------------------------------------------------------
# 表面張力 σ(c)
# ---------------------------------------------------------------------------


class TestSurfaceTension:
    def test_at_reference_concentration_equals_sigma0(
        self, props: PhysicalConstants
    ) -> None:
        """σ(c_b) = σ0 = 30.2e-3 [N/m]（式2）。"""
        c = np.array([props.c_b])
        result = compute_surface_tension(c, props)
        np.testing.assert_allclose(result[0], props.sigma0, rtol=1e-12)

    def test_monotone_increasing_with_c(self, props: PhysicalConstants) -> None:
        """σ_c > 0 なので c が増えると σ も増加する。"""
        c = np.linspace(0.0, 1.0, 100)
        sigma = compute_surface_tension(c, props)
        assert np.all(np.diff(sigma) > 0)

    def test_output_shape_matches_input(self, props: PhysicalConstants) -> None:
        c = np.linspace(0.2, 0.8, 50)
        result = compute_surface_tension(c, props)
        assert result.shape == c.shape

    def test_sigma_c_below_cb_less_than_sigma0(self, props: PhysicalConstants) -> None:
        c = np.array([props.c_b - 0.1])
        result = compute_surface_tension(c, props)
        assert result[0] < props.sigma0


# ---------------------------------------------------------------------------
# 粘度 µ(c)
# ---------------------------------------------------------------------------


class TestViscosity:
    def test_at_reference_concentration_equals_mu0(
        self, props: PhysicalConstants
    ) -> None:
        """µ(c_b) = µ0 = 111.9e-3 [Pa·s]（式3）。"""
        c = np.array([props.c_b])
        result = compute_viscosity(c, props)
        np.testing.assert_allclose(result[0], props.mu0, rtol=1e-12)

    def test_monotone_increasing_with_c(self, props: PhysicalConstants) -> None:
        """K_µ > 0 なので c が増えると µ も増加する。"""
        c = np.linspace(0.0, 1.0, 100)
        mu = compute_viscosity(c, props)
        assert np.all(np.diff(mu) > 0)

    def test_always_positive(self, props: PhysicalConstants) -> None:
        c = np.linspace(0.0, 1.0, 100)
        mu = compute_viscosity(c, props)
        assert np.all(mu > 0)

    def test_output_shape_matches_input(self, props: PhysicalConstants) -> None:
        c = np.linspace(0.2, 0.8, 50)
        result = compute_viscosity(c, props)
        assert result.shape == c.shape


# ---------------------------------------------------------------------------
# 拡散係数 D(c)
# ---------------------------------------------------------------------------


class TestDiffusivity:
    def test_at_reference_concentration_equals_D0(
        self, props: PhysicalConstants
    ) -> None:
        """D(c_b) = D0 = 9.8e-11 [m²/s]（式4）。"""
        c = np.array([props.c_b])
        result = compute_diffusivity(c, props)
        np.testing.assert_allclose(result[0], props.D0, rtol=1e-12)

    def test_monotone_decreasing_with_c(self, props: PhysicalConstants) -> None:
        """K_D > 0 なので c が増えると D は減少する（拡散抑制）。"""
        c = np.linspace(0.0, 1.0, 100)
        diff = compute_diffusivity(c, props)
        assert np.all(np.diff(diff) < 0)

    def test_inverse_diffusivity_increases_with_c(
        self, props: PhysicalConstants
    ) -> None:
        """拡散抵抗 1/D は c の増加とともに単調増加する。"""
        c = np.linspace(0.0, 1.0, 100)
        inv_diff = 1.0 / compute_diffusivity(c, props)
        assert np.all(np.diff(inv_diff) > 0)

    def test_always_positive(self, props: PhysicalConstants) -> None:
        c = np.linspace(0.0, 1.0, 100)
        diff = compute_diffusivity(c, props)
        assert np.all(diff > 0)

    def test_output_shape_matches_input(self, props: PhysicalConstants) -> None:
        c = np.linspace(0.2, 0.8, 50)
        result = compute_diffusivity(c, props)
        assert result.shape == c.shape


# ---------------------------------------------------------------------------
# 溶媒モル分率 χ_s(c)
# ---------------------------------------------------------------------------


class TestSolventActivity:
    def test_unity_at_c_zero_pure_solvent(self, props: PhysicalConstants) -> None:
        """c=0（純溶媒）で χ_s=1（式6）。"""
        c = np.array([0.0])
        chi_s = compute_solvent_activity(c, props)
        np.testing.assert_allclose(chi_s[0], 1.0, rtol=1e-12)

    def test_zero_at_c_one_pure_resin(self, props: PhysicalConstants) -> None:
        """c=1（純樹脂）で χ_s=0（式6）。"""
        c = np.array([1.0])
        chi_s = compute_solvent_activity(c, props)
        np.testing.assert_allclose(chi_s[0], 0.0, atol=1e-12)

    def test_within_unit_interval(self, props: PhysicalConstants) -> None:
        """χ_s は [0, 1] に収まる。"""
        c = np.linspace(0.0, 1.0, 200)
        chi_s = compute_solvent_activity(c, props)
        assert np.all(chi_s >= 0.0)
        assert np.all(chi_s <= 1.0)

    def test_monotone_decreasing_with_c(self, props: PhysicalConstants) -> None:
        """樹脂濃度が増えるほど溶媒モル分率は減少する。"""
        c = np.linspace(0.0, 1.0, 200)
        chi_s = compute_solvent_activity(c, props)
        assert np.all(np.diff(chi_s) < 0)

    def test_output_shape_matches_input(self, props: PhysicalConstants) -> None:
        c = np.linspace(0.1, 0.9, 50)
        result = compute_solvent_activity(c, props)
        assert result.shape == c.shape


# ---------------------------------------------------------------------------
# 蒸発形状関数 F(r)
# ---------------------------------------------------------------------------


class TestEvaporationShape:
    def test_unity_at_r_zero(self, props: PhysicalConstants) -> None:
        """F(0) = 1（式16, r=0 で Deegan 型は 1）。"""
        r = np.array([0.0])
        F = compute_evaporation_shape(r, props)
        np.testing.assert_allclose(F[0], 1.0, rtol=1e-12)

    def test_increases_toward_R(self, props: PhysicalConstants) -> None:
        """r→R に近づくにつれ F(r) は単調増加する。"""
        r = np.linspace(0.0, 0.99 * props.R, 200)
        F = compute_evaporation_shape(r, props)
        assert np.all(np.diff(F) >= 0)

    def test_always_geq_one(self, props: PhysicalConstants) -> None:
        """F(r) ≥ 1 for all r < R（正規化済み形状関数）。"""
        r = np.linspace(0.0, 0.99 * props.R, 200)
        F = compute_evaporation_shape(r, props)
        assert np.all(F >= 1.0)

    def test_large_near_contact_line(self, props: PhysicalConstants) -> None:
        """r = 0.999 R では F が 1 より有意に大きい。"""
        r = np.array([0.999 * props.R])
        F = compute_evaporation_shape(r, props)
        assert F[0] > 5.0

    def test_output_shape_matches_input(self, props: PhysicalConstants) -> None:
        r = np.linspace(0.0, 0.9 * props.R, 50)
        result = compute_evaporation_shape(r, props)
        assert result.shape == r.shape


# ---------------------------------------------------------------------------
# 蒸発速度 E(c, r)
# ---------------------------------------------------------------------------


class TestEvaporation:
    def test_zero_at_c_one_pure_resin(self, props: PhysicalConstants) -> None:
        """c=1（純樹脂）では蒸発なし（χ_s=0）（式5）。"""
        c = np.ones(10)
        r = np.linspace(0.0, 0.9 * props.R, 10)
        E = compute_evaporation(c, r, props)
        np.testing.assert_allclose(E, 0.0, atol=1e-30)

    def test_positive_for_mixed_concentration(self, props: PhysicalConstants) -> None:
        """0 < c < 1 では蒸発速度は正。"""
        c = np.full(10, 0.5)
        r = np.linspace(0.0, 0.9 * props.R, 10)
        E = compute_evaporation(c, r, props)
        assert np.all(E > 0)

    def test_increases_toward_contact_line(self, props: PhysicalConstants) -> None:
        """同一 c で r が大きいほど蒸発速度は増加する（F(r) 依存）。"""
        c = np.full(100, props.c_b)
        r = np.linspace(0.0, 0.9 * props.R, 100)
        E = compute_evaporation(c, r, props)
        assert np.all(np.diff(E) >= 0)

    def test_output_shape_matches_input(self, props: PhysicalConstants) -> None:
        c = np.linspace(0.3, 0.7, 50)
        r = np.linspace(0.0, 0.8 * props.R, 50)
        result = compute_evaporation(c, r, props)
        assert result.shape == c.shape


# ---------------------------------------------------------------------------
# 体積分率変換 c(w)
# ---------------------------------------------------------------------------


class TestVolumeFractionFromWeight:
    def test_zero_at_w_zero_pure_solvent(self, props: PhysicalConstants) -> None:
        """w=0（純溶媒）→ c=0（式1）。"""
        w = np.array([0.0])
        c = compute_volume_fraction_from_weight(w, props)
        np.testing.assert_allclose(c[0], 0.0, atol=1e-15)

    def test_unity_at_w_one_pure_resin(self, props: PhysicalConstants) -> None:
        """w=1（純樹脂）→ c=1（式1）。"""
        w = np.array([1.0])
        c = compute_volume_fraction_from_weight(w, props)
        np.testing.assert_allclose(c[0], 1.0, rtol=1e-12)

    def test_monotone_increasing_with_w(self, props: PhysicalConstants) -> None:
        """w が増えるほど c も増加する。"""
        w = np.linspace(0.0, 1.0, 200)
        c = compute_volume_fraction_from_weight(w, props)
        assert np.all(np.diff(c) > 0)

    def test_output_in_unit_interval(self, props: PhysicalConstants) -> None:
        w = np.linspace(0.0, 1.0, 200)
        c = compute_volume_fraction_from_weight(w, props)
        assert np.all(c >= 0.0)
        assert np.all(c <= 1.0)

    def test_output_shape_matches_input(self, props: PhysicalConstants) -> None:
        w = np.linspace(0.1, 0.9, 50)
        result = compute_volume_fraction_from_weight(w, props)
        assert result.shape == w.shape


# ---------------------------------------------------------------------------
# 一括計算 compute_all_properties
# ---------------------------------------------------------------------------


class TestComputeAllProperties:
    def _make_inputs(
        self, props: PhysicalConstants, n: int = 50
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        c = np.full(n, props.c_b)
        r = np.linspace(0.0, 0.9 * props.R, n)
        return c, r

    def test_returns_material_properties_result(
        self, props: PhysicalConstants
    ) -> None:
        c, r = self._make_inputs(props)
        result = compute_all_properties(c, r, props)
        assert isinstance(result, MaterialPropertiesResult)

    def test_sigma_matches_individual_function(
        self, props: PhysicalConstants
    ) -> None:
        c, r = self._make_inputs(props)
        result = compute_all_properties(c, r, props)
        expected = compute_surface_tension(c, props)
        np.testing.assert_array_equal(result.sigma, expected)

    def test_mu_matches_individual_function(self, props: PhysicalConstants) -> None:
        c, r = self._make_inputs(props)
        result = compute_all_properties(c, r, props)
        expected = compute_viscosity(c, props)
        np.testing.assert_array_equal(result.mu, expected)

    def test_diffusivity_matches_individual_function(
        self, props: PhysicalConstants
    ) -> None:
        c, r = self._make_inputs(props)
        result = compute_all_properties(c, r, props)
        expected = compute_diffusivity(c, props)
        np.testing.assert_array_equal(result.diffusivity, expected)

    def test_evaporation_matches_individual_function(
        self, props: PhysicalConstants
    ) -> None:
        c, r = self._make_inputs(props)
        result = compute_all_properties(c, r, props)
        expected = compute_evaporation(c, r, props)
        np.testing.assert_array_equal(result.evaporation, expected)

    def test_chi_s_matches_individual_function(
        self, props: PhysicalConstants
    ) -> None:
        c, r = self._make_inputs(props)
        result = compute_all_properties(c, r, props)
        expected = compute_solvent_activity(c, props)
        np.testing.assert_array_equal(result.chi_s, expected)

    def test_all_shapes_match_input(self, props: PhysicalConstants) -> None:
        n = 80
        c, r = self._make_inputs(props, n=n)
        result = compute_all_properties(c, r, props)
        assert result.sigma.shape == (n,)
        assert result.mu.shape == (n,)
        assert result.diffusivity.shape == (n,)
        assert result.evaporation.shape == (n,)
        assert result.chi_s.shape == (n,)
