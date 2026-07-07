import pytest

from modules.material_properties.public import PhysicalConstants, get_default_constants


@pytest.fixture
def props() -> PhysicalConstants:
    """Table I の規定値を持つ PhysicalConstants フィクスチャ。"""
    return get_default_constants()
