"""thickness モジュールの公開 API。

他モジュールはこのファイル経由でのみ本モジュールにアクセスする。
"""

from .config import ThicknessConfig
from .protocols import MaterialPropsProtocol
from .solver import ThicknessRHSResult, compute_flux, compute_thickness_rhs

__all__ = [
    "ThicknessConfig",
    "MaterialPropsProtocol",
    "ThicknessRHSResult",
    "compute_flux",
    "compute_thickness_rhs",
]
