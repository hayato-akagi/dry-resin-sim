"""concentration モジュールの公開 API。

他モジュールはこのファイル経由でのみ本モジュールにアクセスする。
"""

from .config import ConcentrationConfig
from .protocols import ConcentrationMaterialPropsProtocol
from .solver import ConcentrationRHSResult, compute_concentration_rhs

__all__ = [
    "ConcentrationConfig",
    "ConcentrationMaterialPropsProtocol",
    "ConcentrationRHSResult",
    "compute_concentration_rhs",
]
