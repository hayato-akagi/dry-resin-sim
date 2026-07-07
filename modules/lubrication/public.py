"""lubrication モジュールの公開 API。

他モジュールはこのファイル経由でのみ本モジュールにアクセスする。
"""

from .config import GridConfig, InitialCondition, LubricationConfig, TimeConfig
from .initial import make_initial_concentration, make_initial_thickness
from .protocols import LubricationMaterialPropsProtocol
from .solver import SimulationResult, SimulationSnapshot, run_simulation

__all__ = [
    "GridConfig",
    "TimeConfig",
    "InitialCondition",
    "LubricationConfig",
    "LubricationMaterialPropsProtocol",
    "SimulationSnapshot",
    "SimulationResult",
    "run_simulation",
    "make_initial_thickness",
    "make_initial_concentration",
]
