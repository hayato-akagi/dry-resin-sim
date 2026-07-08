"""numerics モジュールの公開 API。

他モジュールはこのファイル経由でのみ本モジュールにアクセスする。
"""

from .grid import (
    GridResult,
    make_grid,
    extend_neumann,
    extend_dirichlet_right,
)
from .derivatives import (
    diff1,
    laplacian_cyl,
    divergence_cyl_faces,
    gradient_faces_interior,
    mean_faces_interior,
)
from .positivity import (
    mobility_faces_pps,
    h_squared_pos,
)
from .quick import interp_face_quick_interior

__all__ = [
    # grid
    "GridResult",
    "make_grid",
    "extend_neumann",
    "extend_dirichlet_right",
    # derivatives
    "diff1",
    "laplacian_cyl",
    "divergence_cyl_faces",
    "gradient_faces_interior",
    "mean_faces_interior",
    # positivity
    "mobility_faces_pps",
    "h_squared_pos",
    # quick
    "interp_face_quick_interior",
]
