"""SimulationResult の npz 保存・読込。

保存形式:
  N_r, R, dr              : グリッドパラメータ
  r, r_faces              : グリッド座標配列
  t                       : スナップショット時刻 (N_snap,)
  h                       : 膜厚 (N_snap, N_r)
  c                       : 濃度 (N_snap, N_r)
  Q                       : フラックス (N_snap, N_r)
"""

import pathlib

import numpy as np

from modules.lubrication.public import SimulationResult, SimulationSnapshot
from modules.numerics.public import GridResult, make_grid

__all__ = ["save_result", "load_result"]


def save_result(result: SimulationResult, path: str | pathlib.Path) -> None:
    """SimulationResult を .npz ファイルに保存する。"""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    t_arr, h_arr, c_arr, Q_arr = _snapshots_to_arrays(result.snapshots)

    np.savez_compressed(
        path,
        N_r=result.grid.N_r,
        R=result.grid.R,
        dr=result.grid.dr,
        r=result.grid.r,
        r_faces=result.grid.r_faces,
        t=t_arr,
        h=h_arr,
        c=c_arr,
        Q=Q_arr,
    )


def load_result(path: str | pathlib.Path) -> SimulationResult:
    """npz ファイルから SimulationResult を復元する。"""
    data = np.load(path)
    grid = make_grid(int(data["N_r"]), float(data["R"]))
    snapshots = _arrays_to_snapshots(data["t"], data["h"], data["c"], data["Q"])
    return SimulationResult(snapshots=snapshots, grid=grid)


# ---------------------------------------------------------------------------
# プライベート
# ---------------------------------------------------------------------------


def _snapshots_to_arrays(
    snapshots: list[SimulationSnapshot],
) -> tuple[
    np.ndarray,  # t (N_snap,)
    np.ndarray,  # h (N_snap, N_r)
    np.ndarray,  # c (N_snap, N_r)
    np.ndarray,  # Q (N_snap, N_r)
]:
    t_list = [s.t for s in snapshots]
    h_list = [s.h for s in snapshots]
    c_list = [s.c for s in snapshots]
    Q_list = [s.Q for s in snapshots]
    return (
        np.array(t_list),
        np.array(h_list),
        np.array(c_list),
        np.array(Q_list),
    )


def _arrays_to_snapshots(
    t: np.ndarray,
    h: np.ndarray,
    c: np.ndarray,
    Q: np.ndarray,
) -> list[SimulationSnapshot]:
    return [
        SimulationSnapshot(t=float(t[i]), h=h[i], c=c[i], Q=Q[i])
        for i in range(len(t))
    ]
