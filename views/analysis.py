"""h(r,t) の極値追跡と指数減衰フィット（Fig.11 / Fig.14 共用の解析関数）。

追跡する極値（論文 Fig.11 の 4 トラジェクトリ）:
  inner_bottom : 内側ビード底（最内側の局所極小）— 指数減衰フィット対象
  mid_min      : 二山の間の局所極小（分離後に出現）
  inner_top    : 内側ビード頂（外から 2 番目の局所極大）
  outer_top    : 外側ビード頂（最外側の局所極大）

極値位置は放物線補間でサブグリッド精度に refine する。
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import curve_fit

from modules.lubrication.public import SimulationResult

__all__ = [
    "ExtremaTrajectory",
    "ExpDecayFit",
    "track_extrema",
    "fit_exp_decay",
]

# 極値と認めるための最小プロミネンス [m]（数値ノイズ除去）
_PROMINENCE_FLOOR: float = 1.0e-9


@dataclass
class ExtremaTrajectory:
    """1 本の極値トラジェクトリ (t_i, r_i)。座標は SI [s], [m]。"""

    t: list[float] = field(default_factory=list)
    r: list[float] = field(default_factory=list)

    def as_arrays(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return np.asarray(self.t), np.asarray(self.r)


@dataclass
class ExpDecayFit:
    """r(t) = r_inf + A exp(-t/τ) のフィット結果（SI 単位）。"""

    A: float      # 移動距離 [m]
    tau: float    # 減衰時定数 [s]
    r_inf: float  # 漸近位置 [m]


# inner_bottom の連続性追跡で許容する 1 スナップショットあたりの最大ジャンプ [m]
_MAX_TRACK_JUMP: float = 1.0e-3


def track_extrema(
    result: SimulationResult,
    r_window_min: float = 60e-3,
) -> dict[str, ExtremaTrajectory]:
    """全スナップショットの極値を分類・追跡する。

    r_window_min [m] より内側の極値は無視する（平坦領域のノイズ除外）。
    inner_bottom（内側ビード底）は「前時刻の位置に最も近い極小」を選ぶ
    連続性追跡で同定する。単純に最内側の極小を選ぶと、ビード前方を伝播する
    浅い毛管さざ波へ飛び移り、指数フィットが破綻する。
    """
    trajectories = {
        "inner_bottom": ExtremaTrajectory(),
        "mid_min": ExtremaTrajectory(),
        "inner_top": ExtremaTrajectory(),
        "outer_top": ExtremaTrajectory(),
    }
    r_prev: float | None = None
    for snap in result.snapshots:
        maxima, minima = _find_extrema(snap.h, result.grid.r, r_window_min)
        _classify_extrema(snap.t, maxima, minima, trajectories)
        r_prev = _track_inner_bottom(
            snap.t, minima, r_prev, trajectories["inner_bottom"]
        )
    return trajectories


def fit_exp_decay(
    t: NDArray[np.float64],
    r: NDArray[np.float64],
) -> ExpDecayFit:
    """内側ビード底の軌跡に r(t) = r_inf + A exp(-t/τ) をフィットする。

    パラメータ境界: A ≤ 20 mm, τ ∈ [5, 2000] s, r_inf ∈ [50, 80] mm
    （追跡窓内で減衰が完了しない場合の A, τ → ∞ 縮退を防ぐ）。
    フィット不能の場合は A = max-min, τ = nan を返す。
    """
    if len(t) < 4:
        return ExpDecayFit(A=float(r.max() - r.min()), tau=float("nan"), r_inf=float(r[-1]))
    try:
        popt, _ = curve_fit(
            lambda tt, A, tau, r_inf: r_inf + A * np.exp(-tt / tau),
            t, r,
            p0=(np.clip(r[0] - r[-1], 1e-4, 0.02), 70.0, np.clip(r[-1], 0.05, 0.08)),
            bounds=([0.0, 5.0, 0.05], [0.02, 2000.0, 0.08]),
            maxfev=10000,
        )
    except (RuntimeError, ValueError):
        return ExpDecayFit(A=float(r.max() - r.min()), tau=float("nan"), r_inf=float(r[-1]))
    return ExpDecayFit(A=float(popt[0]), tau=float(popt[1]), r_inf=float(popt[2]))


# ---------------------------------------------------------------------------
# プライベート: 極値検出
# ---------------------------------------------------------------------------


def _find_extrema(
    h: NDArray[np.float64],
    r: NDArray[np.float64],
    r_window_min: float,
) -> tuple[list[float], list[float]]:
    """局所極大・極小の r 位置 [m]（サブグリッド補間済み）を返す。"""
    maxima: list[float] = []
    minima: list[float] = []
    for i in range(1, len(h) - 1):
        _append_if_extremum(i, h, r, r_window_min, maxima, minima)
    return maxima, minima


def _append_if_extremum(
    i: int,
    h: NDArray[np.float64],
    r: NDArray[np.float64],
    r_window_min: float,
    maxima: list[float],
    minima: list[float],
) -> None:
    """点 i が極値ならサブグリッド位置を該当リストに追加する（ガード句方式）。"""
    if r[i] < r_window_min:
        return
    d_left = h[i] - h[i - 1]
    d_right = h[i] - h[i + 1]
    is_max = d_left > 0.0 and d_right > 0.0
    is_min = d_left < 0.0 and d_right < 0.0
    if not (is_max or is_min):
        return
    if max(abs(d_left), abs(d_right)) < _PROMINENCE_FLOOR:
        return
    r_star = _parabolic_refine(i, h, r)
    (maxima if is_max else minima).append(r_star)


def _parabolic_refine(i: int, h: NDArray[np.float64], r: NDArray[np.float64]) -> float:
    """3 点放物線フィットで極値位置をサブグリッド精度で求める [m]。"""
    denom = h[i - 1] - 2.0 * h[i] + h[i + 1]
    if denom == 0.0:
        return float(r[i])
    dr = r[i + 1] - r[i]
    offset = 0.5 * (h[i - 1] - h[i + 1]) / denom
    return float(r[i] + np.clip(offset, -0.5, 0.5) * dr)


# ---------------------------------------------------------------------------
# プライベート: 極値の分類
# ---------------------------------------------------------------------------


def _classify_extrema(
    t: float,
    maxima: list[float],
    minima: list[float],
    trajectories: dict[str, ExtremaTrajectory],
) -> None:
    """1 スナップショット分の極値を位置ベースの 3 トラジェクトリへ振り分ける。

    inner_bottom は連続性追跡（_track_inner_bottom）で別途扱う。
    """
    if maxima:
        _append(trajectories["outer_top"], t, maxima[-1])
    if len(maxima) >= 2:
        _append(trajectories["inner_top"], t, maxima[-2])
    mid = _find_mid_minimum(maxima, minima)
    if mid is not None:
        _append(trajectories["mid_min"], t, mid)


def _track_inner_bottom(
    t: float,
    minima: list[float],
    r_prev: float | None,
    traj: ExtremaTrajectory,
) -> float | None:
    """内側ビード底を連続性追跡し、今回の位置（追跡失敗時は前回値）を返す。

    初期時刻は最内側の極小（式18 Mexican hat のアンダーシュート）から始め、
    以降は前回位置に最も近い極小を選ぶ。ジャンプが _MAX_TRACK_JUMP を
    超える場合は同一極値と見なさずスキップする。
    """
    if not minima:
        return r_prev
    if r_prev is None:
        candidate = minima[0]
    else:
        candidate = min(minima, key=lambda r: abs(r - r_prev))
        if abs(candidate - r_prev) > _MAX_TRACK_JUMP:
            return r_prev
    _append(traj, t, candidate)
    return candidate


def _find_mid_minimum(maxima: list[float], minima: list[float]) -> float | None:
    """二山（inner_top と outer_top）の間にある極小を返す。なければ None。"""
    if len(maxima) < 2:
        return None
    between = [m for m in minima if maxima[-2] < m < maxima[-1]]
    return between[0] if between else None


def _append(traj: ExtremaTrajectory, t: float, r: float) -> None:
    traj.t.append(t)
    traj.r.append(r)
