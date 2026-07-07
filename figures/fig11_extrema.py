"""Fig.11 再現スクリプト: 極値位置の時間発展（x: r [mm], y: t [s] の論文配置）。

既存の fig10.npz（t ≤ 350 s, 2 s 間隔）を再利用する。なければ再計算する。
"""

import pathlib

from views.io import load_result
from views.plotting import plot_extrema

from .fig10_snapshots import NPZ_PATH, simulate_table2_case


def run(output_dir: str | pathlib.Path = "output/plots") -> None:
    """Fig.11 を生成して output_dir に保存する。"""
    result = _load_or_simulate()
    plot_extrema(result, output_dir=output_dir)
    print(f"Fig.11 saved to {output_dir}/fig11_extrema.png")


def _load_or_simulate():
    if NPZ_PATH.exists():
        return load_result(NPZ_PATH)
    return simulate_table2_case()
