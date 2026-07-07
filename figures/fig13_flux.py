"""Fig.13 再現スクリプト: c / h / 無次元フラックス Q* の 2 パネル×2 段プロット。

(a) 分離前 t=20/50/80 s（r: 65–75 mm）
(b) 内側移動期 t=100/120/140 s（r: 68–72 mm）

既存の fig10.npz（2 s 間隔保存）を再利用する。なければ再計算する。
"""

import pathlib

from views.io import load_result
from views.plotting import plot_flux

from .fig10_snapshots import NPZ_PATH, simulate_table2_case


def run(output_dir: str | pathlib.Path = "output/plots") -> None:
    """Fig.13 を生成して output_dir に保存する。"""
    result = _load_or_simulate()
    plot_flux(result, output_dir=output_dir)
    print(f"Fig.13 saved to {output_dir}/fig13_flux.png")


def _load_or_simulate():
    if NPZ_PATH.exists():
        return load_result(NPZ_PATH)
    return simulate_table2_case()
