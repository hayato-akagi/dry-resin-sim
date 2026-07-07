"""唯一のエントリーポイント。

使い方:
  python run.py fig10                  # Fig.10 のみ生成
  python run.py all                    # 全図を順に生成
  python run.py fig10 --output-dir /tmp/plots
"""

import argparse
import importlib
import sys

_FIGURE_MODULES: dict[str, str] = {
    "fig7b": "figures.fig07b_flat_thickness",
    "fig10": "figures.fig10_snapshots",
    "fig11": "figures.fig11_extrema",
    "fig13": "figures.fig13_flux",
    "fig14": "figures.fig14_parameter",
    "fig15": "figures.fig15_ablation",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Double-peaked edge-bead simulation (Shiratori & Kubokawa 2015)"
    )
    parser.add_argument(
        "figure",
        choices=list(_FIGURE_MODULES) + ["all"],
        help="再現する図番号（all で全図を生成）",
    )
    parser.add_argument(
        "--output-dir",
        default="output/plots",
        help="プロット保存先ディレクトリ（デフォルト: output/plots）",
    )
    args = parser.parse_args()

    targets = list(_FIGURE_MODULES) if args.figure == "all" else [args.figure]
    for fig in targets:
        print(f"\n=== {fig} ===")
        module = importlib.import_module(_FIGURE_MODULES[fig])
        module.run(output_dir=args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
