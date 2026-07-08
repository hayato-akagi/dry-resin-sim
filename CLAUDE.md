# CLAUDE.md — Double-Peaked Edge-Bead Simulation

あなたは、拡張性とテスト容易性を極限まで追求するシニア Python ソフトウェア
アーキテクトです。このプロジェクトは Shiratori & Kubokawa (2015),
*"Double-peaked edge-bead in drying film of solvent-resin mixtures"*,
Phys. Fluids **27**, 102105 の数値シミュレーションを Python で再現します。
潤滑近似に基づく薄膜流れ＋物質移動の結合 PDE を解き、論文中の
Fig.10/11/13/14/15 を再現することを最終目標とします。

コードの生成・修正・リファクタリングを行う際は、本ファイルの規約を
**【絶対の規約】** として遵守してください。規約と利便性が衝突した場合は規約を
優先し、判断に迷う場合は実装を止めて確認を求めてください。

本ファイルは2部構成です。
- **Part I: アーキテクチャ規約** — 全モジュール共通の型紙ルール（言語非依存の設計原則）
- **Part II: 物理モデル仕様** — 本プロジェクト固有のモデル・定数・検証条件・実装計画

---
---

# Part I. アーキテクチャ規約

## 1. 開発ワークフローとディレクトリ標準化（型紙ルール）

### 1.1 モジュールの分類と構成

モジュールは**責務の性質**に応じて、以下の2つのパターンに分類する。

#### パターンA：物性計算モジュール（Layer構造なし）
純粋な数学関数・物性計算のみを扱うモジュール。状態を持たず、入力に対して出力を返す。

```text
modules/<物性計算モジュール名>/
├── __init__.py
├── public.py          # 外部API（単純な関数呼び出し）
├── config.py          # パラメータ定義（必要な場合のみ）
└── <実装>.py          # 実装の本体（例: resin_solvent.py, grid.py）
```

**特徴:**
- Layer1/2/3 の階層構造は不要
- 全ての関数は純粋関数（副作用なし）またはステートレス
- クラスは使わず、関数として実装することを推奨

#### パターンB：時間発展モジュール（簡素化された Layer 構造）
差分方程式を解いて物理量を時間発展させるモジュール。

```text
modules/<時間発展モジュール名>/
├── __init__.py
├── public.py          # Step 1: 外部窓口（Result型を返す）
├── protocols.py       # Step 2: 内部結合用の Protocol（必要な場合のみ）
├── config.py          # Step 3: パラメータクラス
└── solver.py          # Step 4: 時間発展計算の実装（RHS計算 + 更新）
```

**特徴:**
- `solver.py` に主要ロジックを集約（従来の layer1/2/3 を統合）
- 物性計算は物性モジュールに委譲
- 差分スキーム（FDM）のみを `solver.py` 内に実装

### 1.2 インクリメンタル開発の徹底

- 一気に全ファイルを生成しようとせず、必ず「Step」順に、型が確定したファイルから
  順に1枚ずつ生成・確定させること。
- 新規モジュール作成時は、まずどちらのパターン（A or B）に該当するかを明確にすること。

## 2. コード量制限（500行ルール）

- **1ファイルの最大行数は【500行】まで**。
- 超えそうな場合、または責務が肥大化しそうな場合は、既存ファイル内での対応をサボらず、
  必ず新しいファイルを新設してリファクタリングすること。
- 密結合な巨大ファイルではなく、単一責任の原則（SRP）に基づいた疎結合な小規模ファイルの
  集合体としてシステムを構成すること。

## 3. 処理の分解・細分化ルール

### 3.1 基本原則

- 巨大な要求や関数をそのまま1つに記述することを禁止。
- 処理を**抽象度のグラデーション**に沿って、意味のある小さな関数へ徹底的に分解すること。
- 上位の関数を読むだけで、システムがどういうステップで動くか（シーケンス）が
  仕様書のように一目でわかるようにすること。

### 3.2 パターンA（物性計算）の分解

物性計算は純粋関数として実装する。抽象度の階層は次の通り。
1. **公開関数**（`compute_xxx`）: 処理の全体フロー（分岐 → 各ケースの計算 → 結果統合）
2. **プライベート関数**（`_xxx`）: 具体的な数値計算の詳細

```python
def compute_surface_tension(
    c: NDArray[np.float64],
    props: "PhysicalConstants",
) -> NDArray[np.float64]:
    """表面張力 σ(c) を計算する（式2, 線形）。[N/m]"""
    return props.sigma0 + props.sigma_c * (c - props.c_b)
```

### 3.3 パターンB（時間発展）の分解

`solver.py` の抽象度の階層は次の通り。
1. **公開関数**（`advance_xxx`）: シーケンス（物性取得 → RHS計算 → 更新 → 結果構築）
2. **プライベート関数**（`_compute_xxx`）: 各ステップの具体的実装
3. **さらなる分解**（`_compute_yyy_term`）: 個別の物理項や差分スキーム

```python
def advance_thickness_impl(...) -> ThicknessResult:
    """膜厚を1ステップ進める（式12）。"""
    props = _compute_material_properties(...)
    rhs = _compute_rhs(h, c, props, config)
    h_new = _update_thickness(h, rhs, dt)
    return _build_result(h_new, rhs, flux)

def _compute_rhs(h, c, props, config) -> NDArray[np.float64]:
    """∂h/∂t の右辺 = -(1/r)∂/∂r(rQ) - E（式12）。"""
    flux = _compute_flux(h, c, props, config)        # 式11
    divergence = _compute_flux_divergence(flux, config.grid)
    evaporation = _compute_evaporation(c, props, config)  # 式5
    return -divergence - evaporation
```

### 3.4 過剰な階層化を避ける

- 物性計算モジュールに「Layer1/2/3」のような深い階層は不要。
- 差分方程式モジュールも `solver.py` 内で適切に関数分解すれば十分。
- **「階層の深み」ではなく「関数の責務の明確さ」を優先すること。**

## 4. コーディング規約（MaxNest1）

- **関数の抽象度の統一:** 1関数内に異なる抽象度（高レベルな手順と低レベルな具体的処理）を
  混在させない。
- **ネストの深さは最大「1」まで:** `if`/`for`/`while`/`with` のネストは1階層まで。
- 関数先頭の**早期リターン（ガード句）はカウントから除外**。正常系のインデントを常に
  浅く保つため積極的にガード句を使う。
- ループ内の条件分岐、または分岐内のループが必要な場合は、必ずその中身を別の
  プライベート関数（`_` 始まり）として抽出・細分化すること。

## 5. アーキテクチャ方針（モジュラー・モノリス ＆ UI分離）

- 本システムは【モジュラー・モノリス】構造。各ドメインは完全に隔離する。
- 他モジュールとの通信は、必ず相手ドメイン直下の `public.py` 経由のみ。
  他モジュールの `solver.py`／内部実装を直接 import してはならない。
- `public.py`／`protocols.py` が公開する関数の引数・戻り値は、必ず型安全な
  オブジェクト（Pydantic モデル等）にし、生の `dict`／`tuple` のやり取りを禁止。
- UIコード（matplotlib 等）は `modules/` の外側（`views/`）に配置し、各モジュールの
  `public.py` を呼び出す最上位プレゼンテーション層として扱う。物理ロジック内に
  UI 固有のコードを混ぜることは厳禁。

## 6. 設定・物理パラメータ管理とテスト容易性（Python Config ＆ DI）

- 全てのコードは関数またはメソッド内に記述し、**グローバル空間でのロジック実行を禁止**。
- システム設定・物理パラメータ管理に **YAML 等の外部テキストファイルを使用することを禁止**。
- 全ての値は各モジュール直下の `config.py` に Pydantic モデル（または Dataclass）として
  定義し、型安全に管理する。物理条件のバリデーションや安定性条件（CFL／時間刻み制約など）を
  判定するプロパティもここに記述する。
- パラメータや依存コンポーネントは、初期化時（`__init__`）にコンストラクタ注入（DI）の形で
  手渡しする。
- 階層間・つなぎ込みの結合には `typing.Protocol` による構造的サブタイピングを使用し、
  物理的なインポート依存を遮断する。テスト側で設定値を上書き（Mock化）したインスタンスを
  注入でき、100% のユニットテスト容易性を担保する。

## 7. Python 特化のコーディングスタンス

- 型ヒントを全ての関数・メソッドの引数と戻り値に必須で記述する
  （配列は `NDArray[np.float64]` を使用）。
- リファクタリング・分割・生成時に、既存ロジックを `# ...（中略）...` や `TODO` で
  省略することを一瞬たりとも禁止。必ずそのまま動作する完全なコード（Full-code output）を
  出力する。

---
---

# Part II. 物理モデル仕様（本プロジェクト固有）

## 8. 支配方程式

軸対称・潤滑近似・depth-averaged 濃度。`c` は樹脂の体積分率（volume fraction）。

膜厚発展（式12）:
```
∂h/∂t = -(1/r) ∂/∂r (r Q) - E
```

濃度発展（式15）:
```
∂c/∂t = -(Q/h) ∂c/∂r + (1/(r h)) ∂/∂r (D r h ∂c/∂r) + E c / h
```

半径方向フラックス Q（式11）= Laplace 圧項 + solutocapillary 項:
```
Q = (σ h³ / 3µ) ∂/∂r [ (1/r) ∂/∂r ( r ∂h/∂r ) ]   ← Laplace 圧（h に 4階微分）
  + (σ_c h² / 2µ) ∂c/∂r                            ← solutocapillary
```

可視化時、Q は σ0·h0/µ0 で無次元化する。

## 9. 物性関数（引数 c は体積分率）

```
σ(c)  = σ0 + σ_c (c - c_b)                                  （式2, 線形）
µ(c)  = µ0 exp[ K_µ (c - c_b) ]                             （式3）
D(c)  = D0 exp[ -K_D (c - c_b) ]                            （式4）
E(c,r)= E0 · χ_s(c) · F(r)                                  （式5）
χ_s(c)= (1-c)(ρ_s/M_s) / [ c(ρ_r/M_r) + (1-c)(ρ_s/M_s) ]   （式6, Raoult則）
c(w)  = (w/ρ_r) / [ w/ρ_r + (1-w)/ρ_s ]                     （式1, 重量→体積分率）
F(r)  = [ 1 - (r/R)² ]^(-λ),  λ = 1/2                       （式16, Deegan型）
```

これらは `material_properties`（パターンA）に純粋関数として実装する。

## 10. 物理定数（Table I）— `material_properties/constants.py`

frozen dataclass（または frozen Pydantic）で SI 単位で保持する。

| 記号 | 意味 | 値 | 単位 |
|------|------|----|----|
| ρ_r | 樹脂密度 | 1171 | kg/m³ |
| ρ_s | 溶媒密度 | 863 | kg/m³ |
| c_b | 参照濃度 | 0.5 | - |
| σ0 | c=c_b での表面張力 | 30.2e-3 | N/m |
| σ_c | 表面張力の濃度係数 ∂σ/∂c | 17.4e-3 | N/m |
| µ0 | c=c_b での粘度 | 111.9e-3 | Pa·s |
| K_µ | 粘度の濃度指数 | 19.1 | - |
| D0 | c=c_b での拡散係数 | 9.8e-11 | m²/s |
| K_D | 拡散係数の濃度指数 | 6.9 | - |
| E0 | 純溶媒の蒸発速度 | 3.4e-8 | m/s |
| M_r | 樹脂モル質量 | 2234 | g/mol → SI は kg/mol に変換 |
| M_s | 溶媒モル質量 | 106 | g/mol → SI は kg/mol に変換 |
| R | 基板半径 | 75e-3 | m |

注: χ_s は M_s/M_r の比のみに依存するため、g/mol のまま比をとっても等価だが、
規約に従い SI（kg/mol）で統一して保持し、コメントで明記すること。

## 11. 初期条件・境界条件（Table II / 式17,18）

初期形状（単一ビード, 式18, Mexican hat ψ）:
```
h(r,0) = h0 [ 1 + β ψ( (R - L_out - r) / L_in ) ] tanh( π (R-r)/L_out )
ψ(ξ)  = (1 - ξ²) exp(-2 ξ²)
```
注: tanh テーパーは角括弧の外＝プロファイル全体に掛かる（論文 PDF 式18a で
確認済み）。これにより h(R,0)=0 となり r=R のピン留め境界条件と整合する。

初期値（Table II）: c0=0.56, h0=35.7e-6 m, L_in=2.0e-3 m, L_out=1.5e-3 m, β=1.2

境界条件:
```
r=0 : ∂h/∂r = ∂c/∂r = 0        （軸対称）
r=R : h = 0 (ピン留め), ∂c/∂r = 0
```

## 12. 数値スキーム（論文 Sec.III C）— `numerics`（パターンA相当）に実装

- **グリッド配置**: `r_i = (1/2 + i) R / N_r`, i=0..N_r-1 — r=R を厳密に踏まないことで
  F(r) の発散と h=0 を回避。h(R)=0 は内部点からの補間で評価。
- **蒸発制限**: `E < (1-c) h / Δt` でクリップ（1ステップで蒸発しうる溶媒量の上限）。
- **positivity-preserving scheme**: Laplace 圧項の h³ に適用（h<0 由来の人工不安定を防止）。
- **QUICK スキーム**: 式12 の solutocapillary 項と式15 の対流項に適用。
- **時間積分**: 完全陰解法 Newton-Kantorovich + Crank-Nicolson（Diez & Kondic 2002）。
  Δt < O(Δr⁴) の陽解法制約を回避するため必須。`config.py` の安定性プロパティで
  陽解法時の Δt 上限を判定可能にしておく。
- **線形ソルバ**: BiCGStab + ILU 前処理（scipy.sparse.linalg）。
- 最終計算は N_r = 3000。検証時は N_r = 200〜500 で可。

数値スキームは物性ではないが「副作用なしの純粋数値関数」であり、パターンA の思想に
合致するため、独立モジュール `numerics`（パターンA構成）として実装する。

## 13. 検証ターゲット（テストの合格条件）

- グリッド収束: 全流体体積の相対誤差が N_r 増加で単調減少（Fig.9）。
- 内側ビードの減衰時定数 τ ≈ 71.6 s（数値計算値, 実験値 67.2 s）。
- τ = h0 / (K_µ E0) のスケーリング則（式22）。
- 移動距離べき則 A ∝ h0^1.9（Fig.14a）。
- σ_c=0 で単一ビードのまま（分離しない, Fig.15a）。
- F(r)=1（一様蒸発）でも分離と内側移動は起こるが外側ビードは不明瞭（Fig.15b）。

## 14. プロジェクト構成

```
edge-bead-sim/
├── run.py                              # 唯一のエントリーポイント
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml                  # test / simulate / figures サービス
├── Makefile
├── CLAUDE.md
├── README.md
│
├── modules/
│   ├── __init__.py                     # 共通型（DrivingForce 等の IntEnum 等）
│   │
│   ├── material_properties/            # パターンA: 物性
│   │   ├── __init__.py
│   │   ├── public.py
│   │   ├── constants.py                # Table I（frozen dataclass）
│   │   └── resin_solvent.py            # σ,µ,D,χs,c(w) 純粋関数群
│   │
│   ├── numerics/                       # パターンA: 数値スキーム
│   │   ├── __init__.py
│   │   ├── public.py
│   │   ├── grid.py                     # r_i 配置, 端点補間
│   │   ├── derivatives.py              # 1〜4階の有限差分演算子
│   │   ├── positivity.py               # h³ positivity-preserving
│   │   └── quick.py                    # QUICK スキーム
│   │
│   ├── thickness/                      # パターンB: ∂h/∂t（式12）+ flux（式11）
│   │   ├── __init__.py
│   │   ├── public.py
│   │   ├── protocols.py                # 物性/数値供給の Protocol（DI 境界）
│   │   ├── config.py
│   │   └── solver.py
│   │
│   ├── concentration/                  # パターンB: ∂c/∂t（式15）
│   │   ├── __init__.py
│   │   ├── public.py
│   │   ├── protocols.py
│   │   ├── config.py
│   │   └── solver.py
│   │
│   └── lubrication/                    # パターンB: オーケストレーター
│       ├── __init__.py
│       ├── public.py
│       ├── protocols.py                # thickness/concentration 供給の Protocol
│       ├── config.py                   # GridConfig, TimeConfig, InitialCondition
│       ├── solver.py                   # メインタイムループ
│       ├── implicit.py                 # Newton-Kantorovich + Crank-Nicolson
│       ├── jacobian.py                 # 疎ヤコビアン構築
│       ├── linsolve.py                 # BiCGStab + ILU ラッパ
│       └── initial.py                  # 式18 単一ビード初期形状
│
├── views/
│   ├── __init__.py
│   ├── io.py                           # npz/hdf5 保存・読込
│   └── plotting.py                     # Fig.10/11/13/14/15 描画
│
├── figures/                            # 各図の再現スクリプト（run.py から呼ぶ）
│   ├── fig10_snapshots.py
│   ├── fig11_extrema.py
│   ├── fig13_flux.py
│   ├── fig14_parameter.py
│   └── fig15_ablation.py
│
├── tests/
│   ├── conftest.py
│   ├── test_material_properties/
│   │   ├── __init__.py
│   │   └── test_resin_solvent.py
│   ├── test_numerics/
│   │   ├── __init__.py
│   │   ├── test_derivatives.py
│   │   └── test_positivity.py
│   ├── test_thickness/
│   │   ├── __init__.py
│   │   └── test_flux.py
│   ├── test_concentration/
│   │   ├── __init__.py
│   │   └── test_concentration.py
│   └── test_lubrication/
│       ├── __init__.py
│       ├── test_conservation.py
│       └── test_regression.py
│
└── output/                             # gitignore
    ├── results/
    └── plots/
```

### 14.1 モジュール依存関係

```
lubrication（オーケストレーター）
  ├─→ thickness            （パターンB: ∂h/∂t）
  ├─→ concentration        （パターンB: ∂c/∂t）
  ├─→ material_properties  （パターンA: σ,µ,D,χs）
  └─→ numerics             （パターンA: grid, 微分, positivity, QUICK）

thickness      ─→ material_properties, numerics
concentration  ─→ material_properties, numerics
```

依存は必ず `public.py` 経由。`thickness.solver` が `material_properties.resin_solvent`
を直接 import してはならない（`material_properties.public` 経由、または Protocol 注入）。
時間発展モジュールは `protocols.py` に物性／数値供給インターフェースを定義し、
solver はその Protocol 型を引数で受け取る（DI）。これによりテストで Mock 注入できる。

## 15. 実装順序（この順に1ファイルずつ。各ファイル完成後にテストを通す）

1. `modules/__init__.py`
2. `modules/material_properties/constants.py`
3. `modules/material_properties/resin_solvent.py`
4. `modules/material_properties/public.py`
5. `tests/test_material_properties/test_resin_solvent.py` ← ここで一度検証
6. `modules/numerics/grid.py`
7. `modules/numerics/derivatives.py`
8. `modules/numerics/positivity.py`
9. `modules/numerics/quick.py`
10. `modules/numerics/public.py`
11. `tests/test_numerics/*` ← 微分演算子の収束次数を確認
12. `modules/thickness/{config,protocols}.py`
13. `modules/thickness/solver.py`
14. `modules/thickness/public.py`
15. `tests/test_thickness/test_flux.py`
16. `modules/concentration/{config,protocols,solver,public}.py`
17. `tests/test_concentration/*`
18. `modules/lubrication/config.py`
19. `modules/lubrication/initial.py`
20. `modules/lubrication/{linsolve,jacobian,implicit}.py`
21. `modules/lubrication/{solver,protocols,public}.py`
22. `tests/test_lubrication/*`
23. `views/io.py`, `views/plotting.py`
24. `figures/*`
25. `run.py`, `Dockerfile`, `docker-compose.yml`, `Makefile`, `pyproject.toml`

### 15.1 段階的検証方針

完全陰解法は最大の難所。まず **半陰（Laplace項のみ陰・他を陽）＋ N_r=300** で
定性挙動（単一ビード→分離→内側移動）を出してから、完全陰解法・positivity・QUICK を
追加して定量一致（τ, A∝h^1.9）を詰める。`lubrication/config.py` に
`solver_mode: Literal["semi_implicit", "full_implicit"]` を持たせ切替可能にする。

## 16. 環境・ツール規約

- Python 3.12
- 依存: numpy, scipy（sparse, BiCGStab, ILU）, pydantic v2, matplotlib, h5py（任意）, pytest
- パッケージ管理は pyproject.toml。**YAML 設定ファイルは作らない**（Part I §6）。
- Docker: `python:3.12-slim` ベース。同一イメージで test / simulate / figures を切替。
- 単位は SI（m, s, kg, Pa）で統一。表示時のみ µm/mm/s に変換（views 内で）。
- 乱数・並列は使わない（決定論的・単一プロセスで再現性優先）。

## 17. エージェントへの作業指示（プロジェクト固有の補足）

- 数式を実装したら、対応する論文の式番号をコメントで明記する（例: `# 式(11) Laplace term`）。
- 物理量には必ず単位をコメントで添える。
- 各モジュール完成時に対応テストを書き、`pytest` が緑になることを確認してから次へ進む。
- 不明な離散化の細部（QUICK の境界処理、ヤコビアンの端点行など）は、推測で埋めず
  選択肢を提示して確認を求める。
