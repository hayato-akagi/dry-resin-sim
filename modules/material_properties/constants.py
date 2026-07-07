from dataclasses import dataclass

__all__ = ["PhysicalConstants", "get_default_constants"]


@dataclass(frozen=True)
class PhysicalConstants:
    """Table I の物理定数（SI 単位系）。

    全フィールドは frozen で不変。
    注: M_r, M_s は論文では g/mol 表記だが、SI 統一のため kg/mol で保持する。
        χ_s の計算では M_s/M_r の比のみ現れるため数値結果は等価。
    """

    rho_r: float = 1171.0    # 樹脂密度 [kg/m³]
    rho_s: float = 863.0     # 溶媒密度 [kg/m³]
    c_b: float = 0.5         # 参照濃度（体積分率）[-]
    sigma0: float = 30.2e-3  # 表面張力 @ c=c_b [N/m]
    sigma_c: float = 17.4e-3 # ∂σ/∂c [N/m]
    mu0: float = 111.9e-3    # 粘度 @ c=c_b [Pa·s]
    K_mu: float = 19.1       # 粘度の濃度指数 [-]
    D0: float = 9.8e-11      # 拡散係数 @ c=c_b [m²/s]
    K_D: float = 6.9         # 拡散係数の濃度指数 [-]
    E0: float = 3.4e-8       # 純溶媒蒸発速度 [m/s]
    M_r: float = 2.234       # 樹脂モル質量 [kg/mol]  (= 2234 g/mol)
    M_s: float = 0.106       # 溶媒モル質量 [kg/mol]  (= 106  g/mol)
    R: float = 75e-3         # 基板半径 [m]


def get_default_constants() -> PhysicalConstants:
    """Table I の規定値を持つ PhysicalConstants を返す。"""
    return PhysicalConstants()
