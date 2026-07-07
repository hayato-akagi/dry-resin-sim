"""concentration ソルバー固有の設定。"""

from pydantic import BaseModel, Field

__all__ = ["ConcentrationConfig"]


class ConcentrationConfig(BaseModel):
    """concentration ソルバーの数値安定性パラメータ。

    h_floor: h で除算するとき、ゼロ除算を防ぐための最小膜厚 [m]。
             接触線近傍（h→0）でソース項・対流項が発散するのを抑制する。
    """

    h_floor: float = Field(default=1.0e-9, gt=0.0)  # 最小膜厚 [m]（h0 の ~3e-5 倍）
