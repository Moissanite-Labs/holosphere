# SPDX-License-Identifier: Apache-2.0
"""Configuration class for Caelis-v2 (3-Body Cayley + Zero-Cholesky Faddeev-LeVerrier Model)."""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig


class CaelisV2Config(PretrainedConfig):
    """Configuration for `CaelisV2Model`.

    Directly compounds on `ahrazzle/caelis-v1` (`CaelisConfig`), preserving 100%
    backbone weight compatibility while adding:
      - Zero-Cholesky Faddeev-LeVerrier O(N d^2) resolvent and characteristic invariants
        (eliminating O(N^3) (B,L,L,L) tensors, eigvalsh, and Cholesky rank-deficiency crashes),
      - Exact SO(4) chiral Krylov-Jacobian signed-volume invariants,
      - SU(2) rational Cayley quaternion transport + Schmitt-Cayley hysteresis guard,
      - Pre-edge-to-node structural injection and chorded 3-body closing-edge gating.
    """

    model_type = "caelis_v2"

    def __init__(
        self,
        node_input_dim: int = 12,
        edge_input_dim: int = 9,
        d_model: int = 64,
        d_edge: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 128,
        cayley_rank: int = 4,
        cayley_alpha: float = 0.5,
        num_labels: int = 4,
        use_triangle_lift: bool = True,
        use_geometric_cayley_menger: bool = True,
        use_bidirectional_triangles: bool = True,
        use_existential_2hop_lift: bool = True,
        use_node_readout: bool = True,
        norm_eps: float = 1e-6,
        logit_scale_init: float = 4.0,
        cls_scale_init: float = 6.0,
        dropout: float = 0.0,
        fl_lambdas: tuple[float, ...] | list[float] = (1.0, 4.0),
        su2_cayley_h: float = 5.0,
        schmitt_low: float = 0.30,
        schmitt_high: float = 0.80,
        chiral_scale: float = 150.0,
        use_pre_edge_inject: bool = True,
        use_chorded_triangle: bool = True,
        use_fl_resolvent_head: bool = True,
        use_su2_transport: bool = True,
        use_v2_residual_gate: bool = True,
        v2_gate_hidden: int = 32,
        ancestry_parent: str = "ahrazzle/caelis-v1",
        architectures: list[str] | None = None,
        auto_map: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        if d_model <= 0 or (d_model & (d_model - 1)) != 0 or d_model % 4 != 0:
            raise ValueError(f"d_model must be a power of 2 divisible by 4, got {d_model}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if d_edge <= 0 or (d_edge & (d_edge - 1)) != 0:
            raise ValueError(f"d_edge must be a positive power of 2, got {d_edge}")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if cayley_rank < 1 or 2 * cayley_rank > d_model:
            raise ValueError(f"cayley_rank ({cayley_rank}) must satisfy 1 <= 2*rank <= d_model ({d_model})")
        if schmitt_low >= schmitt_high:
            raise ValueError(f"schmitt_low ({schmitt_low}) must be < schmitt_high ({schmitt_high})")
        if su2_cayley_h <= 0.0:
            raise ValueError(f"su2_cayley_h must be > 0, got {su2_cayley_h}")
        lambdas = [float(x) for x in fl_lambdas]
        if not lambdas or any(x <= 0.0 for x in lambdas):
            raise ValueError(f"fl_lambdas must contain strictly positive floats, got {fl_lambdas}")

        if architectures is None:
            architectures = ["CaelisV2Model"]
        if auto_map is None:
            auto_map = {
                "AutoConfig": "configuration_caelis_v2.CaelisV2Config",
                "AutoModel": "modeling_caelis_v2.CaelisV2Model",
            }

        super().__init__(
            architectures=architectures,
            auto_map=auto_map,
            **kwargs,
        )
        self.node_input_dim = int(node_input_dim)
        self.edge_input_dim = int(edge_input_dim)
        self.d_model = int(d_model)
        self.d_edge = int(d_edge)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.cayley_rank = int(cayley_rank)
        self.cayley_alpha = float(cayley_alpha)
        self.num_labels = int(num_labels)
        self.use_triangle_lift = bool(use_triangle_lift)
        self.use_geometric_cayley_menger = bool(use_geometric_cayley_menger)
        self.use_bidirectional_triangles = bool(use_bidirectional_triangles)
        self.use_existential_2hop_lift = bool(use_existential_2hop_lift)
        self.use_node_readout = bool(use_node_readout)
        self.norm_eps = float(norm_eps)
        self.logit_scale_init = float(logit_scale_init)
        self.cls_scale_init = float(cls_scale_init)
        self.dropout = float(dropout)
        self.fl_lambdas = lambdas
        self.su2_cayley_h = float(su2_cayley_h)
        self.schmitt_low = float(schmitt_low)
        self.schmitt_high = float(schmitt_high)
        self.chiral_scale = float(chiral_scale)
        self.use_pre_edge_inject = bool(use_pre_edge_inject)
        self.use_chorded_triangle = bool(use_chorded_triangle)
        self.use_fl_resolvent_head = bool(use_fl_resolvent_head)
        self.use_su2_transport = bool(use_su2_transport)
        self.use_v2_residual_gate = bool(use_v2_residual_gate)
        self.v2_gate_hidden = int(v2_gate_hidden)
        self.ancestry_parent = str(ancestry_parent)


CaelisV2Config.register_for_auto_class()

__all__ = ["CaelisV2Config"]
