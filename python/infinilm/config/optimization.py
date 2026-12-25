from dataclasses import dataclass, field, fields


@dataclass(frozen=True, kw_only=True)
class OptimizationConfig:
    """Per-engine overrides. None preserves the checkpoint or model default."""

    tp_parallel_lm_head: bool | None = field(
        default=None,
        metadata={
            "help": "Shard the LM head across TP ranks. Default: use the model setting, otherwise off."
        },
    )
    pack_gdn_input_projections: bool | None = field(
        default=None,
        metadata={"help": "Pack GDN input projections into a single matrix."},
    )
    gdn_fused_output_gate: bool | None = field(
        default=None, metadata={"help": "Fuse GDN output normalization and gating."}
    )
    fuse_shared_expert_into_routed: bool | None = field(
        default=None,
        metadata={
            "help": "Route the shared expert with the selected experts when supported."
        },
    )
    moe_fused_decode: bool | None = field(
        default=None,
        metadata={"help": "Use fused MoE decode for eligible small batches."},
    )

    def __post_init__(self):
        for option in fields(self):
            value = getattr(self, option.name)
            if value is not None and type(value) is not bool:
                raise TypeError(f"{option.name} must be a bool or None")

    def overrides(self) -> dict[str, bool]:
        """Return only explicitly selected switches, including False."""
        return {key: value for key, value in vars(self).items() if value is not None}
