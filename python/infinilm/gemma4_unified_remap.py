"""Checkpoint remapping rules for the encoder-free Gemma 4 Unified model.

Kept dependency-free (tensor math is injected) so the mapping can be unit
tested on a machine without infinicore/torch.  ``modeling_utils`` supplies the
real infinicore-backed ``add_one`` / ``scale`` callables at load time.

Four rules specific to the Gemma family / encoder-free layout:
  1. RMSNorm weights stored as ``w-1`` are restored with ``+1`` -- but only for
     norms that carry a scale; ``v_norm`` and the multimodal
     ``embedding_pre_projection_norm`` are scale-free and have no weight.
  2. Token embeddings are scaled by ``sqrt(hidden_size)``; the tied lm_head
     must use the *unscaled* copy.
  3. KV-shared layers have no k/v projections; ``attention_k_eq_v`` layers
     have no v_proj.  Such keys are absent from the checkpoint and must not be
     invented by the remapper.
  4. Everything else is passed through unchanged.
"""

import math

# Norm suffixes whose weights are stored as (w - 1) and must be restored.
_W1_NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".pre_feedforward_layernorm.weight",
    ".post_feedforward_layernorm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
    ".model.norm.weight",
    "model.norm.weight",
)

# Scale-free norms: their weights (if present) must NOT be shifted.
_SCALE_FREE_SUFFIXES = (
    ".self_attn.v_norm.weight",
    "embedding_pre_projection_norm.weight",
    "multimodal_embedder.embedding_pre_projection_norm.weight",
)

_EMBED_KEYS = (
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
)


def classify_key(key, config=None):
    """Return one of: 'w1', 'scale_emb', 'scale_free', 'keep'.

    ``scale_free`` keys are kept but explicitly excluded from the ``+1`` rule.
    KV-shared / k_eq_v *missing* weights are handled by key-set validation,
    not by producing placeholder keys here.
    """
    if any(key.endswith(suffix) for suffix in _SCALE_FREE_SUFFIXES):
        return "scale_free"
    if any(key.endswith(suffix) for suffix in _W1_NORM_SUFFIXES):
        return "w1"
    if key in _EMBED_KEYS:
        return "scale_emb"
    return "keep"


def expected_hidden_size(config):
    """Resolve the text hidden size from a (possibly nested) config."""
    if config is None:
        return None
    text = config.get("text_config", config) if isinstance(config, dict) else None
    if not isinstance(text, dict):
        return None
    hidden = text.get("hidden_size")
    return int(hidden) if isinstance(hidden, int) and hidden > 0 else None


def remap(state_dict, config=None, *, add_one=None, scale=None):
    """Apply the Gemma 4 Unified remapping rules in place on a key/value dict.

    ``add_one(tensor)`` and ``scale(tensor, factor)`` are injectable so this
    function stays testable without a tensor backend.  Defaults are resolved
    lazily from infinicore-compatible tensor protocols (``+ 1`` / ``* f``).
    """
    if add_one is None:
        add_one = lambda tensor: tensor + 1  # noqa: E731
    if scale is None:
        scale = lambda tensor, factor: tensor * factor  # noqa: E731

    hidden = expected_hidden_size(config)
    factor = math.sqrt(hidden) if hidden is not None else None

    result = {}
    for key, tensor in state_dict.items():
        kind = classify_key(key, config)
        if kind == "w1":
            result[key] = add_one(tensor)
        elif kind == "scale_emb":
            if factor is None:
                raise ValueError(
                    f"Cannot scale `{key}` without a hidden_size in config"
                )
            result[key] = scale(tensor, factor)
        else:
            result[key] = tensor
    return result


def validate_key_set(
    model_keys, checkpoint_keys, *, kv_shared_layers=(), k_eq_v_layers=()
):
    """Check strict-load key agreement, allowing documented absences.

    Returns ``(missing, unexpected)``.  ``missing`` are model keys absent from
    the checkpoint; entries belonging to KV-shared or k_eq_v layers are
    expected absences and are filtered out.
    """

    def _layer_index(key):
        import re

        match = re.search(r"layers\.(\d+)\.", key)
        return int(match.group(1)) if match else None

    expected_absent = set()
    for idx in kv_shared_layers:
        expected_absent.add(
            f"model.language_model.layers.{idx}.self_attn.k_proj.weight"
        )
        expected_absent.add(
            f"model.language_model.layers.{idx}.self_attn.v_proj.weight"
        )
    for idx in k_eq_v_layers:
        expected_absent.add(
            f"model.language_model.layers.{idx}.self_attn.v_proj.weight"
        )

    checkpoint = set(checkpoint_keys)
    missing = sorted(
        key
        for key in model_keys
        if key not in checkpoint and key not in expected_absent
    )
    unexpected = sorted(key for key in checkpoint if key not in set(model_keys))
    return missing, unexpected
