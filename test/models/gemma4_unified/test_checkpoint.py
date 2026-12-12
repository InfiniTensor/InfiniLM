# -*- coding: utf-8 -*-
"""gemma4_unified checkpoint loading and remap tests (official sections 13.1 /
16.3).

- Original checkpoint keys/shapes are read from the safetensors headers
  (without torch);
- The session engine has already performed strict weight loading: the
  framework enforces missing=0 / unexpected=0 at load time, and any violation
  fails this file (fixture error);
- Asserts the model key set == checkpoint key set + {lm_head.weight} (tied;
  the checkpoint does not contain that tensor), with every shape matching;
- Asserts all weight tensors reside on the target device (device assertion -
  no operator-level CPU fallback, section 16.3).
"""

import _gemma4_unified_test_utils as utils


def test_checkpoint_keys_and_shapes(gemma4_engine):
    model_dir = gemma4_engine.model_dir
    checkpoint = utils.read_safetensors_header_keys(model_dir)
    assert checkpoint, "the checkpoint tensor list is empty"

    engine = utils.assert_runs_on_device(gemma4_engine)
    keys = engine.state_dict_keyname()

    # The tied lm_head is not in the checkpoint file; the python loader fills
    # it per the tie rule (section 13.1)
    expected_keys = set(checkpoint) | {"lm_head.weight"}
    actual_keys = set(keys)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    assert not missing, f"model is missing checkpoint keys (first 10): {missing[:10]}"
    assert not unexpected, (
        f"model has keys outside the list (first 10): {unexpected[:10]}"
    )

    state_dict = engine.state_dict()[0]
    assert set(state_dict) == expected_keys

    # Shape-by-shape comparison (fully exact at TP=1)
    config = utils.read_json(model_dir, "config.json")
    text = utils.text_config_of(config)
    lm_head_shape = [int(text["vocab_size"]), int(text["hidden_size"])]

    from infinilm import _core as infinicore

    mismatched = []
    for name, weight in state_dict.items():
        actual_shape = [int(dim) for dim in infinicore.Tensor(weight).shape]
        expected_shape = (
            checkpoint[name]["shape"] if name in checkpoint else lm_head_shape
        )
        if actual_shape != expected_shape:
            mismatched.append((name, actual_shape, expected_shape))
    assert not mismatched, (
        f"{len(mismatched)} shape mismatches (first 5): {mismatched[:5]}"
    )


def test_tied_word_embeddings(gemma4_engine):
    config = utils.read_json(gemma4_engine.model_dir, "config.json")
    text = utils.text_config_of(config)
    assert bool(text.get("tie_word_embeddings")) is True, (
        "the official gemma4_unified must use tied word embeddings"
    )

    checkpoint = utils.read_safetensors_header_keys(gemma4_engine.model_dir)
    assert "lm_head.weight" not in checkpoint, (
        "the checkpoint must not contain lm_head.weight (filled by the tie)"
    )
    assert "model.language_model.embed_tokens.weight" in checkpoint

    keys = set(gemma4_engine.llm.engine.model_runner.model_engine.state_dict_keyname())
    assert "lm_head.weight" in keys
    assert "model.language_model.embed_tokens.weight" in keys


def test_all_weights_on_device(gemma4_engine):
    """Device assertion: all weights reside on the target device (evidence of
    no CPU residency / no CPU fallback, section 16.3)."""
    engine = utils.assert_runs_on_device(gemma4_engine)
    state_dict = engine.state_dict()[0]

    from infinilm import _core as infinicore

    devices = {infinicore.Tensor(weight).device.type for weight in state_dict.values()}
    assert devices == {gemma4_engine.device}, (
        f"weight tensors exist outside the target device: devices={sorted(devices)}, "
        f"expected {{{gemma4_engine.device!r}}}"
    )
