import pytest
from infinilm import _core as core
from infinilm.infer_engine import InferEngine, GenerationConfig

class TokenEngine:
    enable_paged_attn = False
    has_mamba_cache = False
    eos_token_id = [99]
    def __init__(self, steps):
        self.steps = steps
        self.calls = []
    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return core.from_list(self.steps[len(self.calls)-1], dtype=core.int64)

def run(steps, *, eos=None, stop=True):
    engine = TokenEngine(steps)
    cfg = GenerationConfig(max_new_tokens=len(steps), top_k=1,
                           stop_on_eos=stop, eos_token_id=eos)
    output = InferEngine.generate(engine,
        core.from_list([[1,2,3]]*len(steps[0]), dtype=core.int64), cfg)
    return engine, [t.to_numpy().reshape(-1).tolist() for t in output]

def test_single_eos_stops_without_an_extra_forward():
    engine, output = run([[7],[99],[8]])
    assert output == [[7],[99]] and len(engine.calls)==2

def test_batch_keeps_ended_rows_at_eos_until_every_request_finishes():
    engine, output = run([[99,7],[8,9],[10,99],[11,12]])
    assert output == [[99,7],[99,9],[99,99]]
    assert len(engine.calls)==3
    assert engine.calls[2]['input_ids'].to_numpy().tolist()==[[99],[9]]
    assert engine.calls[2]['block_tables'].to_numpy().tolist()==[[0],[1]]

def test_simultaneous_batch_eos_stops_immediately():
    engine, output = run([[99,99],[7,8]])
    assert output == [[99,99]] and len(engine.calls)==1

def test_explicit_eos_overrides_model_default():
    engine, output = run([[99],[9],[7]], eos=[9])
    assert output == [[99],[9]] and len(engine.calls)==2

def test_empty_eos_override_disables_model_default():
    engine, output = run([[99],[7]], eos=[])
    assert output == [[99],[7]]

def test_eos_zero_and_multiple_ids_retain_each_rows_terminal_token():
    engine, output = run([[0,7],[8,9],[10,11]], eos=[0,9])
    assert output == [[0,7],[0,9]] and len(engine.calls)==2

def test_disabled_stopping_preserves_fixed_length_diagnostic_mode():
    engine, output = run([[99,7],[8,99],[9,10]], stop=False)
    assert output == [[99,7],[8,99],[9,10]] and len(engine.calls)==3

def test_no_eos_reaches_token_limit():
    engine, output = run([[7,8],[9,10]])
    assert output == [[7,8],[9,10]] and len(engine.calls)==2
