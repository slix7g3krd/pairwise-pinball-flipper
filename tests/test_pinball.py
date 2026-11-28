import pytest
import game.pinball as mod

CASES = [
    ("pin_flipper_sweep", (1,)),
    ("pin_ball_generation", (1,)),
    ("pin_mode_barrier", (1,)),
    ("pin_tilt_quantize", (1,)),
    ("pin_bonus_seed", (1,)),
    ("pin_switch_order", (1,)),
    ("pin_table_graph", (1,)),
    ("load_pinball", (1,)),
    ("build_pinball", (1,)),
    ("step_pinball", (1,)),
    ("validate_pinball", (1,)),
    ("metrics_pinball", (1,)),
    ("audit_pinball", (1,)),
    ("fallback_pinball", (1,)),
    ("determinism_pinball", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
