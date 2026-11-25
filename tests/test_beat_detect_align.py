import pytest
import media.beat_detect_align as mod

CASES = [
    ("detect_per_segment", (1,)),
    ("hop_conversion_check", (1,)),
    ("separate_sources", (1,)),
    ("track_local_offset", (1,)),
    ("cache_by_hash", (1,)),
    ("listen_after_align", (1,)),
    ("load", (1,)),
    ("detect", (1,)),
    ("align", (1,)),
    ("export", (1,)),
    ("validate_beat", (1,)),
    ("metrics", (1,)),
    ("audit", (1,)),
    ("fallback", (1,)),
    ("determinism", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
