"""Parameter and buffer names and shapes are frozen: checkpoints from the grid must keep loading.

tests/fixtures/state_dict_keys.json pins them for three model shapes. To regenerate it after a
deliberate model change: python tests/test_state_dict.py
"""
import json
from pathlib import Path

import pytest

from model import TinyLM
from tasks import VOCAB_SIZE

FIXTURE = Path(__file__).parent / "fixtures" / "state_dict_keys.json"
CONFIGS = {  # headline G=1 and G=64, and the E3 shape
    "H1_dk64_G1": dict(n_heads=1, d_k=64, G=1),
    "H1_dk64_G64": dict(n_heads=1, d_k=64, G=64),
    "H4_dk32_G4": dict(n_heads=4, d_k=32, G=4),
}


def state_dict_shapes(n_heads, d_k, G):
    model = TinyLM(vocab_size=VOCAB_SIZE, d_model=128, n_heads=n_heads, d_k=d_k, d_v=d_k, G=G)
    return [[name, list(t.shape)] for name, t in model.state_dict().items()]


@pytest.mark.parametrize("name", list(CONFIGS))
def test_state_dict_matches_fixture(name):
    assert state_dict_shapes(**CONFIGS[name]) == json.loads(FIXTURE.read_text())[name]


if __name__ == "__main__":
    blocks = []  # one parameter per line
    for name, c in CONFIGS.items():
        rows = ",\n".join(f"    {json.dumps(entry)}" for entry in state_dict_shapes(**c))
        blocks.append(f'  "{name}": [\n{rows}\n  ]')
    FIXTURE.write_text("{\n" + ",\n".join(blocks) + "\n}\n")
    print(f"wrote {FIXTURE}")
