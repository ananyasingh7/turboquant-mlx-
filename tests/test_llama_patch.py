import mlx.core as mx
from mlx_lm.models.llama import Attention, ModelArgs

from turboquant.llama_patch import patch_llama_attention, unpatch_llama_attention


class FakeAttendCache:
    def __init__(self):
        self.offset = 0
        self.updated = False

    def update(self, keys, values):
        self.updated = True
        self.offset += keys.shape[-2]

    def attend(self, queries, scale, mask):
        b, h, l, d = queries.shape
        return mx.zeros((b, h, l, d), dtype=queries.dtype)


def test_llama_patch_attend_branch():
    args = ModelArgs(
        model_type="llama",
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=32,
        num_key_value_heads=2,
    )
    attn = Attention(args)
    patch_llama_attention()
    cache = FakeAttendCache()
    x = mx.random.normal((1, 1, 16))
    out = attn(x, cache=cache)
    unpatch_llama_attention()
    assert cache.updated
    assert out.shape == (1, 1, 16)
