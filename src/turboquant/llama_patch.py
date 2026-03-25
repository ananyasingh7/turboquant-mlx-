from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx

_ORIGINAL_LLAMA_CALL = None


def patch_llama_attention() -> None:
    global _ORIGINAL_LLAMA_CALL
    from mlx_lm.models import llama as llama_mod

    if _ORIGINAL_LLAMA_CALL is not None:
        return

    _ORIGINAL_LLAMA_CALL = llama_mod.Attention.__call__

    def _patched_call(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if cache is None or not hasattr(cache, "attend"):
            return _ORIGINAL_LLAMA_CALL(self, x, mask, cache)

        bsz, seqlen, dim = x.shape
        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries = queries.reshape(bsz, seqlen, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(bsz, seqlen, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(bsz, seqlen, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = self.rope(queries, offset=cache.offset)
        keys = self.rope(keys, offset=cache.offset)
        cache.update(keys, values)
        output = cache.attend(queries, scale=self.scale, mask=mask)
        output = output.transpose(0, 2, 1, 3).reshape(bsz, seqlen, dim)
        return self.o_proj(output)

    llama_mod.Attention.__call__ = _patched_call


def unpatch_llama_attention() -> None:
    global _ORIGINAL_LLAMA_CALL
    if _ORIGINAL_LLAMA_CALL is None:
        return
    from mlx_lm.models import llama as llama_mod

    llama_mod.Attention.__call__ = _ORIGINAL_LLAMA_CALL
    _ORIGINAL_LLAMA_CALL = None
