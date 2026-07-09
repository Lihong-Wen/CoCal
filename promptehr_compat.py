"""
PromptEHR <-> modern-transformers compatibility shims (DOCUMENTED, minimal).

WHY: promptehr 0.0.6's generate() body was written against transformers' OLD
generation API (<=4.19), but its import version-guard (`if __version__ <= '4.19.0'`,
a buggy string compare) only lets the package IMPORT on transformers >=4.25, which
REFACTORED that API. So predict()/generate() works on NO stock transformers.

We pin transformers==4.25.1 (bart-base loads from cache, training works natively)
and shim ONLY the generation-API CALL SIGNATURES that changed between <=4.19 and
4.25. The sampling ALGORITHM and model are untouched -> the synthetic records are
PromptEHR's, not ours. Call apply_promptehr_compat() once before .predict().
"""
import torch
from transformers.generation.utils import GenerationMixin

_applied = False


def apply_promptehr_compat():
    global _applied
    if _applied:
        return

    # shim 1: _expand_inputs_for_generation became a @staticmethod with signature
    # (expand_size, is_encoder_decoder, input_ids, **kw) in 4.25; promptehr calls it
    # instance-style (input_ids, expand_size=, is_encoder_decoder=, **kw). Remap args.
    _real_expand = GenerationMixin._expand_inputs_for_generation   # staticmethod -> plain fn via class access
    def _expand_compat(*args, **kwargs):
        args = list(args)
        if args and torch.is_tensor(args[0]):
            kwargs.setdefault("input_ids", args[0]); args = args[1:]
        if args and isinstance(args[0], int):
            kwargs.setdefault("expand_size", args[0]); args = args[1:]
        return _real_expand(
            expand_size=kwargs.pop("expand_size", 1),
            is_encoder_decoder=kwargs.pop("is_encoder_decoder", False),
            input_ids=kwargs.pop("input_ids", None),
            **kwargs,
        )
    GenerationMixin._expand_inputs_for_generation = staticmethod(_expand_compat)

    _applied = True
    return _applied
