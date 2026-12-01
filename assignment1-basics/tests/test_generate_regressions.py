"""Regression tests for generation, kept separate from the course-provided
test_model.py (which needs binary fixtures we do not ship).

They build a tiny model in-process, so they run anywhere torch is installed.
"""
import torch

from cs336_basics.module import TransformerLM


class _RecordingTokenizer:
    """Duck-typed stand-in: generate_text only needs encode/decode/special_tokens."""

    special_tokens = ["<|endoftext|>"]

    def __init__(self, prompt_ids=(1, 2, 3)):
        self.prompt_ids = list(prompt_ids)
        self.decoded = None

    def encode(self, text):
        return list(self.prompt_ids)

    def decode(self, ids):
        self.decoded = list(ids)
        return "decoded"


def _small_model(context_length):
    torch.manual_seed(0)
    return TransformerLM(
        vocab_size=64,
        context_length=context_length,
        d_model=16,
        num_layers=1,
        num_heads=2,
        d_ff=32,
        rope_theta=10000.0,
    ).eval()


def test_generate_text_runs_past_context_length():
    """RoPE only builds position vectors up to context_length, so feeding the
    whole history used to raise IndexError as soon as prompt + generated
    reached context_length."""
    model = _small_model(context_length=8)
    tok = _RecordingTokenizer()
    model.generate_text("hi", tok, max_token=12, temprature=1.0)
    assert len(tok.decoded) == 3 + 12


def test_generate_text_accepts_prompt_longer_than_context():
    """A prompt that already exceeds the window must be cropped, not rejected."""
    model = _small_model(context_length=8)
    tok = _RecordingTokenizer(prompt_ids=range(1, 21))
    model.generate_text("long prompt", tok, max_token=4, temprature=1.0)
    assert len(tok.decoded) == 20 + 4


def test_generate_text_with_both_filters_appends_one_token_per_step():
    """top_p and top_k are sequential filters; passing both must not append
    two tokens per step (the old two-independent-ifs bug)."""
    model = _small_model(context_length=8)
    tok = _RecordingTokenizer()
    model.generate_text("hi", tok, max_token=5, temprature=1.0, top_p=0.9, top_k=10)
    assert len(tok.decoded) == 3 + 5
