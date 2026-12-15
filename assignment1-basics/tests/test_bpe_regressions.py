"""Regression tests for the BPE trainer, kept out of the course-supplied
test_train_bpe.py so the provided file still matches the handout byte for byte.

They need no fixtures: each one builds a small corpus in a tmp dir.
"""
from .adapters import run_train_bpe


def test_pretokenization_example_reads_only_when_called(tmp_path):
    from cs336_basics.pretokenization_example import example

    path = tmp_path / "example.txt"
    path.write_bytes(b"one<|endoftext|>two")
    example(str(path), 2)


def _recount_reference(pre_freq, num_merges):
    """Correct BPE by construction: recount every adjacent pair from scratch
    after each merge, so it cannot drift the way incremental bookkeeping can."""
    from collections import Counter

    words = dict(pre_freq)
    merges = []
    for _ in range(num_merges):
        counts = Counter()
        for word, freq in words.items():
            for left, right in zip(word, word[1:]):
                counts[(left, right)] += freq
        if not counts:
            break
        best = max(counts.values())
        pair = max(k for k, v in counts.items() if v == best)
        merges.append(pair)
        merged = {}
        for word, freq in words.items():
            out, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                    out.append(pair[0] + pair[1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            merged[tuple(out)] = merged.get(tuple(out), 0) + freq
        words = merged
    return merges


def test_train_bpe_matches_full_recount(tmp_path):
    """Two merges that end up adjacent share one boundary. Updating only the
    neighbours of each merge decrements that shared pair twice (and picks the
    wrong pair when the neighbour is itself a merged token), so the merge order
    drifts away from a correct BPE after a couple of steps."""
    from cs336_basics.bpe import pretokenize_without_parallelizing

    corpus = (
        "abab abab abab abab abab xxxxxx<|endoftext|>"
        "the quick brown fox jumps over the lazy dog <|endoftext|>"
        "aaaa aaaa aaaa bbbb abababab<|endoftext|>"
    ) * 4
    path = tmp_path / "corpus.txt"
    path.write_text(corpus, encoding="utf-8")
    special = ["<|endoftext|>"]
    num_merges = 40

    pre_freq = pretokenize_without_parallelizing(str(path), special, num_chunk=1)
    _, merges = run_train_bpe(
        input_path=str(path),
        vocab_size=256 + len(special) + num_merges,
        special_tokens=special,
    )
    assert merges == _recount_reference(pre_freq, num_merges)


def test_train_bpe_stops_when_pairs_run_out(tmp_path):
    """A small corpus cannot produce vocab_size - 256 merges. Stopping is fine;
    raising ValueError from max() on an empty table is not."""
    path = tmp_path / "tiny.txt"
    path.write_text("ab ab ab", encoding="utf-8")
    special = ["<|endoftext|>"]
    vocab, merges = run_train_bpe(input_path=str(path), vocab_size=300, special_tokens=special)
    assert len(merges) < 300 - 256
    assert len(vocab) == 256 + len(special) + len(merges)


def test_pretokenize_without_special_tokens_keeps_words(tmp_path):
    """An empty special-token list makes the separator pattern empty, and
    re.split("", chunk) splits between every character."""
    from cs336_basics.bpe import pretokenize_without_parallelizing

    path = tmp_path / "corpus.txt"
    path.write_text("hello world " * 40, encoding="utf-8")
    pre_freq = pretokenize_without_parallelizing(str(path), [], num_chunk=1)
    assert pre_freq
    # Pre-tokens are tuples of single bytes, so a whole word is the long one.
    # Splitting per character would leave nothing longer than one byte.
    assert max(len(word) for word in pre_freq) > 1
