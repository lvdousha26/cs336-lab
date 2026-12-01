import json
import time

from .adapters import run_train_bpe
from .common import FIXTURES_PATH, gpt2_bytes_to_unicode


def test_train_bpe_speed():
    """
    Ensure that BPE training is relatively efficient by measuring training
    time on this small dataset and throwing an error if it takes more than 1.5 seconds.
    This is a pretty generous upper-bound, it takes 0.38 seconds with the
    reference implementation on my laptop. In contrast, the toy implementation
    takes around 3 seconds.
    """
    input_path = FIXTURES_PATH / "corpus.en"
    start_time = time.time()
    _, _ = run_train_bpe(
        input_path=input_path,
        vocab_size=500,
        special_tokens=["<|endoftext|>"],
    )
    end_time = time.time()
    assert end_time - start_time < 1.5


def test_train_bpe():
    input_path = FIXTURES_PATH / "corpus.en"
    vocab, merges = run_train_bpe(
        input_path=input_path,
        vocab_size=500,
        special_tokens=["<|endoftext|>"],
    )

    # Path to the reference tokenizer vocab and merges
    reference_vocab_path = FIXTURES_PATH / "train-bpe-reference-vocab.json"
    reference_merges_path = FIXTURES_PATH / "train-bpe-reference-merges.txt"

    # Compare the learned merges to the expected output merges
    gpt2_byte_decoder = {v: k for k, v in gpt2_bytes_to_unicode().items()}
    with open(reference_merges_path) as f:
        gpt2_reference_merges = [tuple(line.rstrip().split(" ")) for line in f]
        reference_merges = [
            (
                bytes([gpt2_byte_decoder[token] for token in merge_token_1]),
                bytes([gpt2_byte_decoder[token] for token in merge_token_2]),
            )
            for merge_token_1, merge_token_2 in gpt2_reference_merges
        ]
    assert merges == reference_merges

    # Compare the vocab to the expected output vocab
    with open(reference_vocab_path) as f:
        gpt2_reference_vocab = json.load(f)
        reference_vocab = {
            gpt2_vocab_index: bytes([gpt2_byte_decoder[token] for token in gpt2_vocab_item])
            for gpt2_vocab_item, gpt2_vocab_index in gpt2_reference_vocab.items()
        }
    # Rather than checking that the vocabs exactly match (since they could
    # have been constructed differently, we'll make sure that the vocab keys and values match)
    assert set(vocab.keys()) == set(reference_vocab.keys())
    assert set(vocab.values()) == set(reference_vocab.values())


def test_train_bpe_special_tokens(snapshot):
    """
    Ensure that the special tokens are added to the vocabulary and not
    merged with other tokens.
    """
    input_path = FIXTURES_PATH / "tinystories_sample_5M.txt"
    vocab, merges = run_train_bpe(
        input_path=input_path,
        vocab_size=1000,
        special_tokens=["<|endoftext|>"],
    )

    # Check that the special token is not in the vocab
    vocabs_without_specials = [word for word in vocab.values() if word != b"<|endoftext|>"]
    for word_bytes in vocabs_without_specials:
        assert b"<|" not in word_bytes

    snapshot.assert_match(
        {
            "vocab_keys": set(vocab.keys()),
            "vocab_values": set(vocab.values()),
            "merges": merges,
        },
    )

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
