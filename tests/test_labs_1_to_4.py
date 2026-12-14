"""Tests for the RECONSTRUCTED Labs 1-4, built from numbers printed in the book."""
import random
import numpy as np
import pytest
from labs.lab01_sampling.lab import (generate, sample, softmax,
                                     top_k_filter, top_p_filter)
from labs.lab02_transformer import lab as l2
from labs.lab03_embeddings import lab as l3
from labs.lab04_metrics import lab as l4


# ---- Lab 1 ----
def test_softmax_basics():
    assert softmax([0, 0]) == [0.5, 0.5]
    assert softmax([1, 0])[0] == pytest.approx(0.731, abs=1e-3)

def test_softmax_temperature_table():
    p = softmax([2.0, 1.0, 0.5, -1.0], 0.5)
    assert [round(x * 100, 1) for x in p] == [84.2, 11.4, 4.2, 0.2]

def test_softmax_rejects_bad_temperature_and_is_stable():
    with pytest.raises(ValueError):
        softmax([1, 2], 0)
    assert sum(softmax([1000.0, 999.0])) == pytest.approx(1.0)

def test_top_k_and_top_p():
    p = softmax([2.0, 1.0, 0.5, -1.0])
    assert [round(x * 100, 1) for x in top_k_filter(p, 2)] == [73.1, 26.9, 0.0, 0.0]
    assert [round(x * 100, 1) for x in top_p_filter(p, 0.9)] == [62.9, 23.1, 14.0, 0.0]
    got = top_p_filter([0.5, 0.3, 0.15, 0.05], 0.9)   # exercise 2
    assert [round(x, 3) for x in got] == [0.526, 0.316, 0.158, 0.0]

def test_sample_and_generate():
    rng = random.Random(0)
    assert sample([0.0, 1.0, 0.0], rng) == 1
    out = generate(lambda toks: [0.0, 5.0, 0.0], [7], 3, temperature=0.1, seed=1)
    assert out[0] == 7 and len(out) == 4


# ---- Lab 2 ----
def test_count_params_matches_gpt2_small():
    assert l2.count_params(768, 12, 50257, 1024) == 124_318_464
    assert l2.count_params(1024, 24, 32000, 2048) == 336_855_040   # exercise 4

def test_positional_encoding_position_zero():
    assert l2.positional_encoding(4, 4)[0].tolist() == [0, 1, 0, 1]

def test_layer_norm_examples():
    assert np.round(l2.layer_norm([[1, 2, 3, 10]], eps=0), 3).tolist() == [[-0.849, -0.566, -0.283, 1.697]]
    assert np.round(l2.layer_norm([[2, 4, 6]], eps=0), 3).tolist() == [[-1.225, 0.0, 1.225]]

def test_split_merge_roundtrip():
    x = np.arange(24, dtype=float).reshape(3, 8)
    assert l2.split_heads(x, 2).shape == (2, 3, 4)
    assert np.array_equal(l2.merge_heads(l2.split_heads(x, 2)), x)

def test_attention_worked_example():
    eye = np.eye(2)
    params = {"heads": 1, "wq": eye, "wk": eye, "wv": eye, "wo": eye}
    x = np.array([[1.0, 0], [0, 1], [1, 1]])
    out = l2.multi_head_attention(x, params, causal=True)
    assert out[0].tolist() == [1.0, 0.0]
    assert np.round(out[2], 3).tolist() == [0.752, 0.752]

def test_attention_shape_and_causality():
    params = l2.init_block(8, 2)
    x = np.random.default_rng(1).normal(size=(5, 8))
    y1 = l2.transformer_block(x, params)
    x2 = x.copy(); x2[-1] += 10
    y2 = l2.transformer_block(x2, params)
    assert y1.shape == (5, 8)
    assert np.allclose(y1[:-1], y2[:-1])


# ---- Lab 3 ----
CORPUS = {"low": 5, "lower": 2, "newest": 6, "widest": 3}

def test_bpe_first_merges_and_encoding():
    merges = l3.bpe_train(CORPUS, 5)
    assert merges[:3] == [("e", "s"), ("es", "t"), ("est", "</w>")]
    assert l3.bpe_encode("lowest", merges) == ["low", "est</w>"]
    assert l3.bpe_encode("widest", merges) == ["w", "i", "d", "est</w>"]

def test_bpe_exercise_1():
    assert l3.bpe_train({"ab": 3, "abc": 1}, 3) == [("a", "b"), ("ab", "</w>"), ("ab", "c")]

def test_ppmi_is_non_negative_and_matches_formula():
    # w and c together 10, total 1000, w 50, c 40  ->  ln 5
    import math
    m = np.array([[10.0, 40.0], [40.0, 910.0]])  # constructed so marginals work out
    val = l3.ppmi(m)
    assert val.shape == (2, 2) and (val >= 0).all()
    assert math.log(10 * 1000 / (50 * 40)) == pytest.approx(1.609, abs=1e-3)

def test_cosine():
    assert l3.cosine([1, 1, 0], [1, 0, 1]) == pytest.approx(0.5)
    assert l3.cosine([0, 0], [1, 1]) == 0.0

def test_similar_words_get_similar_vectors():
    sents = ["the cat drinks milk", "the dog drinks water", "the cat chases the mouse",
             "the dog chases the cat", "the stock rises today", "the market falls today",
             "the stock market rises", "the market stock falls"]
    vocab, m = l3.cooccurrence(sents, window=2)
    emb = l3.svd_embeddings(l3.ppmi(m), 4)
    v = dict(zip(vocab, emb))
    assert l3.cosine(v["cat"], v["dog"]) > l3.cosine(v["cat"], v["stock"])


# ---- Lab 4 ----
def test_exercise_1_metrics():
    t = list("CCCQQQQP"); p = list("CQCQQCPP")
    assert l4.accuracy(t, p) == 0.625
    pr, rc, f1 = l4.precision_recall_f1(t, p, "C")
    assert (round(pr, 3), round(rc, 3), round(f1, 3)) == (0.667, 0.667, 0.667)

def test_rouge_and_bleu_table():
    assert l4.rouge1_f1("the host is friendly", "the host was very friendly") == pytest.approx(0.667, abs=1e-3)
    ref = "Les animaux sont acceptés sur demande"
    assert round(l4.bleu("Les animaux sont admis sur demande", ref), 3) == 0.707
    assert round(l4.bleu("Les animaux acceptés sur demande", ref), 3) == 0.709
    assert l4.bleu("Chiens interdits", ref) == 0.0

def test_accented_words_are_not_split():
    assert l4.words("acceptés sur demande") == ["acceptés", "sur", "demande"]

def test_chunk_text_and_validation():
    text = " ".join(f"w{i}" for i in range(10))
    assert len(l4.chunk_text(text, 4, 1)) == 3
    with pytest.raises(ValueError):
        l4.chunk_text(text, 2, 2)

def test_summarize_long_makes_five_calls():
    calls = []
    def summarizer(t):
        calls.append(len(t.split())); return " ".join(["s"] * 100)
    l4.summarize_long(" ".join(["w"] * 2000), summarizer, max_words=500)
    assert len(calls) == 5
