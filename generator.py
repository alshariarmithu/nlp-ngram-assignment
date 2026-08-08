import random


def generate_unigram_sentence(
    unigram_model,
    vocab_words,
    length: int,
    smoothing_model=None,
    smoothing: bool = True,
):
    """
    Samples words independently according to unigram probabilities
    (ignores <s>, since it never appears mid-sentence).
    """
    candidates = [w for w in vocab_words if w != "<s>"]
    weights = [
        (
            smoothing_model.probability((), w, smoothing)
            if smoothing_model
            else unigram_model.raw_probability((), w)
        )
        for w in candidates
    ]

    words = []
    for _ in range(length):
        chosen = random.choices(candidates, weights=weights, k=1)[0]
        if chosen == "</s>":
            break
        words.append(chosen)
    return words


def _sample_next(
    model, context, vocab_words, smoothing_model=None, smoothing: bool = True
):
    """Samples one next word given `context`, weighted by model probability."""
    weights = [
        (
            smoothing_model.probability(context, w, smoothing)
            if smoothing_model
            else model.raw_probability(context, w)
        )
        for w in vocab_words
    ]
    if sum(weights) == 0:
        return "</s>"
    return random.choices(vocab_words, weights=weights, k=1)[0]


def generate_bigram_sentence(
    bigram_model, vocab_words, length: int, smoothing_model=None, smoothing: bool = True
):
    """Generates a sentence word-by-word from bigram probabilities."""
    words = []
    prev = "<s>"
    for _ in range(length):
        nxt = _sample_next(
            bigram_model, (prev,), vocab_words, smoothing_model, smoothing
        )
        if nxt == "</s>":
            break
        words.append(nxt)
        prev = nxt
    return words


def generate_trigram_sentence(
    trigram_model,
    vocab_words,
    length: int,
    smoothing_model=None,
    smoothing: bool = True,
):
    """Generates a sentence word-by-word from trigram probabilities."""
    words = []
    w1, w2 = "<s>", "<s>"
    for _ in range(length):
        nxt = _sample_next(
            trigram_model, (w1, w2), vocab_words, smoothing_model, smoothing
        )
        if nxt == "</s>":
            break
        words.append(nxt)
        w1, w2 = w2, nxt
    return words


def generate_backoff_sentence(
    backoff_model, vocab_words, length: int, smoothing: bool = True
):
    """
    Generates a sentence using the trigram-with-backoff model: at each
    step every candidate word is scored via backoff, and the next word
    is sampled proportionally to those scores.
    """
    candidates = [w for w in vocab_words if w != "<s>"]
    words = []
    w1, w2 = "<s>", "<s>"

    for _ in range(length):
        scored = [
            (w, backoff_model.predict_probability(w1, w2, w, smoothing)[0])
            for w in candidates
        ]
        total = sum(p for _, p in scored)
        if total == 0:
            break
        words_only = [w for w, _ in scored]
        weights = [p for _, p in scored]
        nxt = random.choices(words_only, weights=weights, k=1)[0]
        if nxt == "</s>":
            break
        words.append(nxt)
        w1, w2 = w2, nxt

    return words
