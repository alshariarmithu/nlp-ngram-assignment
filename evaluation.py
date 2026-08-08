"""
evaluation.py
=============
Train/test splitting and perplexity computation for evaluating each
n-gram model on held-out data.
"""

import math
import random


def train_test_split(sentences, train_ratio: float = 0.8, seed: int = 42):
    """
    Splits tokenized sentences into training/testing sets.

    Args:
        sentences: List[List[str]].
        train_ratio: fraction of sentences to use for training.
        seed: fixed seed so the split is reproducible.

    Returns:
        (train_sentences, test_sentences)
    """
    shuffled = sentences[:]
    random.Random(seed).shuffle(shuffled)
    split_point = int(len(shuffled) * train_ratio)
    return shuffled[:split_point], shuffled[split_point:]


def sentence_log_probability(
    sentence, order: int, smoother, backoff_model=None, smoothing: bool = True
) -> float:
    """
    Computes the natural-log probability of one tokenized sentence
    under the given n-gram order.

    Args:
        sentence: token list including <s> / </s>.
        order: 1 (unigram), 2 (bigram), or 3 (trigram).
        smoother: LaplaceSmoother for that order (used unless a
            backoff_model is also supplied for order == 3).
        backoff_model: optional BackoffModel, used only when order == 3.
    """
    log_prob = 0.0
    for i in range(len(sentence)):
        if order == 1:
            context, word = (), sentence[i]
            p = smoother.probability(context, word, smoothing)
        elif order == 2:
            if i == 0:
                continue
            context, word = (sentence[i - 1],), sentence[i]
            p = smoother.probability(context, word, smoothing)
        else:  # order 3
            if i < 2:
                continue
            w1, w2, word = sentence[i - 2], sentence[i - 1], sentence[i]
            if backoff_model is not None:
                p, _ = backoff_model.predict_probability(w1, w2, word, smoothing)
            else:
                p = smoother.probability((w1, w2), word, smoothing)

        if p <= 0:
            p = 1e-12  # numerical floor: avoids log(0) for zero-probability events
        log_prob += math.log(p)
    return log_prob


def perplexity(
    sentences, order: int, smoother, backoff_model=None, smoothing: bool = True
) -> float:
    """
    Computes corpus-level perplexity:

        PP = exp( -(1/N) * sum(log P(sentence)) )

    where N is the total number of scored tokens across all sentences
    (boundary tokens excluded from the count where they are skipped
    as contexts, consistent with `sentence_log_probability`).
    """
    total_log_prob = 0.0
    total_tokens = 0

    for sent in sentences:
        total_log_prob += sentence_log_probability(
            sent, order, smoother, backoff_model, smoothing
        )
        if order == 1:
            total_tokens += len(sent)
        elif order == 2:
            total_tokens += max(len(sent) - 1, 0)
        else:
            total_tokens += max(len(sent) - 2, 0)

    if total_tokens == 0:
        return float("inf")
    avg_log_prob = total_log_prob / total_tokens
    return math.exp(-avg_log_prob)
