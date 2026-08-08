from vocabulary import UNK_TOKEN


class BackoffModel:
    def __init__(self, trigram_smoother, bigram_smoother, unigram_smoother):
        self.trigram = trigram_smoother
        self.bigram = bigram_smoother
        self.unigram = unigram_smoother

    def predict_probability(self, w1, w2, word, smoothing: bool = True):
        """
        Computes P(word | w1, w2) via backoff.

        Backoff order:
            1. trigram context (w1, w2) -> word, if ever observed
            2. bigram context  (w2,)    -> word, if ever observed
            3. unigram                  -> word, if ever observed
            4. otherwise, treat as <UNK>

        Returns:
            (probability: float, level_used: str) where level_used is
            one of "trigram", "bigram", "unigram", "unknown".
        """
        trigram_context = (w1, w2)
        if self.trigram.model.count(trigram_context, word) > 0:
            return self.trigram.probability(trigram_context, word, smoothing), "trigram"

        bigram_context = (w2,)
        if self.bigram.model.count(bigram_context, word) > 0:
            return self.bigram.probability(bigram_context, word, smoothing), "bigram"

        if self.unigram.model.count((), word) > 0:
            return self.unigram.probability((), word, smoothing), "unigram"

        if word == UNK_TOKEN:
            return self.unigram.probability((), UNK_TOKEN, smoothing), "unknown"

        return 0.0, "unknown"

    def best_next_word(self, w1, w2, candidates, smoothing: bool = True):
        best_word, best_p, best_level = None, -1.0, None
        for word in candidates:
            p, level = self.predict_probability(w1, w2, word, smoothing)
            if p > best_p:
                best_word, best_p, best_level = word, p, level
        return best_word, best_p, best_level

    def top_k_next_words(self, w1, w2, candidates, k: int = 5, smoothing: bool = True):
        scored = [
            (word, *self.predict_probability(w1, w2, word, smoothing))
            for word in candidates
        ]
        scored.sort(key=lambda triple: triple[1], reverse=True)
        return scored[:k]
