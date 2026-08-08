class LaplaceSmoother:

    def __init__(self, ngram_model, vocab_size: int):
        self.model = ngram_model
        self.vocab_size = vocab_size

    def probability(self, context, word, smoothing: bool = True) -> float:
        if not smoothing:
            return self.model.raw_probability(context, word)

        count = self.model.count(context, word)
        total = self.model.context_total(context)
        return (count + 1) / (total + self.vocab_size)
