from collections import Counter, defaultdict


class NGramModel:
    def __init__(self, sentences, n: int):
        self.n = n
        self.context_counts = defaultdict(Counter)
        self.total_ngrams = 0
        self.vocab = set()
        self.build(sentences)

    def build(self, sentences):
        for sent in sentences:
            self.vocab.update(sent)
            for i in range(len(sent)):
                if self.n == 1:
                    context, word = (), sent[i]
                else:
                    if i < self.n - 1:
                        continue
                    context = tuple(sent[i - (self.n - 1) : i])
                    word = sent[i]
                self.context_counts[context][word] += 1
                self.total_ngrams += 1

    def count(self, context, word) -> int:
        return self.context_counts.get(context, Counter()).get(word, 0)

    def context_total(self, context) -> int:
        return sum(self.context_counts.get(context, Counter()).values())

    def raw_probability(self, context, word) -> float:
        total = self.context_total(context)
        if total == 0:
            return 0.0
        return self.count(context, word) / total

    def top_ngrams(self, k: int = 20):
        all_ngrams = Counter()
        for context, counter in self.context_counts.items():
            for word, c in counter.items():
                all_ngrams[context + (word,)] = c
        return all_ngrams.most_common(k)

    def num_ngram_types(self) -> int:
        return sum(len(c) for c in self.context_counts.values())
