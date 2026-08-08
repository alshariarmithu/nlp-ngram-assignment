from collections import Counter

UNK_TOKEN = "<UNK>"


class Vocabulary:

    def __init__(self, tokenized_sentences, min_count: int = 2):
        self.min_count = min_count

        self.raw_counts = Counter()
        for sent in tokenized_sentences:
            self.raw_counts.update(sent)

        self.known_words = {
            w
            for w, c in self.raw_counts.items()
            if c >= min_count or w in ("<s>", "</s>")
        }
        self.known_words.add(UNK_TOKEN)

        self.sentences_with_unk = [
            self.replace_unk(sent) for sent in tokenized_sentences
        ]

        self.word_counts = Counter()
        for sent in self.sentences_with_unk:
            self.word_counts.update(sent)

    def replace_unk(self, sentence):
        return [w if w in self.known_words else UNK_TOKEN for w in sentence]

    def total_words(self) -> int:
        return sum(self.word_counts.values())

    def size(self) -> int:
        return len(self.word_counts)

    def top_n(self, n: int = 30):
        return self.word_counts.most_common(n)

    def __contains__(self, word) -> bool:
        return word in self.word_counts
