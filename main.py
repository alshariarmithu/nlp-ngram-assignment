import os
import sys

from preprocess import ScreenplayPreprocessor, load_corpus
from tokenizer import tokenize_corpus, word_tokenize
from vocabulary import Vocabulary, UNK_TOKEN
from ngram import NGramModel
from smoothing import LaplaceSmoother
from utils import print_header


MAX_N = 6


class NGramLanguageModelApp:
    def __init__(self, corpus_path: str, min_count: int = 2):
        self.corpus_path = corpus_path
        self.min_count = min_count
        self.build_pipeline()

    def build_pipeline(self):
        print_header("Loading Corpus")
        raw = load_corpus(self.corpus_path)
        cleaned = ScreenplayPreprocessor(raw).clean()
        sentences = tokenize_corpus(cleaned)

        print(f"Cleaned corpus length: {len(cleaned)} characters")
        print(f"Total sentences tokenized: {len(sentences)}")

        print_header("Building Vocabulary")
        self.vocab = Vocabulary(sentences, min_count=self.min_count)
        self.sentences = self.vocab.sentences_with_unk
        self.vocab_words = list(self.vocab.word_counts.keys())
        self.generation_candidates = [
            word
            for word in self.vocab_words
            if word not in {"<s>", UNK_TOKEN}
        ]

        print(f"Total word tokens: {self.vocab.total_words()}")
        print(f"Unique vocabulary size: {self.vocab.size()}")

        print_header(f"Training 1-Gram to {MAX_N}-Gram Models")
        self.models = {}
        self.smoothers = {}
        vocab_size = self.vocab.size()

        for n in range(1, MAX_N + 1):
            model = NGramModel(self.sentences, n=n)
            self.models[n] = model
            self.smoothers[n] = LaplaceSmoother(model, vocab_size)
            print(f"{self.ngram_label(n)} types: {model.num_ngram_types()}")

    def ngram_label(self, n: int) -> str:
        names = {1: "Unigram", 2: "Bigram", 3: "Trigram"}
        return names.get(n, f"{n}-gram")
    
    def tokens_for_generation(self, text: str):
        tokens = word_tokenize(text)
        return [word if word in self.vocab else UNK_TOKEN for word in tokens]

    def context_for_order(self, tokens, order: int):
        if order == 1:
            return ()

        needed = order - 1
        context = tokens[-needed:]
        if len(context) < needed:
            context = ["<s>"] * (needed - len(context)) + context
        return tuple(context)

    def best_available_order(self, tokens, n: int):
        for order in range(n, 0, -1):
            context = self.context_for_order(tokens, order)
            next_words = self.models[order].context_counts.get(context, {})

            has_real_continuation = any(
                word in self.generation_candidates for word in next_words
            )
            if order == 1 or has_real_continuation:
                return order, context
        return 1, ()

    def best_next_word(self, tokens, n: int):
        order, context = self.best_available_order(tokens, n)
        smoother = self.smoothers[order]

        return max(
            self.generation_candidates,
            key=lambda word: smoother.probability(context, word),
        )

    def generate_sentence_result(
        self, text: str, n: int, max_words: int = 30
    ):
        if n < 1 or n > MAX_N:
            return {"error": f"n must be between 1 and {MAX_N}."}

        if max_words < 1:
            return {"error": "Maximum generated words must be at least 1."}

        tokens = self.tokens_for_generation(text)
        if not tokens:
            return {"error": "Please enter at least one word."}

        generated = []
        working_tokens = tokens[:]
        stopped_by_end = False

        for _ in range(max_words):
            best_word = self.best_next_word(working_tokens, n)
            if best_word == "</s>":
                stopped_by_end = True
                break

            generated.append(best_word)
            working_tokens.append(best_word)

        generated_text = " ".join(generated)
        full_text = f"{text} {generated_text}".strip()

        return {
            "input": text,
            "n": n,
            "max_words": max_words,
            "generated_text": generated_text,
            "full_text": full_text,
            "stopped_by_end": stopped_by_end,
        }

    def generate_sentence(self, text: str, n: int, max_words: int = 30):
        print_header("Sentence Generation")
        result = self.generate_sentence_result(text, n, max_words)
        if "error" in result:
            print(result["error"])
            return

        print(f"Input: {result['input']}")
        print(f"Selected n-gram order: {result['n']}")
        print(f"Generated continuation: {result['generated_text']}")
        print(f"Generated sentence: {result['full_text']}")


def print_menu():
    print(f"""
--------------------------------------------------
 N-GRAM SENTENCE GENERATOR
--------------------------------------------------
 1. Generate a sentence
 0. Exit

 n can be any value from 1 to {MAX_N}
--------------------------------------------------""")


def main():
    if len(sys.argv) < 2:
        corpus_path = os.path.join("corpus", "godfather.txt")
        print(f"No corpus path given, defaulting to: {corpus_path}")
    else:
        corpus_path = sys.argv[1]

    if not os.path.exists(corpus_path):
        print(f"Corpus file not found: {corpus_path}")
        sys.exit(1)

    app = NGramLanguageModelApp(corpus_path)

    while True:
        print_menu()
        choice = input("Choose an option: ").strip()

        if choice == "1":
            text = input("Type starting word(s): ").strip()
            raw_n = input(f"Select n for n-gram (1-{MAX_N}): ").strip()
            raw_count = input("Maximum words to generate: ").strip()

            n = int(raw_n) if raw_n.isdigit() else 3
            max_words = int(raw_count) if raw_count.isdigit() else 30
            app.generate_sentence(text, n=n, max_words=max_words)
        elif choice == "0":
            print("Exit.")
            break
        else:
            print("Invalid option, try again.")


if __name__ == "__main__":
    main()
