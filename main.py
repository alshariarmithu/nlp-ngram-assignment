import os
import sys

from preprocess import ScreenplayPreprocessor, load_corpus
from tokenizer import tokenize_corpus, word_tokenize
from vocabulary import Vocabulary, UNK_TOKEN
from ngram import NGramModel
from smoothing import LaplaceSmoother
from utils import print_header, print_table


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
        self.prediction_candidates = [
            word
            for word in self.vocab_words
            if word not in {"<s>", "</s>", UNK_TOKEN}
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
    
    #converts the input into tokens first.
    def tokens_for_prediction(self, text: str):
        tokens = word_tokenize(text)
        return [word if word in self.vocab else UNK_TOKEN for word in tokens]

    #building the context for n-order gram.
    def context_for_order(self, tokens, order: int):
        if order == 1:
            return ()

        needed = order - 1
        context = tokens[-needed:]
        if len(context) < needed:
            context = ["<s>"] * (needed - len(context)) + context
        return tuple(context)

    #best available n-oder-model finding out
    def best_available_order(self, tokens, n: int):
        for order in range(n, 0, -1):
            context = self.context_for_order(tokens, order)
            next_words = self.models[order].context_counts.get(context, {})
            
            has_real_continuation = any(
                word in self.prediction_candidates for word in next_words
            )
            if order == 1 or has_real_continuation:
                return order, context
        return 1, ()

    def top_k_next_words(self, tokens, n: int, top_k: int = 5):
        order, context = self.best_available_order(tokens, n)
        smoother = self.smoothers[order]
        level = self.ngram_label(order)

        scored = [
            (word, smoother.probability(context, word), level)
            for word in self.prediction_candidates
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def prediction_result(self, text: str, n: int, num_words: int = 1, top_k: int = 5):
        if n < 1 or n > MAX_N:
            return {"error": f"n must be between 1 and {MAX_N}."}

        if num_words < 1:
            return {"error": "Number of words to predict must be at least 1."}

        tokens = self.tokens_for_prediction(text)
        if not tokens:
            return {"error": "Please enter at least one word."}

        generated = []
        working_tokens = tokens[:]
        last_top = []

        for _ in range(num_words):
            last_top = self.top_k_next_words(working_tokens, n, top_k)
            if not last_top:
                break

            best_word, _, _ = last_top[0]
            generated.append(best_word)
            working_tokens.append(best_word)

        predicted_text = " ".join(generated)
        full_text = f"{text} {predicted_text}".strip()

        return {
            "input": text,
            "n": n,
            "num_words": num_words,
            "predicted_text": predicted_text,
            "full_text": full_text,
            "top_predictions": [
                {"word": word, "probability": probability, "level": level}
                for word, probability, level in last_top
            ],
        }

    def predict_next_words(
        self, text: str, n: int, num_words: int = 1, top_k: int = 5
    ):
        print_header("Next Word Prediction")
        result = self.prediction_result(text, n, num_words, top_k)
        if "error" in result:
            print(result["error"])
            return

        print(f"Input: {result['input']}")
        print(f"Selected n-gram order: {result['n']}")
        print(f"Predicted next word(s): {result['predicted_text']}")
        print(f"Full text: {result['full_text']}")

        print_header(f"Top {top_k} Predictions for Final Step")
        print_table(
            [
                (
                    item["word"],
                    f"{item['probability']:.6f} ({item['level']})",
                )
                for item in result["top_predictions"]
            ],
            headers=("Word", "Probability (Model Used)"),
        )


def print_menu():
    print(f"""
--------------------------------------------------
 N-GRAM NEXT WORD PREDICTOR
--------------------------------------------------
 1. Predict next word(s)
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
            text = input("Type a word or phrase: ").strip()
            raw_n = input(f"Select n for n-gram (1-{MAX_N}): ").strip()
            raw_count = input("How many next words to predict: ").strip()

            n = int(raw_n) if raw_n.isdigit() else 3
            num_words = int(raw_count) if raw_count.isdigit() else 1
            app.predict_next_words(text, n=n, num_words=num_words)
        elif choice == "0":
            print("Goodbye.")
            break
        else:
            print("Invalid option, try again.")


if __name__ == "__main__":
    main()
