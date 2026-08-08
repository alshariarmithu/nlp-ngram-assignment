# N-Gram Next Word Predictor

This project is a from-scratch n-gram language model for predicting the next
word or next several words from a user-provided phrase. It preprocesses a text
corpus, builds a vocabulary, trains n-gram models from 1-gram through 6-gram,
applies Laplace smoothing, and uses backoff when a higher-order context is not
available. The predictor can be used from the terminal or through a Flask web UI.

The current application is intentionally focused on one task:

> Enter some words, choose `n` for the n-gram model, and predict the next word(s).

`n` is hardcoded to support values from `1` through `6`.

## Features

- Preprocesses screenplay-style text.
- Tokenizes sentences and words.
- Adds sentence boundary markers.
- Builds a vocabulary with `<UNK>` handling for rare words.
- Trains 1-gram, 2-gram, 3-gram, 4-gram, 5-gram, and 6-gram models.
- Uses Laplace add-one smoothing.
- Lets the user choose any `n` from `1` to `6`.
- Predicts one or more next words.
- Uses general backoff from the selected n-gram order down to unigram.
- Shows the top candidate predictions for the final prediction step.
- Includes a browser UI built with Flask, HTML, and CSS.

## Project Structure

```text
Assignment/
|
|-- corpus/
|   |-- godfather.txt       # Default corpus file
|
|-- main.py                 # Main interactive next-word predictor
|-- app.py                  # Flask web UI entrypoint
|-- preprocess.py           # Cleans screenplay-style text
|-- tokenizer.py            # Sentence and word tokenization
|-- vocabulary.py           # Vocabulary building and <UNK> replacement
|-- ngram.py                # Generic n-gram counting model
|-- smoothing.py            # Laplace smoothing
|-- utils.py                # Console output helpers
|
|-- backoff.py              # Older trigram-specific backoff helper
|-- generator.py            # Older random sentence generation helpers
|-- evaluation.py           # Older perplexity/evaluation helpers
|-- README.md
```

The active predictor is implemented in `main.py`. The other helper files are
kept because they are useful for the broader language-model assignment, but the
current menu only uses prediction.

## Requirements

- Python 3.8 or newer
- Flask for the browser UI
- Optional: `nltk`

The tokenizer tries to use NLTK sentence tokenization if NLTK and its Punkt data
are available. If not, it automatically falls back to a built-in regex sentence
splitter, so the project still runs without installing NLTK.

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run the Web UI

From the project folder:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

The web UI shows:

- input phrase
- selected n-gram value
- number of words to predict
- generated prediction
- full predicted text
- top 5 predictions for the final step
- model and vocabulary statistics

## How to Run the Terminal UI

From the project folder:

```bash
python main.py
```

By default, the app uses:

```text
corpus/godfather.txt
```

You can also pass another corpus file:

```bash
python main.py path/to/your_corpus.txt
```

## Terminal Menu

After loading the corpus and training the models, the program shows:

```text
--------------------------------------------------
 N-GRAM NEXT WORD PREDICTOR
--------------------------------------------------
 1. Predict next word(s)
 0. Exit

 n can be any value from 1 to 6
--------------------------------------------------
```

Choose option `1` to predict.

## Example Interaction

```text
Choose an option: 1
Type a word or phrase: michael is
Select n for n-gram (1-6): 6
How many next words to predict: 5
```

Example output:

```text
Next Word Prediction
Input: michael is
Selected n-gram order: 6
Predicted next word(s): alone in the bedroom he
Full text: michael is alone in the bedroom he

Top 5 Predictions for Final Step
Word    Probability (Model Used)
--------------------------------
he            0.000999 (Trigram)
to            0.000999 (Trigram)
window        0.000999 (Trigram)
phone         0.000999 (Trigram)
the           0.000500 (Trigram)
```

Your exact output may differ depending on the corpus.

## How Prediction Works

The app trains every model from `n = 1` to `n = 6`:

```text
1-gram
2-gram
3-gram
4-gram
5-gram
6-gram
```

When you choose an `n`, the predictor uses the last `n - 1` input words as the
context.

For example, if the input is:

```text
michael is alone
```

and you choose `n = 4`, the model uses:

```text
michael is alone
```

as the context for predicting the next word.

If the input does not contain enough words, the context is padded with `<s>`,
the sentence-start token.

## Backoff

If the selected n-gram context has no real next-word continuation in the corpus,
the app backs off to a smaller model.

For example, if you choose `n = 6`, the app tries:

```text
6-gram -> 5-gram -> 4-gram -> trigram -> bigram -> unigram
```

The output shows which model was finally used:

```text
Probability (Model Used)
0.000999 (Trigram)
```

This means the user selected a higher `n`, but the app had to fall back to the
trigram model for that context.

## Laplace Smoothing

The probability for a candidate word is calculated using add-one smoothing:

```text
P(word | context) = (count(context, word) + 1) / (count(context) + vocabulary_size)
```

This prevents probabilities from becoming zero for unseen candidate words.

The implementation is in:

```text
smoothing.py
```

## Vocabulary and Unknown Words

The vocabulary is built from the corpus after preprocessing and tokenization.
Words with frequency less than `min_count` are replaced with:

```text
<UNK>
```

By default:

```python
min_count = 2
```

Special tokens are not shown as predicted words:

```text
<s>
</s>
<UNK>
```

This keeps the prediction output readable and focused on real words.

## Main Files

### `main.py`

Controls the full application:

- loads the corpus
- cleans and tokenizes text
- builds vocabulary
- trains 1-gram through 6-gram models
- accepts user input
- predicts next words
- prints top predictions

### `ngram.py`

Defines the generic `NGramModel` class. The same class works for any `n`.

It stores counts as:

```text
context -> next word counts
```

For example, in a trigram model:

```text
("the", "old") -> {"man": 3, "house": 1}
```

### `smoothing.py`

Defines `LaplaceSmoother`, which computes smoothed probabilities for a given
model.

### `tokenizer.py`

Splits cleaned text into sentences and words. It also adds:

```text
<s>
</s>
```

around each sentence.

### `vocabulary.py`

Builds word counts and replaces rare words with `<UNK>`.

### `preprocess.py`

Cleans screenplay-style input by removing:

- scene headings
- transition lines
- standalone character cues
- parenthetical actor directions

## Notes

- Larger corpora produce better predictions.
- Higher-order n-grams are more context-specific but also more sparse.
- If a 6-gram context is unseen, backoff helps the model still produce a useful
  prediction.
- The model predicts greedily: for each next word, it chooses the highest
  probability candidate, then uses that word as part of the context for the next
  prediction.
|-- templates/
|   |-- index.html          # Flask page template
|
|-- static/
|   |-- styles.css          # Web UI styling
|
