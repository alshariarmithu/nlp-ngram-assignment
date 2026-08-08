# N-Gram Sentence Generator

A from-scratch n-gram language model that generates a sentence continuation from
a user-supplied starting phrase. It preprocesses a screenplay corpus, tokenizes
it, builds a vocabulary with `<UNK>` handling, trains every model from 1-gram to
6-gram, applies Laplace (add-one) smoothing, and backs off to a lower order when
the selected context is unseen.

The application is intentionally focused on one task:

> Type some starting words, choose `n`, and let the model generate the rest of
> the sentence one word at a time.

`n` is supported from `1` through `6` (`MAX_N` in [main.py](main.py#L12)).

It runs both as a terminal program and as a Flask web app.

## Features

- Cleans screenplay-style text down to dialogue only.
- Splits the corpus into sentences and words, with `<s>` / `</s>` boundaries.
- Builds a vocabulary and replaces rare words with `<UNK>`.
- Trains 1-gram through 6-gram models from the same generic `NGramModel` class.
- Applies Laplace add-one smoothing.
- Backs off from the selected order down to unigram when a context has no
  usable continuation.
- Generates greedily, word by word, until `</s>` is produced or the word limit
  is reached.
- Maps out-of-vocabulary input words to `<UNK>` so any input is accepted.
- Same engine drives both the terminal menu and the Flask UI.

## Project Structure

```text
Assignment/
|
|-- corpus/
|   |-- godfather.txt       # Default corpus (~204 KB of screenplay text)
|
|-- templates/
|   |-- index.html          # Flask page template
|
|-- static/
|   |-- styles.css          # Web UI styling
|
|-- main.py                 # Pipeline + generation engine + terminal menu
|-- app.py                  # Flask web UI entrypoint
|-- preprocess.py           # Screenplay cleaning
|-- tokenizer.py            # Sentence and word tokenization
|-- vocabulary.py           # Vocabulary building and <UNK> replacement
|-- ngram.py                # Generic n-gram counting model
|-- smoothing.py            # Laplace smoothing
|-- utils.py                # Console header helper
|
|-- NLP_NGram_Language_Model_Sentence_Generator.ipynb   # Standalone lab notebook
|-- requirements.txt
|-- README.md
```

`main.py` owns the whole application. `app.py` imports the exact same
`NGramLanguageModelApp` class, so the terminal and the web UI always produce
identical results for identical input.

## Requirements

- Python 3.8 or newer
- Flask (for the web UI)
- Optional: `nltk` (better sentence splitting)

```bash
pip install -r requirements.txt
```

[tokenizer.py](tokenizer.py#L11-L23) tries NLTK's `sent_tokenize` first. If NLTK
is missing, or the Punkt data was never downloaded, it silently falls back to a
built-in regex splitter, so the project runs with Flask alone.

## How to Run the Web UI

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5001
```

Note the port is **5001**, not the Flask default of 5000
([app.py:59](app.py#L59)). The reloader is disabled so the corpus and all six
models are trained only once at startup.

The page shows:

- starting-words textarea
- `n` value (1-6) and maximum word count (1-50)
- the generated sentence
- selected `n`, max words, and a status of **Complete** (stopped at `</s>`) or
  **Limited** (hit the word cap)
- vocabulary size and total token count
- the number of distinct n-gram types trained per order

## How to Run the Terminal UI

```bash
python main.py
```

Defaults to `corpus/godfather.txt`. To use another corpus:

```bash
python main.py path/to/your_corpus.txt
```

### Terminal Menu

```text
--------------------------------------------------
 N-GRAM SENTENCE GENERATOR
--------------------------------------------------
 1. Generate a sentence
 0. Exit

 n can be any value from 1 to 6
--------------------------------------------------
```

### Example Session

```text
Choose an option: 1
Type starting word(s): michael is
Select n for n-gram (1-6): 5
Maximum words to generate: 12
```

Real output on the bundled corpus:

```text
===================
Sentence Generation
===================
Input: michael is
Selected n-gram order: 5
Generated continuation: alone in the bedroom
Generated sentence: michael is alone in the bedroom
```

If the input is non-numeric, `n` falls back to `3` and the word limit to `30`.

---

# Complete Flow

Two phases: a **build phase** that runs once at startup, and a **generation
phase** that runs per request.

```text
                         BUILD PHASE (once)

  corpus/godfather.txt
          |
          v  load_corpus()                              preprocess.py
  raw screenplay text
          |
          v  ScreenplayPreprocessor.clean()             preprocess.py
  lowercased dialogue-only text          -> 162,882 characters
          |
          v  tokenize_corpus()                          tokenizer.py
  [["<s>","michael","is",...,"</s>"], ...]  -> 3,281 sentences
          |
          v  Vocabulary(min_count=2)                    vocabulary.py
  same sentences, rare words -> <UNK>     -> 36,354 tokens / 1,995 types
          |
          v  NGramModel(sentences, n) for n = 1..6      ngram.py
  6 count tables: context -> Counter(next word)
          |
          v  LaplaceSmoother(model, vocab_size)         smoothing.py
  6 smoothers ready


                      GENERATION PHASE (per request)

  user text + n + max_words
          |
          v  tokens_for_generation()      OOV words -> <UNK>
          |
          +--------------------> loop up to max_words times
          |                              |
          |                              v  best_available_order()
          |                       try order n, n-1, ... 1
          |                       stop at the first context that has
          |                       a real continuation (backoff)
          |                              |
          |                              v  context_for_order()
          |                       last n-1 tokens, left-padded with <s>
          |                              |
          |                              v  best_next_word()
          |                       argmax over candidate words of
          |                       LaplaceSmoother.probability(context, word)
          |                              |
          |                              v
          |                       word == "</s>" ?  --yes--> stop, Complete
          |                              | no
          |                              v
          |                       append word to output AND to context tokens
          |                              |
          +------------------------------+
                                         |
                                         v
                       {generated_text, full_text, stopped_by_end}
                                         |
                        +----------------+----------------+
                        v                                 v
                 terminal printout                  index.html render
```

## Build Phase, step by step

Everything below happens inside
[`NGramLanguageModelApp.build_pipeline()`](main.py#L21-L52), called from
`__init__`. In the web app this happens once, at import time, before the first
HTTP request.

### 1. Load the corpus

[`load_corpus()`](preprocess.py#L100-L103) reads the file as UTF-8 with
`errors="ignore"` so a stray byte cannot crash startup.

### 2. Clean the screenplay

[`ScreenplayPreprocessor.clean()`](preprocess.py#L63-L97) walks the raw text
line by line and:

1. Drops **scene headings and transitions** — lines starting with `INT.`,
   `EXT.`, `CUT TO`, `DISSOLVE`, `FADE IN`, `MONTAGE`, `THE END`, and similar.
2. Drops **standalone character cues** — short all-caps lines like
   `MICHAEL` or `DON CORLEONE (CONT'D)`.
3. Strips **parenthetical directions** such as `(smiling)` from surviving lines.
4. Joins what is left into one block, lowercases it, and collapses whitespace.

Result on the bundled corpus: 162,882 characters of dialogue.

### 3. Tokenize

[`tokenize_corpus()`](tokenizer.py#L34-L40) splits the block into sentences
(NLTK Punkt, or the regex fallback), then splits each sentence into words with
`[a-z0-9]+(?:'[a-z]+)?` — which keeps contractions like `don't` intact and drops
all punctuation. Each sentence is then wrapped by
[`add_boundaries()`](tokenizer.py#L30-L31):

```python
["<s>", "michael", "is", "alone", "</s>"]
```

Result: 3,281 tokenized sentences.

### 4. Build the vocabulary

[`Vocabulary`](vocabulary.py#L6-L43) counts every token, keeps words seen at
least `min_count = 2` times (plus `<s>` and `</s>` unconditionally), and rebuilds
every sentence with unknown words replaced by `<UNK>`. It then recounts on the
`<UNK>`-substituted sentences, so `word_counts` reflects exactly what the models
will be trained on.

Result: 36,354 tokens across 1,995 vocabulary types.

`main.py` also derives `generation_candidates` — the vocabulary minus `<s>` and
`<UNK>`. This is the pool the generator is allowed to emit, which is why the
output never contains a start marker or an unknown-word placeholder. `</s>` is
deliberately left in the pool, because emitting it is how the model signals "the
sentence is finished."

### 5. Train all six models

For each `n` in 1..6, one [`NGramModel`](ngram.py#L4-L33) is built. It stores:

```text
context tuple -> Counter of next words
```

For a trigram model:

```text
("the", "old") -> {"man": 3, "house": 1}
```

For a unigram model the context is the empty tuple `()`, so all counts live
under a single key. Because each sentence is counted independently, no n-gram
ever spans a sentence boundary. Type counts on the bundled corpus:

| Order | Name    | Distinct n-gram types |
| ----- | ------- | --------------------- |
| 1     | Unigram | 1,995                 |
| 2     | Bigram  | 15,466                |
| 3     | Trigram | 24,698                |
| 4     | 4-gram  | 25,373                |
| 5     | 5-gram  | 23,127                |
| 6     | 6-gram  | 20,380                |

The rise then fall is the sparsity effect: past order 4 the corpus stops
supplying enough repeated context for new distinct n-grams to accumulate.

### 6. Wrap each model in a smoother

Each `NGramModel` gets a [`LaplaceSmoother`](smoothing.py) holding a reference
to the model and the vocabulary size. No probabilities are precomputed — they
are calculated on demand during generation.

## Generation Phase, step by step

Entry point:
[`generate_sentence_result(text, n, max_words)`](main.py#L93-L129). Both the
terminal (`generate_sentence`, which just prints the result) and Flask call it.

### 1. Validate

`n` outside 1-6, a word limit below 1, or an empty input each return an
`{"error": ...}` dictionary. The Flask template renders that into a red message
box instead of a result.

### 2. Tokenize the user input

[`tokens_for_generation()`](main.py#L58-L60) applies the *same* `word_tokenize`
used on the corpus, then maps any word outside the vocabulary to `<UNK>`. So a
typo or an unseen name does not crash — it becomes `<UNK>` and the model
predicts from whatever contexts `<UNK>` appears in.

### 3. Pick the working order — this is the backoff step

[`best_available_order()`](main.py#L72-L82) walks `order = n, n-1, ..., 1`. For
each order it builds that order's context and checks whether the trained model
has ever seen it followed by a **real** candidate word (something in
`generation_candidates`). The first order that passes wins. Order 1 always
passes, so the search is guaranteed to terminate.

```text
n = 6  ->  6-gram -> 5-gram -> 4-gram -> trigram -> bigram -> unigram
```

The backoff is re-evaluated **before every single generated word**, not once per
request. A run can start at 5-gram, drop to trigram mid-sentence when the
context goes cold, and climb back to 5-gram once the newly generated words form
a context the model has seen.

### 4. Build the context

[`context_for_order()`](main.py#L62-L70) takes the last `order - 1` tokens. If
there are not enough, it left-pads with `<s>`, which matches how the training
sentences were padded — so a one-word input at `n = 4` looks to the model exactly
like a sentence-initial position:

```text
input "michael", n = 4  ->  context ("<s>", "<s>", "michael")
```

At `order = 1` the context is the empty tuple, and generation reduces to picking
the globally most frequent candidate word.

### 5. Score and pick the next word

[`best_next_word()`](main.py#L84-L91) takes the argmax of
`smoother.probability(context, word)` over every candidate word:

```text
P(word | context) = (count(context, word) + 1) / (count(context) + vocab_size)
```

Selection is **greedy and deterministic** — the single highest-probability word,
never a sample. The same input always yields the same sentence.

### 6. Loop or stop

The chosen word is appended both to the output and to the working token list, so
it becomes part of the context for the next step. The loop ends when:

- the model emits `</s>` — the sentence finished naturally, `stopped_by_end` is
  `True`, and the UI shows **Complete**; or
- `max_words` words have been produced — `stopped_by_end` is `False` and the UI
  shows **Limited**.

`</s>` is never included in the output text.

### 7. Return and render

The result dictionary is:

```python
{
  "input": "michael is",
  "n": 5,
  "max_words": 12,
  "generated_text": "alone in the bedroom",
  "full_text": "michael is alone in the bedroom",
  "stopped_by_end": True,
}
```

`full_text` prepends the user's **original** text, not the `<UNK>`-substituted
tokens, so what the user typed is echoed back verbatim. The terminal prints
these fields; [templates/index.html](templates/index.html) renders them as the
generated sentence plus the details row.

## Design Notes

- **Laplace smoothing** guarantees every candidate word has non-zero
  probability, so the argmax is always defined even for a context whose counter
  is empty. Since the denominator is constant for a fixed context, the argmax is
  effectively the highest-count continuation, with add-one only mattering when
  every count is zero.
- **Backoff and smoothing solve different problems.** Smoothing prevents zero
  probabilities; backoff prevents *uninformative* ones. Without backoff, an
  unseen 6-gram context would make every word equally likely and generation
  would collapse to an arbitrary word.
- **Higher `n` is not automatically better.** It is more context-specific but
  far sparser, so it backs off more often. On this corpus `n = 3` to `n = 5`
  gives the most natural output.
- **Greedy decoding can loop.** Because selection is deterministic, a context
  that maps back onto itself will repeat until `max_words` is hit. That is the
  main reason for the word cap.
- Larger corpora produce noticeably better continuations at high `n`.

## Companion Notebook

`NLP_NGram_Language_Model_Sentence_Generator.ipynb` is a **standalone** lab
notebook, not part of the Flask/CLI application. It re-implements the pipeline
in a single linear flow, with some deliberate differences:

| | Application (`main.py`) | Notebook |
| --- | --- | --- |
| Smoothing | Add-one (Laplace), fixed | Add-k, `k` chosen by the user |
| Unknown input words | Mapped to `<UNK>` | Corrected via Levenshtein edit distance |
| `n` | 1-6, all orders trained | Single user-chosen `n >= 2` |
| Backoff | Yes, per word | No — stops if the context is unseen |
| Start markers | Padded as needed at generation time | `n-1` markers baked into each sentence |
| Corpus file | `corpus/godfather.txt` | `corpus.txt` in the notebook's directory |
| Scoring | Probability argmax | Log-probability argmax (equivalent) |

To run it, place a `corpus.txt` next to the notebook and execute the cells in
order; it will prompt for `n`, `k`, and the starting words.
