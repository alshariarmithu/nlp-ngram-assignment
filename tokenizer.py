import re

try:
    from nltk.tokenize import sent_tokenize

    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False


def sentence_tokenize(text: str):
    if _NLTK_AVAILABLE:
        try:
            return sent_tokenize(text)
        except LookupError:
            pass  

    sentences = []
    for chunk in re.findall(r"[^.!?]+[.!?]?", text):
        chunk = chunk.strip()
        if chunk:
            sentences.append(chunk)
    return sentences


def word_tokenize(sentence: str):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", sentence.lower())


def add_boundaries(tokens):
    return ["<s>"] + tokens + ["</s>"]


def tokenize_corpus(cleaned_text: str):
    tokenized = []
    for sent in sentence_tokenize(cleaned_text):
        words = word_tokenize(sent)
        if words:
            tokenized.append(add_boundaries(words))
    return tokenized
