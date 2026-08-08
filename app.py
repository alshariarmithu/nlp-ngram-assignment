import os

from flask import Flask, render_template, request

from main import MAX_N, NGramLanguageModelApp


def create_app():
    app = Flask(__name__)
    corpus_path = os.path.join("corpus", "godfather.txt")
    predictor = NGramLanguageModelApp(corpus_path)

    @app.route("/", methods=["GET", "POST"])
    def index():
        result = None
        form = {
            "text": "michael is",
            "n": 3,
            "num_words": 5,
        }

        if request.method == "POST":
            form["text"] = request.form.get("text", "").strip()
            form["n"] = _to_int(request.form.get("n"), default=3)
            form["num_words"] = _to_int(request.form.get("num_words"), default=1)
            result = predictor.prediction_result(
                form["text"],
                n=form["n"],
                num_words=form["num_words"],
                top_k=5,
            )

        return render_template(
            "index.html",
            max_n=MAX_N,
            model_counts={
                n: predictor.models[n].num_ngram_types()
                for n in range(1, MAX_N + 1)
            },
            vocab_size=predictor.vocab.size(),
            total_tokens=predictor.vocab.total_words(),
            result=result,
            form=form,
        )

    return app


def _to_int(value, default: int):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


app = create_app()


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False,port=5001)
