def print_header(title: str):
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def print_table(pairs, headers=("Item", "Count")):
    if not pairs:
        print("(no data)")
        return
    col1 = max(len(str(headers[0])), max(len(str(a)) for a, _ in pairs))
    col2 = max(len(str(headers[1])), max(len(str(b)) for _, b in pairs))
    print(f"{headers[0]:<{col1}}  {headers[1]:>{col2}}")
    print("-" * (col1 + col2 + 2))
    for a, b in pairs:
        print(f"{str(a):<{col1}}  {str(b):>{col2}}")


def format_ngram(ngram_tuple) -> str:
    """Formats an n-gram tuple like ('the', 'godfather') as 'the godfather'."""
    return " ".join(ngram_tuple)
