import re


class ScreenplayPreprocessor:
    """
    Cleans raw screenplay text into dialogue-only text.
    """

    SCENE_HEADING_KEYWORDS = (
        "INT.",
        "EXT.",
        "INT ",
        "EXT ",
        "INT/EXT",
        "I/E",
        "CUT TO",
        "DISSOLVE",
        "FADE IN",
        "FADE OUT",
        "FADE TO",
        "SMASH CUT",
        "MATCH CUT",
        "CONTINUED",
        "FLASHBACK",
        "MONTAGE",
        "TITLE CARD",
        "END OF",
        "THE END",
    )

    def __init__(self, raw_text: str):
        self.raw_text = raw_text

    def is_scene_heading(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        upper = stripped.upper()
        return any(upper.startswith(kw) for kw in self.SCENE_HEADING_KEYWORDS)

    def is_character_cue(self, line: str) -> bool:
        """
        True-> standalone character name
        """
        stripped = line.strip()
        if not stripped:
            return False
        cue_body = re.sub(r"\(.*?\)", "", stripped).strip()
        if not cue_body:
            return False
        if cue_body.upper() != cue_body:
            return False
        if not re.match(r"^[A-Z0-9.'\-]+(\s[A-Z0-9.'\-]+)*$", cue_body):
            return False
        if len(cue_body.split()) > 5:
            return False
        return True

    def remove_parentheticals(self, line: str) -> str:
        """Strips--> (smiling)."""
        return re.sub(r"\(.*?\)", " ", line)

    def clean(self) -> str:
        """
        Runs the full cleaning pipeline.

        Steps:
            1. Drop scene headings / transitions.
            2. Drop standalone character-cue lines.
            3. Strip parenthetical actor directions from remaining
               lines (these sit alongside dialogue, e.g.
               "(smiling) I'm home.").
            4. Join surviving lines into a single block of dialogue.
            5. Lowercase everything.
            6. Collapse repeated whitespace.

        Returns:
            A single cleaned string containing only spoken dialogue.
        """
        dialogue_lines = []

        for line in self.raw_text.splitlines():
            if self.is_scene_heading(line):
                continue
            if self.is_character_cue(line):
                continue

            cleaned = self.remove_parentheticals(line).strip()
            if not cleaned:
                continue

            dialogue_lines.append(cleaned)

        text = " ".join(dialogue_lines)
        text = text.lower()
        text = re.sub(r"\s+", " ", text).strip()
        return text


def load_corpus(filepath: str) -> str:
    """Reads a text file from disk and returns its raw contents."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()
