"""Parse explicit multiple-choice answers from model output."""

import re


_MARKDOWN_WRAPPERS = ("**", "__", "`", "*", "_")
_ANSWER_LABEL = re.compile(r"(?:final\s+)?answer\s*:$", re.IGNORECASE)
_LETTER = re.compile(r"[A-J]", re.IGNORECASE | re.ASCII)
_BOXED = re.compile(r"\\boxed\s*\{\s*([A-Ja-j])\s*\}")
_MATH_DELIMITERS = ((r"\(", r"\)"), ("$$", "$$"), ("$", "$"))


def _unwrap(text: str, wrappers: tuple[str, ...]) -> str:
    text = text.strip()
    while True:
        for wrapper in wrappers:
            inner = text[len(wrapper):-len(wrapper)]
            if inner and text.startswith(wrapper) and text.endswith(wrapper) and wrapper not in inner:
                text = inner.strip()
                break
        else:
            return text


def _choice(text: str) -> tuple[str | None, bool]:
    text = _unwrap(text, _MARKDOWN_WRAPPERS)
    if _LETTER.fullmatch(text):
        return text.upper(), False
    for left, right in _MATH_DELIMITERS:
        if text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
            break
    match = _BOXED.fullmatch(text)
    return (match[1].upper(), True) if match else (None, False)


def parse(text: str, thinking: bool, options=None) -> str | None:
    """Return an unambiguous choice from A to J, or None.

    Accept a final standalone choice after prose if no other explicit
    choice conflicts. Ignore text inside the thinking block.
    """
    if thinking:
        _, separator, text = text.rpartition("</think>")
        if not separator or "<think>" in text:
            return None

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 3 and lines[0] == lines[-1] == "```":
        lines = lines[1:-1]

    choices = set()
    final = None
    for index, line in enumerate(lines):
        if options and index == len(lines)-1:
            echo = re.fullmatch(r"([A-J])[.] +(.+)", line)
            if echo:
                i = ord(echo[1])-65
                if i >= len(options) or echo[2].strip() != options[i].strip():
                    return None
                line = echo[1]
        explicit = re.fullmatch(
            r"(?i:(?:therefore, +)?(?:the +)?(?:most likely +)?correct (?:option|answer) is) +(.+)", line)
        if explicit:
            line = "Answer: " + explicit[1]
        line = line.removesuffix(".")
        line = re.sub(r"^(?:#{1,6}|>)\s+", "", line)
        line = _unwrap(line, _MARKDOWN_WRAPPERS)
        label, colon, value = line.partition(":")
        labeled = bool(_ANSWER_LABEL.fullmatch(_unwrap(label, _MARKDOWN_WRAPPERS) + colon))
        if colon and not labeled:
            # The colon may be inside the label's emphasis, as in **Answer:** C.
            for wrapper in _MARKDOWN_WRAPPERS:
                if label.startswith(wrapper) and value.startswith(wrapper):
                    labeled = bool(_ANSWER_LABEL.fullmatch(label[len(wrapper):] + colon))
                    if labeled:
                        value = value[len(wrapper):]
                        break
        choice, boxed = _choice(value if labeled else line)
        if labeled and choice is None:
            return None
        if choice:
            choices.add(choice)
        final = choice

    return final if len(choices) == 1 else None
