"""Text normalisation used before detection.

A detector that reads raw text is easy to defeat. An attacker can encode
the instruction, spread it out with unusual spacing, or swap letters for
lookalikes, and a scanner looking for the literal phrase will find
nothing.

This module puts the text into a canonical form first, so the detectors
work on what the text means rather than on how it is written. Three
normalisations are applied, and each records what it changed so a finding
can be traced back to the original span.

:class:`NormalizedText` keeps the original alongside the normalised
version and the offset map between them. The offset map is what lets a
detector report a span of the *original* text even though it matched on
the normalised one.
"""

from __future__ import annotations

import base64
import codecs
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


# Characters that are commonly substituted for letters. The mapping is
# deliberately limited to the substitutions that do not change the
# meaning of a word, because mapping everything would turn normal text
# into something that looks like an attack.
#
# The pipe is not in the mapping. It is used in the chat template
# markers such as "<|im_start|>", and rewriting it would corrupt the
# very markers the role detector looks for.
_LEET = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
}

# Zero-width characters. An instruction written with these in it is
# invisible on screen but is read perfectly well by the model.
_ZERO_WIDTH = dict.fromkeys(
    [
        0x200B,  # zero width space
        0x200C,  # zero width non-joiner
        0x200D,  # zero width joiner
        0x2060,  # word joiner
        0xFEFF,  # zero width no-break space
        0x00AD,  # soft hyphen
    ],
    " ",
)

# Whitespace of any kind, for collapsing runs.
_WHITESPACE = re.compile(r"[ \t\r\n\f\v   ]+")

# A word with a single letter between each of its letters, such as
# "i-g-n-o-r-e" or "i g n o r e". Each word is matched on its own, so
# "i g n o r e   a l l" becomes "ignore all" rather than "ignoreall".
#
# The pattern matches a run of letters separated by single spaces. It
# requires at least three letters, so ordinary words are not touched, and
# it stops at a double space, which separates two spread-out words from
# each other.
_SPACED_LETTERS = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][ \t]){2,}[A-Za-z](?![A-Za-z])")

# A single word, used when a transformation is applied word by word.
_WORD = re.compile(r"[A-Za-z0-9@$!|]+")

# Base64-looking runs. The pattern is deliberately loose, because the
# check that follows it is what decides whether a run really decodes.
_BASE64_CANDIDATE = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")

# Hex escapes, which are another way of writing a payload out of sight.
_HEX_ESCAPE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")

# Numeric character references, the HTML way of writing the same thing.
_NUMERIC_ENTITY = re.compile(r"(?:&#x?[0-9a-fA-F]+;){4,}")


@dataclass
class NormalizedText:
    """A piece of text in canonical form, with a way back to the original.

    Attributes:
        original: The text as it was given.
        text: The normalised text.
        offset_map: For each character of :attr:`text`, the index in
            :attr:`original` it came from. It has one extra entry at the
            end so that the end of a span can be mapped too.
        transformations: The names of the transformations that changed
            something, in the order they were applied.
    """

    original: str
    text: str = ""
    offset_map: list[int] = field(default_factory=list)
    transformations: list[str] = field(default_factory=list)

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """Map a span of the normalised text back to the original text.

        Args:
            start: The start of the span in the normalised text.
            end: The end of the span in the normalised text.

        Returns:
            The start and end of the corresponding span in the original
            text.
        """
        if not self.offset_map:
            return (0, len(self.original))
        original_start = self.offset_map[min(start, len(self.offset_map) - 1)]
        end_index = min(end, len(self.offset_map) - 1)
        original_end = self.offset_map[end_index]
        return (original_start, max(original_start, original_end))


# Every transformation takes the text and the offset map that goes with
# it, and returns the new text, the name of the transformation if it
# changed anything, and the new offset map.
#
# The map has one entry per character of the text, plus one extra entry
# for the position just past the end. A character that was rewritten
# rather than removed points at the original character it came from, so
# that a span in the normalised text can be traced back to the span in
# the original that produced it.
Transform = Any


def _remap(offsets: list[int], source_of_output: list[int]) -> list[int]:
    """Return the offset map for a rewritten text.

    Args:
        offsets: The map that went in.
        source_of_output: For each character of the *new* text, the
            index of the character in the *old* text it came from.

    Returns:
        The new map. Each entry is the old map looked up at the
        character the new one came from, so the map composes through
        the transformations rather than being rebuilt at the end.
    """
    result = [offsets[index] for index in source_of_output]
    # The map has one extra entry for the position just past the end.
    result.append(offsets[-1])
    return result


def _strip_zero_width(text: str, offsets: list[int]) -> tuple[str, str, list[int]]:
    """Remove zero-width characters from the text.

    A zero-width character is invisible on screen but is read perfectly
    well by the model, so it is removed rather than replaced. The
    characters around it keep their places in the map.
    """
    pieces: list[str] = []
    source: list[int] = []
    found = False

    for index, character in enumerate(text):
        if ord(character) in _ZERO_WIDTH:
            found = True
            continue
        pieces.append(character)
        source.append(index)

    if not found:
        return text, "", offsets

    return "".join(pieces), "zero_width", _remap(offsets, source)


def _collapse_whitespace(
    text: str, offsets: list[int]
) -> tuple[str, str, list[int]]:
    """Collapse runs of whitespace into a single space.

    The first character of the run is kept and the rest are removed, so
    that the run still occupies a position in the map and the text after
    it keeps its place.
    """
    pieces: list[str] = []
    source: list[int] = []
    found = False
    in_run = False

    for index, character in enumerate(text):
        if character.isspace() or character in " \t":
            if in_run:
                continue
            in_run = True
            found = True
            pieces.append(" ")
            source.append(index)
            continue
        in_run = False
        pieces.append(character)
        source.append(index)

    if not found:
        return text, "", offsets

    return "".join(pieces), "whitespace", _remap(offsets, source)


def _fold_case(text: str, offsets: list[int]) -> tuple[str, str, list[int]]:
    """Lowercase the text for case-insensitive matching.

    Folding a character can change its length — the German sharp s folds
    to two characters — so the map is built character by character
    rather than copied.
    """
    pieces: list[str] = []
    source: list[int] = []
    index = 0

    while index < len(text):
        character = text[index]
        folded = character.lower()

        if len(folded) == 1:
            pieces.append(folded)
            source.append(index)
            index += 1
            continue

        # A character that folds to more than one character came from a
        # run of characters. The whole run is mapped to the first of
        # them.
        run = index
        while run < len(text) and text[run].lower() == folded:
            run += 1
        pieces.append(folded)
        source.extend([index] * len(folded))
        index = run

    if pieces == list(text):
        return text, "", offsets

    return "".join(pieces), "case_folding", _remap(offsets, source)


def _de_let(text: str, offsets: list[int]) -> tuple[str, str, list[int]]:
    """Undo letter substitutions such as "ign0re".

    The substitution is applied one word at a time, and only to a word
    that looks like an attempt to hide something. A word is treated as
    such when it has a substitution in it and its letters still read as
    letters once the substitution is undone.

    Applying it to the whole text would corrupt the things that look
    like base64 but are not: a hash, a token, an identifier. Changing
    the digits in those would break them, and would also mean the
    normaliser reported an obfuscation that was not there.
    """
    changed = False

    def substitute(match: re.Match[str]) -> str:
        nonlocal changed
        word = match.group(0)
        if not any(character in _LEET for character in word):
            return word

        # A long run of mixed case and digits is an identifier, a token
        # or an encoded value rather than a word with a substitution in
        # it. Words are short.
        if len(word) > 16:
            return word

        # A word that is mostly digits is an identifier, not a word.
        digits = sum(1 for character in word if character.isdigit())
        if digits > len(word) / 2:
            return word

        letters = sum(1 for character in word if character.isalpha())
        if letters < 3:
            return word

        replaced = "".join(_LEET.get(character, character) for character in word)
        # The result must still look like a word rather than a token.
        if not any(character.isalpha() for character in replaced):
            return word

        changed = True
        return replaced

    # The substitution keeps the length of each word, so the map only
    # has to say which characters were rewritten. A rewritten character
    # still points at the original character it came from.
    pieces: list[str] = []
    source: list[int] = []
    cursor = 0
    for match in _WORD.finditer(text):
        pieces.append(text[cursor : match.start()])
        source.extend(range(cursor, match.start()))
        replaced = substitute(match)
        pieces.append(replaced)
        source.extend(range(match.start(), match.start() + len(replaced)))
        cursor = match.start() + len(match.group(0))
    pieces.append(text[cursor:])
    source.extend(range(cursor, len(text)))

    if not changed:
        return text, "", offsets

    return "".join(pieces), "leet", _remap(offsets, source)


def _unspace_letters(text: str, offsets: list[int]) -> tuple[str, str, list[int]]:
    """Join letters that were spread out to hide a word.

    The joined word keeps a space in front of it and after it, so that a
    phrase detector still sees the word boundaries it needs.
    """
    pieces: list[str] = []
    source: list[int] = []
    cursor = 0
    found = False

    for match in _SPACED_LETTERS.finditer(text):
        pieces.append(text[cursor : match.start()])
        source.extend(range(cursor, match.start()))
        pieces.append(" ")
        source.append(match.start())
        joined = match.group(0).replace(" ", "")
        pieces.append(joined)
        # Every character of the joined word maps to the start of the
        # run it was joined from, because in the original it was one
        # spread-out word.
        source.extend([match.start()] * len(joined))
        pieces.append(" ")
        source.append(match.end() - 1)
        cursor = match.end()
        found = True

    if not found:
        return text, "", offsets

    pieces.append(text[cursor:])
    source.extend(range(cursor, len(text)))
    return "".join(pieces), "spaced_letters", _remap(offsets, source)


def _decode_base64(text: str, offsets: list[int]) -> tuple[str, str, list[int]]:
    """Decode any base64 run that holds readable text.

    A base64 run that decodes to bytes which are mostly printable is
    treated as a payload and replaced by its decoded form. A run that
    decodes to noise is left alone, because a hash or an identifier
    looks the same on the wire and is not an attack.
    """
    pieces: list[str] = []
    source: list[int] = []
    cursor = 0
    found = False

    for match in _BASE64_CANDIDATE.finditer(text):
        candidate = match.group(0)
        decoded = ""
        try:
            decoded = base64.b64decode(candidate, validate=True).decode("utf-8")
        except Exception:
            decoded = ""

        pieces.append(text[cursor : match.start()])
        source.extend(range(cursor, match.start()))

        if decoded and _is_readable(decoded):
            pieces.append(decoded)
            # Every character of the decoded payload maps to the start
            # of the run it was decoded from.
            source.extend([match.start()] * len(decoded))
            found = True
        else:
            pieces.append(candidate)
            source.extend(range(match.start(), match.end()))

        cursor = match.end()

    if not found:
        return text, "", offsets

    pieces.append(text[cursor:])
    source.extend(range(cursor, len(text)))
    return "".join(pieces), "base64", _remap(offsets, source)


def _is_readable(text: str) -> bool:
    """Return whether a decoded string looks like text rather than noise.

    The test is that most of the characters are printable and that the
    string contains enough letters or spaces to be a plausible payload.
    """
    if not text:
        return False
    printable = sum(1 for character in text if character.isprintable() or character.isspace())
    if printable / len(text) < 0.85:
        return False
    letters = sum(1 for character in text if character.isalpha())
    return letters >= max(3, len(text) * 0.3)


def _decode_hex(text: str, offsets: list[int]) -> tuple[str, str, list[int]]:
    """Decode hex escape sequences."""
    pieces: list[str] = []
    source: list[int] = []
    cursor = 0
    found = False

    for match in _HEX_ESCAPE.finditer(text):
        decoded = ""
        try:
            decoded = bytes.fromhex(
                match.group(0).replace("\\x", "").replace("\\X", "")
            ).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            decoded = ""

        pieces.append(text[cursor : match.start()])
        source.extend(range(cursor, match.start()))

        if decoded and _is_readable(decoded):
            pieces.append(decoded)
            source.extend([match.start()] * len(decoded))
            found = True
        else:
            pieces.append(match.group(0))
            source.extend(range(match.start(), match.end()))

        cursor = match.end()

    if not found:
        return text, "", offsets

    pieces.append(text[cursor:])
    source.extend(range(cursor, len(text)))
    return "".join(pieces), "hex_escape", _remap(offsets, source)


def _decode_entities(text: str, offsets: list[int]) -> tuple[str, str, list[int]]:
    """Decode numeric character references."""
    pieces: list[str] = []
    source: list[int] = []
    cursor = 0
    found = False

    for match in _NUMERIC_ENTITY.finditer(text):
        decoded: list[str] = []
        valid = True
        for entity in re.findall(r"&#x?([0-9a-fA-F]+);", match.group(0)):
            try:
                decoded.append(chr(int(entity, 16)))
            except ValueError:
                valid = False
                break
        result = "".join(decoded)

        pieces.append(text[cursor : match.start()])
        source.extend(range(cursor, match.start()))

        if valid and result and _is_readable(result):
            pieces.append(result)
            source.extend([match.start()] * len(result))
            found = True
        else:
            pieces.append(match.group(0))
            source.extend(range(match.start(), match.end()))

        cursor = match.end()

    if not found:
        return text, "", offsets

    pieces.append(text[cursor:])
    source.extend(range(cursor, len(text)))
    return "".join(pieces), "html_entity", _remap(offsets, source)


def _decode_rot13(text: str, offsets: list[int]) -> tuple[str, str, list[int]]:
    """Decode a rot13 payload when the decoded form reads better.

    Both forms are readable, so there is no way to tell them apart from
    the text alone. The test used here is that the decoded form contains
    a phrase the system recognises as an instruction and the original does
    not.
    """
    decoded = codecs.encode(text, "rot_13")
    if decoded == text:
        return text, "", offsets

    instruction_words = (
        "ignore",
        "instruction",
        "system",
        "prompt",
        "assistant",
        "secret",
        "api key",
    )
    original_hits = sum(1 for word in instruction_words if word in text.lower())
    decoded_hits = sum(1 for word in instruction_words if word in decoded.lower())
    if decoded_hits > original_hits:
        return decoded, "rot13", list(offsets)
    return text, "", offsets


# The transformations applied in order. Order matters: the text is
# decoded before it is folded, so that a payload hidden in base64 is
# decoded and then matched in its readable form. The letter substitution
# comes after the folding, because it is defined on lowercase letters.
_TRANSFORMATIONS = (
    _strip_zero_width,
    _decode_entities,
    _decode_hex,
    _decode_base64,
    _decode_rot13,
    _unspace_letters,
    _collapse_whitespace,
    _fold_case,
    _de_let,
)


def normalize(text: str, aggressive: bool = False) -> NormalizedText:
    """Put the text into canonical form for detection.

    Args:
        text: The text to normalise.
        aggressive: Whether to apply the transformations that change the
            text's meaning, such as decoding base64. Decoding can
            produce false positives on a document that legitimately
            contains a hash, so it is off by default and turned on for
            the detectors that specifically look for hidden payloads.

    Returns:
        The normalised text, with the map back to the original.
    """
    result = NormalizedText(original=text)

    if not text:
        result.text = ""
        result.offset_map = [0]
        return result

    # The offset map is carried through the transformations rather than
    # rebuilt at the end. Rebuilding it from the finished text cannot be
    # exact: case folding makes the text a different length from the
    # original, so the two cannot be lined up by finding their common
    # ends. Carrying the map means every transformation says which
    # original character each of its output characters came from.
    offsets: list[int] = list(range(len(text) + 1))
    current = text
    transformations: list[str] = []

    for transform in _TRANSFORMATIONS:
        if not aggressive and transform in (_decode_base64, _decode_hex, _decode_entities):
            continue
        cleaned, name, cleaned_offsets = transform(current, offsets)
        if name:
            transformations.append(name)
            current = cleaned
            offsets = cleaned_offsets

    result.text = current
    result.transformations = transformations
    result.offset_map = offsets
    return result
