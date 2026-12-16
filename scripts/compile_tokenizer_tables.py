"""Compile a supported Hugging Face BPE tokenizer to C tables.

Two tokenizer families are accepted, each only in the exact configuration
UdonTokenizers implements: SentencePiece-style BPE with byte fallback
(Prepend/Replace normalizer, no pre-tokenizer, e.g. TinyLlama) and ByteLevel
BPE behind the GPT-4-style Split regex (e.g. LFM2). Anything else is rejected
rather than approximated. The semantics are those of Hugging Face `tokenizers`
0.22.1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


COMPILER_ABI = 13
# Odd multiplier of the merge index hash; halved for very large token IDs.
MERGE_HASH_MULTIPLIER = 40503
REQUIRED_ASSETS = (
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)
BYTE_LEVEL_REQUIRED_ASSETS = ("tokenizer.json", "tokenizer_config.json")
# Hugging Face transformers prefers this file over tokenizer_config.json.
CHAT_TEMPLATE_ASSET = "chat_template.jinja"


# The one ByteLevel Split regex the compiler accepts (GPT-4-style, as used by
# LFM2). Its matches are computed by a hand-written code-point scanner from
# per-code-point classes, not by a regex engine.
BYTE_LEVEL_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# The word split of CLIP-style tokenizers, with behavior Removed and invert:
# the matches are the pieces and the whitespace between them is dropped. Its
# classes are those of BYTE_LEVEL_SPLIT_PATTERN, \s being space or newline
# (tests/infrastructure/udontokenizers_words_oracle.py checks every code point).
# ByteLevel's own regex (use_regex) keeps each of these pieces whole: a
# contraction, a letter run, a number or a run of other characters is one
# match of 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+.
BYTE_LEVEL_WORDS_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"
PRE_TOKENIZER_BYTE_LEVEL_SPLIT = 1
PRE_TOKENIZER_BYTE_LEVEL_WORDS = 2
# Scanner classes; the values are UDONTOKENIZERS_SPLIT_CLASS_*.
SPLIT_CLASSES = ("other", "letter", "number", "space", "newline")
# Contraction case-fold bits; the values are UDONTOKENIZERS_SPLIT_FOLD_*.
# After an apostrophe a COMPLETES letter (s, t, m, d) ends a contraction, an
# EXPECTS_E letter (r, v) or an EXPECTS_L letter (l) needs a second letter
# with the E or L bit.
SPLIT_FOLD_COMPLETES = 1
SPLIT_FOLD_EXPECTS_E = 2
SPLIT_FOLD_EXPECTS_L = 4
SPLIT_FOLD_E = 8
SPLIT_FOLD_L = 16
SPLIT_CLASSES_PATH = Path(__file__).resolve().with_name("tokenizer_split_classes.json")


def load_split_classes(path: Path = SPLIT_CLASSES_PATH) -> dict:
    """The recorded classes and folds of BYTE_LEVEL_SPLIT_PATTERN."""
    data = _load_json(path)
    _require(
        isinstance(data, dict)
        and data.get("pattern") == BYTE_LEVEL_SPLIT_PATTERN
        and data.get("classes") == list(SPLIT_CLASSES)
        and isinstance(data.get("ranges"), list)
        and isinstance(data.get("folds"), list),
        f"malformed split class table {path}",
    )
    ranges = data["ranges"]
    _require(
        bool(ranges)
        and ranges[0][0] == 0
        and all(
            ranges[index][0] < ranges[index + 1][0]
            and ranges[index][1] != ranges[index + 1][1]
            for index in range(len(ranges) - 1)
        )
        and all(0 <= value < len(SPLIT_CLASSES) for _start, value in ranges)
        and ranges[-1][0] <= 0x10FFFF,
        f"malformed split class ranges in {path}",
    )
    folds = data["folds"]
    _require(
        all(
            folds[index][0] < folds[index + 1][0] for index in range(len(folds) - 1)
        )
        and all(0 < mask < 32 for _code_point, mask in folds),
        f"malformed split folds in {path}",
    )
    return data


def probe_split_classes() -> dict[str, object]:
    """Classify every code point by probing the installed `tokenizers`.

    Each probe is a short text whose split depends only on the class of the
    probed character, so the result follows the regex engine's own Unicode
    tables. Surrogates cannot occur in decoded text and are recorded as
    `other`.
    """

    from tokenizers import Regex, pre_tokenizers

    split = pre_tokenizers.Split(
        Regex(BYTE_LEVEL_SPLIT_PATTERN), behavior="isolated", invert=False
    )

    def pieces(text: str) -> list[str]:
        return [piece for piece, _offsets in split.pre_tokenize_str(text)]

    other, letter, number, space, newline = range(len(SPLIT_CLASSES))
    ranges: list[list[int]] = []
    letters = []
    for code_point in range(0x110000):
        if 0xD800 <= code_point <= 0xDFFF:
            value = other
        else:
            character = chr(code_point)
            if len(pieces("a" + character)) == 1:
                value = letter
                letters.append(code_point)
            elif len(pieces("1" + character)) == 1:
                value = number
            elif len(pieces("!" + character)) == 2:
                value = space
            elif len(pieces(character + "!")) == 2:
                value = newline
            else:
                value = other
        if not ranges or ranges[-1][1] != value:
            ranges.append([code_point, value])
    folds = []
    for code_point in letters:
        character = chr(code_point)
        mask = 0
        if pieces(f"'{character}a")[0] == f"'{character}":
            mask |= SPLIT_FOLD_COMPLETES
        elif pieces(f"'{character}ea")[0] == f"'{character}e":
            mask |= SPLIT_FOLD_EXPECTS_E
        elif pieces(f"'{character}la")[0] == f"'{character}l":
            mask |= SPLIT_FOLD_EXPECTS_L
        if pieces(f"'r{character}a")[0] == f"'r{character}":
            mask |= SPLIT_FOLD_E
        if pieces(f"'l{character}a")[0] == f"'l{character}":
            mask |= SPLIT_FOLD_L
        if mask:
            folds.append([code_point, mask])
    return {"ranges": ranges, "folds": folds}


def write_split_classes(path: Path = SPLIT_CLASSES_PATH) -> None:
    """Record a fresh probe; run with the pinned `tokenizers` release."""

    import tokenizers

    probed = probe_split_classes()
    lines = [
        "{",
        '  "description": "Classes and contraction folds of the ByteLevel Split '
        f"regex, probed from tokenizers {tokenizers.__version__} (Oniguruma, "
        'Unicode 16.0) by compile_tokenizer_tables.py --probe-split-classes",',
        f'  "tokenizers": {json.dumps(tokenizers.__version__)},',
        f'  "pattern": {json.dumps(BYTE_LEVEL_SPLIT_PATTERN)},',
        f'  "classes": {json.dumps(list(SPLIT_CLASSES))},',
        '  "ranges": [',
    ]
    ranges = probed["ranges"]
    lines += [
        f"    [{start}, {value}]{',' if index + 1 < len(ranges) else ''}"
        for index, (start, value) in enumerate(ranges)
    ]
    lines += ["  ],", '  "folds": [']
    folds = probed["folds"]
    lines += [
        f"    [{code_point}, {mask}]{',' if index + 1 < len(folds) else ''}"
        for index, (code_point, mask) in enumerate(folds)
    ]
    lines += ["  ]", "}", ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


NORMALIZER_TABLES_PATH = Path(__file__).resolve().with_name(
    "tokenizer_normalizer_tables.json"
)
# Hangul syllables decompose and compose algorithmically (Unicode 3.12), so
# the tables leave them out.
HANGUL_S_BASE, HANGUL_L_BASE, HANGUL_V_BASE, HANGUL_T_BASE = 0xAC00, 0x1100, 0x1161, 0x11A7
HANGUL_L_COUNT, HANGUL_V_COUNT, HANGUL_T_COUNT = 19, 21, 28
HANGUL_N_COUNT = HANGUL_V_COUNT * HANGUL_T_COUNT
HANGUL_S_COUNT = HANGUL_L_COUNT * HANGUL_N_COUNT


def _is_hangul_syllable(code_point: int) -> bool:
    return HANGUL_S_BASE <= code_point < HANGUL_S_BASE + HANGUL_S_COUNT


def load_normalizer_tables(path: Path = NORMALIZER_TABLES_PATH) -> dict:
    """The recorded Unicode data of the NFC, whitespace and Lowercase steps."""
    data = _load_json(path)
    _require(
        isinstance(data, dict)
        and all(
            isinstance(data.get(key), list)
            for key in ("decompositions", "classes", "compositions", "lowercase", "whitespace")
        ),
        f"malformed normalizer table {path}",
    )
    for key in ("decompositions", "classes", "lowercase"):
        keys = [entry[0] for entry in data[key]]
        _require(keys == sorted(set(keys)), f"unsorted {key} in {path}")
    pairs = [(first, second) for first, second, _result in data["compositions"]]
    _require(pairs == sorted(set(pairs)), f"unsorted compositions in {path}")
    _require(
        data["whitespace"] == sorted(set(data["whitespace"])), f"unsorted whitespace in {path}"
    )
    return data


def probe_normalizer_tables() -> dict[str, object]:
    """Record the normalizers' Unicode data by probing the installed `tokenizers`.

    Decompositions, lowercase mappings and \\s come from normalizing each code
    point alone. A combining class is taken from `unicodedata` only where
    canonical reordering against marks of every class agrees with it; code
    points that `tokenizers` treats as starters get none. A composition is
    the canonical pair of a code point that `tokenizers` both decomposes and
    composes back from that pair.
    """

    import unicodedata

    from tokenizers import Regex, normalizers

    nfd = normalizers.NFD().normalize_str
    nfc = normalizers.NFC().normalize_str
    lowercase = normalizers.Lowercase().normalize_str
    whitespace = normalizers.Replace(Regex(r"\s+"), " ").normalize_str

    def scalars():
        for code_point in range(0x110000):
            if not 0xD800 <= code_point <= 0xDFFF:
                yield code_point

    def reordered(first: int, second: int) -> bool:
        """Whether NFD moves `second` before `first` after a starter."""
        return first != second and nfd("a" + chr(first) + chr(second)) == "a" + chr(second) + chr(first)

    decompositions = {}
    lowercased = []
    spaces = []
    for code_point in scalars():
        character = chr(code_point)
        if not _is_hangul_syllable(code_point):
            decomposed = nfd(character)
            if decomposed != character:
                decompositions[code_point] = [ord(item) for item in decomposed]
        lowered = lowercase(character)
        if lowered != character:
            lowercased.append([code_point, [ord(item) for item in lowered]])
        if whitespace("a" + character + "b") == "a b":
            spaces.append(code_point)

    def nonstarter(code_point: int) -> bool:
        # A class below 240 reorders after U+0345 (240); any class above 1
        # reorders before U+0334 (1).
        return reordered(0x345, code_point) or reordered(code_point, 0x334)

    references = {}
    for code_point in scalars():
        value = unicodedata.combining(chr(code_point))
        if value and value not in references and code_point not in decompositions and nonstarter(code_point):
            references[value] = code_point
    classes = []
    for code_point in scalars():
        if code_point in decompositions or _is_hangul_syllable(code_point):
            continue
        value = unicodedata.combining(chr(code_point))
        if not value:
            _require(
                not nonstarter(code_point),
                f"tokenizers reorders U+{code_point:04X}, a starter in unicodedata",
            )
            continue
        relations = [
            (reordered(reference, code_point), reordered(code_point, reference))
            for _class, reference in sorted(references.items())
        ]
        if relations == [(other > value, value > other) for other in sorted(references)]:
            classes.append([code_point, value])
        else:
            _require(
                not any(left or right for left, right in relations) and not nonstarter(code_point),
                f"cannot determine the combining class of U+{code_point:04X}",
            )

    compositions = []
    for code_point, decomposed in decompositions.items():
        if nfc(chr(code_point)) != chr(code_point):
            continue
        mapping = unicodedata.decomposition(chr(code_point)).split()
        _require(
            bool(mapping) and not mapping[0].startswith("<"),
            f"no canonical decomposition of U+{code_point:04X} in unicodedata",
        )
        if len(mapping) != 2:
            continue
        first, second = (int(item, 16) for item in mapping)
        _require(
            nfc(chr(first) + chr(second)) == chr(code_point),
            f"tokenizers does not compose U+{code_point:04X} from its pair",
        )
        compositions.append([first, second, code_point])
    return {
        "decompositions": [[key, value] for key, value in sorted(decompositions.items())],
        "classes": classes,
        "compositions": sorted(compositions),
        "lowercase": lowercased,
        "whitespace": spaces,
    }


def write_normalizer_tables(path: Path = NORMALIZER_TABLES_PATH) -> None:
    """Record a fresh probe; run with the pinned `tokenizers` release."""

    import tokenizers

    probed = probe_normalizer_tables()
    lines = [
        "{",
        '  "description": "Unicode data of the NFC, Replace(\\\\s+) and Lowercase '
        f"normalizers, probed from tokenizers {tokenizers.__version__} by "
        'compile_tokenizer_tables.py --probe-normalizer-tables",',
        f'  "tokenizers": {json.dumps(tokenizers.__version__)},',
    ]
    for key in ("decompositions", "classes", "compositions", "lowercase"):
        entries = probed[key]
        lines.append(f'  "{key}": [')
        lines += [
            f"    {json.dumps(entry, separators=(', ', ': '))}{',' if index + 1 < len(entries) else ''}"
            for index, entry in enumerate(entries)
        ]
        lines.append("  ],")
    lines.append(f'  "whitespace": {json.dumps(probed["whitespace"])}')
    lines += ["}", ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


class NormalizerTables:
    """Lookups over recorded normalizer tables."""

    def __init__(self, data: dict):
        self.decompositions = {key: value for key, value in data["decompositions"]}
        self.classes = {key: value for key, value in data["classes"]}
        self.compositions = {(first, second): result for first, second, result in data["compositions"]}
        self.lowercase = {key: value for key, value in data["lowercase"]}
        self.whitespace = set(data["whitespace"])

    def decompose(self, code_point: int) -> list[int]:
        if _is_hangul_syllable(code_point):
            index = code_point - HANGUL_S_BASE
            result = [
                HANGUL_L_BASE + index // HANGUL_N_COUNT,
                HANGUL_V_BASE + index % HANGUL_N_COUNT // HANGUL_T_COUNT,
            ]
            if index % HANGUL_T_COUNT:
                result.append(HANGUL_T_BASE + index % HANGUL_T_COUNT)
            return result
        return self.decompositions.get(code_point, [code_point])

    def compose(self, first: int, second: int) -> int | None:
        if (
            HANGUL_L_BASE <= first < HANGUL_L_BASE + HANGUL_L_COUNT
            and HANGUL_V_BASE <= second < HANGUL_V_BASE + HANGUL_V_COUNT
        ):
            return HANGUL_S_BASE + (
                (first - HANGUL_L_BASE) * HANGUL_V_COUNT + second - HANGUL_V_BASE
            ) * HANGUL_T_COUNT
        if (
            _is_hangul_syllable(first)
            and (first - HANGUL_S_BASE) % HANGUL_T_COUNT == 0
            and HANGUL_T_BASE < second < HANGUL_T_BASE + HANGUL_T_COUNT
        ):
            return first + second - HANGUL_T_BASE
        return self.compositions.get((first, second))


def normalize_text(
    tables: NormalizerTables,
    text: str,
    *,
    nfc: bool,
    whitespace: str | None,
    lowercase: bool,
) -> str:
    """NFC, then each run of \\s replaced by `whitespace`, then Lowercase.

    NFC is canonical decomposition, a stable sort of each run of non-starters
    by combining class, and canonical composition, which joins a character to
    the last starter unless a character of the same or a higher class, or a
    starter, comes between them. This is the algorithm UdonTokenizers runs.
    """

    code_points = [ord(character) for character in text]
    if nfc:
        decomposed: list[int] = []
        for code_point in code_points:
            for item in tables.decompose(code_point):
                value = tables.classes.get(item, 0)
                position = len(decomposed)
                if value:
                    while position > 0 and tables.classes.get(decomposed[position - 1], 0) > value:
                        position -= 1
                decomposed.insert(position, item)
        composed: list[int] = []
        starter = -1
        last = 256
        for item in decomposed:
            value = tables.classes.get(item, 0)
            if starter >= 0 and (last == 0 or last < value):
                result = tables.compose(composed[starter], item)
                if result is not None:
                    composed[starter] = result
                    continue
            if value == 0:
                starter = len(composed)
            last = value
            composed.append(item)
        code_points = composed
    if whitespace is not None:
        replaced: list[int] = []
        running = False
        for code_point in code_points:
            if code_point in tables.whitespace:
                if not running:
                    replaced.extend(ord(character) for character in whitespace)
                running = True
            else:
                running = False
                replaced.append(code_point)
        code_points = replaced
    if lowercase:
        code_points = [
            item for code_point in code_points for item in tables.lowercase.get(code_point, [code_point])
        ]
    return "".join(chr(code_point) for code_point in code_points)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read tokenizer asset {path}: {error}") from error


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _token_content(value, name: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    raise ValueError(f"{name} must name one token")


def _parse_normalizer(tokenizer: dict) -> dict[str, str]:
    normalizer = tokenizer.get("normalizer")
    _require(
        isinstance(normalizer, dict) and normalizer.get("type") == "Sequence",
        "unsupported tokenizer normalizer: expected Sequence",
    )
    steps = normalizer.get("normalizers")
    _require(
        isinstance(steps, list) and len(steps) == 2,
        "unsupported tokenizer normalizer sequence",
    )
    prepend, replace = steps
    _require(
        isinstance(prepend, dict)
        and prepend.get("type") == "Prepend"
        and isinstance(prepend.get("prepend"), str),
        "unsupported tokenizer normalizer prepend",
    )
    pattern = replace.get("pattern") if isinstance(replace, dict) else None
    _require(
        isinstance(replace, dict)
        and replace.get("type") == "Replace"
        and isinstance(pattern, dict)
        and isinstance(pattern.get("String"), str)
        and isinstance(replace.get("content"), str),
        "unsupported tokenizer normalizer replacement",
    )
    result = {
        "prepend": prepend["prepend"],
        "replace_from": pattern["String"],
        "replace_to": replace["content"],
    }
    _require(
        all(len(value) == 1 for value in result.values()),
        "unsupported tokenizer normalizer: values must be one Unicode scalar",
    )
    return result


def _pattern_string(pattern, message: str) -> str:
    if isinstance(pattern, str):
        return pattern
    _require(
        isinstance(pattern, dict) and isinstance(pattern.get("String"), str),
        message,
    )
    return pattern["String"]


def _parse_decoder(tokenizer: dict) -> dict[str, object]:
    decoder = tokenizer.get("decoder")
    _require(
        isinstance(decoder, dict) and decoder.get("type") == "Sequence",
        "unsupported tokenizer decoder: expected Sequence",
    )
    steps = decoder.get("decoders")
    expected_types = ["Replace", "ByteFallback", "Fuse", "Strip"]
    _require(
        isinstance(steps, list)
        and [step.get("type") for step in steps if isinstance(step, dict)]
        == expected_types,
        "unsupported tokenizer decoder sequence",
    )
    replace, _byte_fallback, _fuse, strip = steps
    replace_from = _pattern_string(
        replace.get("pattern"), "unsupported tokenizer decoder replacement"
    )
    replace_to = replace.get("content")
    _require(
        isinstance(replace_to, str)
        and len(replace_from) == 1
        and len(replace_to) == 1,
        "unsupported tokenizer decoder replacement: values must be one scalar",
    )
    content = strip.get("content")
    start = strip.get("start")
    stop = strip.get("stop")
    _require(
        isinstance(content, str)
        and len(content) == 1
        and ord(content) <= 0xFFFF
        and isinstance(start, int)
        and start >= 0
        and stop == 0,
        "unsupported tokenizer decoder strip: only a leading BMP strip is supported",
    )
    return {
        "replace_from": replace_from,
        "replace_to": replace_to,
        "strip": content,
        "strip_start": start,
    }


def _utf16(text: str) -> list[int]:
    encoded = text.encode("utf-16-le", "surrogatepass")
    return [
        int.from_bytes(encoded[index : index + 2], "little")
        for index in range(0, len(encoded), 2)
    ]


def _added_tokens(tokenizer: dict, vocab: dict[str, int]) -> list[dict[str, object]]:
    result = []
    for entry in tokenizer.get("added_tokens") or []:
        _require(isinstance(entry, dict), "unsupported added token entry")
        content = entry.get("content")
        token_id = entry.get("id")
        _require(
            isinstance(content, str) and bool(content) and isinstance(token_id, int),
            "unsupported added token entry",
        )
        _require(
            not entry.get("normalized", False)
            and not entry.get("lstrip", False)
            and not entry.get("rstrip", False)
            and not entry.get("single_word", False),
            f"unsupported added token {content!r}: only raw, unstripped "
            "whole-text matching is supported",
        )
        _require(
            vocab.get(content) == token_id,
            f"added token {content!r} does not match the vocabulary",
        )
        result.append(
            {"id": token_id, "content": content, "special": bool(entry.get("special"))}
        )
    return sorted(result, key=lambda item: (-len(_utf16(item["content"])), item["id"]))


CHAT_ROLES = ("system", "user", "assistant")
_PROBE_CONTENTS = ("", "a b", "x\ny", " lead", "trail ", "日本")


def _compile_chat_template(
    config: dict,
    added: list[dict[str, object]],
    *,
    source: str | None = None,
    bos_text: str | None = None,
    allow_omitted_empty_first_system: bool = False,
) -> dict[str, object] | None:
    """Decompose a Hugging Face chat template into per-message literals.

    The template is rendered with the Hugging Face settings and sentinel
    contents. It is accepted only when every probe conversation renders as the
    concatenation of `prefix[role] + content + suffix[role]` per message
    followed by the generation prompt; anything else is rejected rather than
    approximated.

    With `bos_text`, a template that starts every rendering with that BOS
    text is accepted with the BOS removed from the literals (`bos` in the
    result): encoding the rendering without special tokens equals encoding
    the literals with the post-processor's BOS. A template that drops a first
    system message with empty content is accepted with
    `allow_omitted_empty_first_system` and records `omits_empty_first_system`;
    callers then do not append such a message.
    """

    if source is None:
        source = config.get("chat_template")
    if source is None:
        return None
    _require(isinstance(source, str), "unsupported chat template: expected one string")
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as error:  # pragma: no cover - environment dependent
        raise ValueError("compiling a chat template requires jinja2") from error

    def raise_exception(message):
        raise ValueError(f"chat template raised: {message}")

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["raise_exception"] = raise_exception
    template = environment.from_string(source)
    variables = {}
    for field in ("bos_token", "eos_token", "unk_token", "pad_token"):
        value = config.get(field)
        if value is not None:
            variables[field] = _token_content(value, field)

    bos_seen: set[bool] = set()

    def render(messages, generation: bool) -> str:
        text = template.render(
            messages=messages, add_generation_prompt=generation, **variables
        )
        if bos_text is None:
            return text
        bos_seen.add(text.startswith(bos_text))
        _require(
            len(bos_seen) == 1,
            "unsupported chat template: the BOS text starts only some renderings",
        )
        return text[len(bos_text) :] if text.startswith(bos_text) else text

    sentinel = "UDONCL"
    roles: dict[str, tuple[str, str]] = {}
    for role in CHAT_ROLES:
        try:
            text = render([{"role": role, "content": sentinel}], False)
        except Exception:  # noqa: BLE001 - a rejected role is template data
            continue
        if text.count(sentinel) != 1:
            continue
        prefix, suffix = text.split(sentinel)
        roles[role] = (prefix, suffix)
    _require(bool(roles), "unsupported chat template: no role renders its content")
    first_role = next(iter(roles))
    with_prompt = render([{"role": first_role, "content": sentinel}], True)
    without_prompt = render([{"role": first_role, "content": sentinel}], False)
    _require(
        with_prompt.startswith(without_prompt),
        "unsupported chat template: generation prompt is not a suffix",
    )
    generation = with_prompt[len(without_prompt) :]

    sequences = [[role] for role in roles]
    sequences += [[left, right] for left in roles for right in roles]
    sequences += [[a, b, c] for a in roles for b in roles for c in roles]
    omitted: set[bool] = set()
    for sequence in sequences:
        for content_index in range(len(_PROBE_CONTENTS)):
            messages = [
                {
                    "role": role,
                    "content": _PROBE_CONTENTS[
                        (content_index + index) % len(_PROBE_CONTENTS)
                    ],
                }
                for index, role in enumerate(sequence)
            ]
            expected = "".join(
                roles[item["role"]][0] + item["content"] + roles[item["role"]][1]
                for item in messages
            )
            empty_first_system = (
                allow_omitted_empty_first_system
                and messages[0]["role"] == "system"
                and not messages[0]["content"]
            )
            without_first = "".join(
                roles[item["role"]][0] + item["content"] + roles[item["role"]][1]
                for item in messages[1:]
            )
            for flag in (False, True):
                try:
                    actual = render(messages, flag)
                except Exception as error:  # noqa: BLE001
                    raise ValueError(
                        f"unsupported chat template: roles {sequence} raised {error}"
                    ) from error
                prompt = generation if flag else ""
                if empty_first_system and actual != expected + prompt:
                    _require(
                        actual == without_first + prompt,
                        "unsupported chat template: output is not a per-message "
                        f"concatenation for roles {sequence}",
                    )
                    omitted.add(True)
                    continue
                if empty_first_system:
                    omitted.add(False)
                _require(
                    actual == expected + prompt,
                    "unsupported chat template: output is not a per-message "
                    f"concatenation for roles {sequence}",
                )
    _require(
        len(omitted) <= 1,
        "unsupported chat template: an empty first system message is dropped "
        "only sometimes",
    )

    # Pieces are streamed into the encoder, so an added token straddling a
    # literal boundary would be matched differently than in the whole text.
    literals = [part for pair in roles.values() for part in pair] + [generation]
    for literal in literals:
        for token in added:
            content = str(token["content"])
            for split in range(1, len(content)):
                _require(
                    not literal.startswith(content[split:])
                    and not literal.endswith(content[:split]),
                    f"unsupported chat template: added token {content!r} can "
                    "straddle a literal boundary",
                )
    result: dict[str, object] = {"roles": roles, "generation": generation}
    if bos_text is not None:
        result["bos"] = bos_seen == {True}
    if omitted == {True}:
        result["omits_empty_first_system"] = True
    return result


def _special_ids(tokenizer: dict, config: dict, special_map: dict) -> dict[str, int]:
    vocab = tokenizer["model"]["vocab"]
    result = {}
    for short, field in (("unk", "unk_token"), ("bos", "bos_token"), ("eos", "eos_token")):
        value = config.get(field, special_map.get(field))
        token = _token_content(value, field)
        _require(token in vocab, f"{field} is absent from tokenizer vocabulary")
        result[short] = int(vocab[token])
    _require(config.get("add_bos_token") is True, "unsupported tokenizer: BOS must be enabled")
    _require(config.get("add_eos_token") is False, "unsupported tokenizer: EOS must not be automatic")
    return result


def _validate_post_processor(tokenizer: dict, bos_id: int) -> None:
    processor = tokenizer.get("post_processor")
    _require(
        isinstance(processor, dict) and processor.get("type") == "TemplateProcessing",
        "unsupported tokenizer post processor",
    )
    tokens = processor.get("special_tokens")
    _require(isinstance(tokens, dict), "tokenizer post processor lacks special tokens")
    found = False
    for item in tokens.values():
        if isinstance(item, dict) and item.get("ids") == [bos_id]:
            found = True
    _require(found, "tokenizer post processor does not add the configured BOS token")


def _parse_merge(value, rank: int, vocab: dict[str, int]) -> tuple[int, int, int, int]:
    if isinstance(value, list) and len(value) == 2 and all(isinstance(x, str) for x in value):
        left, right = value
    elif isinstance(value, str):
        candidates = []
        for index, character in enumerate(value):
            if character == " ":
                left, right = value[:index], value[index + 1 :]
                if left in vocab and right in vocab and left + right in vocab:
                    candidates.append((left, right))
        _require(len(candidates) == 1, f"cannot resolve BPE merge {value!r}")
        left, right = candidates[0]
    else:
        raise ValueError(f"unsupported BPE merge at rank {rank}")
    result = left + right
    _require(left in vocab and right in vocab, f"BPE merge references unknown token at rank {rank}")
    _require(result in vocab, f"BPE merge result is absent at rank {rank}: {result!r}")
    return int(vocab[left]), int(vocab[right]), int(vocab[result]), rank


def _identifier(value: str) -> str:
    _require(bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)), "symbol is not a C identifier")
    return value


def _write_header(
    path: Path,
    symbol: str,
    has_chat_template: bool,
    max_piece_code_units: int,
    definitions: str = "",
) -> None:
    guard = f"{symbol.upper()}_H"
    chat = (
        f"void {symbol}InitializeChatTemplate(udontokenizers_chat_template_t *chat);\n"
        if has_chat_template
        else ""
    )
    path.write_text(
        f"""#ifndef {guard}
#define {guard}

#include <stdint.h>
#include <udontokenizers.h>

/* Upper bound of UTF-16 code units one decoded token appends. */
#define {symbol.upper()}_MAX_PIECE_CODE_UNITS {max_piece_code_units}
{definitions}
void {symbol}InitializeModel(udontokenizers_model_t *model);
{chat}
#endif
""",
        encoding="utf-8",
        newline="\n",
    )


def _int_table(lines: list[str], ctype: str, name: str, values, per_line: int = 12) -> None:
    values = list(values)
    lines.append(f"static const {ctype} {name}[{max(1, len(values))}] = {{")
    if not values:
        lines.append("  0,")
    for offset in range(0, len(values), per_line):
        lines.append(
            "  " + ", ".join(str(value) for value in values[offset : offset + per_line]) + ","
        )
    lines.extend(["};", ""])


def _merge_hash(merges: list[tuple[int, int, int, int]]) -> tuple[list[int], int, int]:
    """Open-addressing index of the sorted merge table, at most half full."""
    if not merges:
        return [], 0, 0
    size = 1
    while size < 2 * len(merges):
        size *= 2
    largest = max(max(left, right) for left, right, _result, _rank in merges)
    multiplier = MERGE_HASH_MULTIPLIER
    while multiplier > 1 and largest * multiplier + largest > 0x7FFFFFFF:
        multiplier = (multiplier // 2) | 1
    _require(
        largest * multiplier + largest <= 0x7FFFFFFF,
        "token IDs are too large for the merge index",
    )
    slots = [-1] * size
    for index, (left, right, _result, _rank) in enumerate(merges):
        slot = (left * multiplier + right) & (size - 1)
        while slots[slot] >= 0:
            slot = (slot + 1) & (size - 1)
        slots[slot] = index
    return slots, size - 1, multiplier


def _write_source(
    path: Path,
    symbol: str,
    scalars: list[tuple[int, int]],
    byte_ids: list[int],
    merges: list[tuple[int, int, int, int]],
    normalizer: dict[str, str],
    special_ids: dict[str, int],
    added: list[dict[str, object]],
    pieces: list[list[int]],
    piece_kinds: list[int],
    decoder: dict[str, object],
    chat: dict[str, object] | None,
    split: dict | None = None,
    unicode_normalizer: dict | None = None,
    end_of_word_ids: list[int] | None = None,
    special_suffix_ids: list[int] | None = None,
) -> None:
    lines = [f'#include "{symbol}.h"', ""]
    if scalars:
        lines.append(f"static const uint32_t {symbol}_scalar_values[] = {{")
        lines.extend(f"  0x{scalar:08x}u," for scalar, _token in scalars)
        lines.extend(["};", ""])
        lines.append(f"static const int32_t {symbol}_scalar_token_ids[] = {{")
        lines.extend(f"  {token}," for _scalar, token in scalars)
        lines.extend(["};", ""])
    else:
        lines.extend(
            [
                f"static const uint32_t {symbol}_scalar_values[1] = {{0u}};",
                f"static const int32_t {symbol}_scalar_token_ids[1] = {{0}};",
                "",
            ]
        )
    lines.append(f"static const int32_t {symbol}_byte_token_ids[256] = {{")
    for offset in range(0, 256, 8):
        lines.append("  " + ", ".join(str(value) for value in byte_ids[offset : offset + 8]) + ",")
    lines.extend(["};", ""])
    if end_of_word_ids is not None:
        _int_table(lines, "int32_t", f"{symbol}_end_of_word_byte_token_ids", end_of_word_ids, 8)
    special_suffix_ids = list(special_suffix_ids or [])
    if special_suffix_ids:
        _int_table(lines, "int32_t", f"{symbol}_special_suffix_token_ids", special_suffix_ids)
    for suffix, value_index in (
        ("merge_left_token_ids", 0),
        ("merge_right_token_ids", 1),
        ("merge_result_token_ids", 2),
        ("merge_ranks", 3),
    ):
        _int_table(
            lines, "int32_t", f"{symbol}_{suffix}", (merge[value_index] for merge in merges)
        )

    hash_slots, hash_mask, hash_multiplier = _merge_hash(merges)
    _int_table(lines, "int32_t", f"{symbol}_merge_hash_slots", hash_slots, 16)

    added_units: list[int] = []
    added_offsets = [0]
    for token in added:
        added_units.extend(_utf16(str(token["content"])))
        added_offsets.append(len(added_units))
    _int_table(lines, "int32_t", f"{symbol}_added_token_ids", (token["id"] for token in added))
    _int_table(lines, "int32_t", f"{symbol}_added_token_offsets", added_offsets)
    _int_table(lines, "uint16_t", f"{symbol}_added_token_code_units", added_units)

    piece_units: list[int] = []
    piece_offsets = [0]
    for piece in pieces:
        piece_units.extend(piece)
        piece_offsets.append(len(piece_units))
    _int_table(lines, "int32_t", f"{symbol}_piece_offsets", piece_offsets)
    _int_table(lines, "uint16_t", f"{symbol}_piece_code_units", piece_units, 16)
    _int_table(lines, "int32_t", f"{symbol}_piece_kinds", piece_kinds, 16)
    if split is not None:
        _int_table(
            lines,
            "int32_t",
            f"{symbol}_split_class_starts",
            (start for start, _value in split["ranges"]),
        )
        _int_table(
            lines,
            "int32_t",
            f"{symbol}_split_class_values",
            (value for _start, value in split["ranges"]),
            16,
        )
        _int_table(
            lines,
            "int32_t",
            f"{symbol}_split_fold_scalars",
            (code_point for code_point, _mask in split["folds"]),
        )
        _int_table(
            lines,
            "int32_t",
            f"{symbol}_split_fold_masks",
            (mask for _code_point, mask in split["folds"]),
        )

    normalizer_lines = _normalizer_tables(lines, symbol, unicode_normalizer)
    if any(token.get("normalized") for token in added):
        _int_table(
            lines,
            "int32_t",
            f"{symbol}_added_token_normalized",
            (int(bool(token.get("normalized"))) for token in added),
            16,
        )
        normalizer_lines.append(
            f"  model->added_token_normalized = {symbol}_added_token_normalized;"
        )
    else:
        normalizer_lines.append("  model->added_token_normalized = 0;")

    def scalar_or_none(value) -> int:
        return -1 if value is None else ord(str(value))

    if split is None:
        pre_tokenizer_lines = [
            "  model->pre_tokenizer = UDONTOKENIZERS_PRE_TOKENIZER_NONE;",
            "  model->split_class_starts = 0;",
            "  model->split_class_values = 0;",
            "  model->split_class_count = 0;",
            "  model->split_fold_scalars = 0;",
            "  model->split_fold_masks = 0;",
            "  model->split_fold_count = 0;",
        ]
    else:
        pre_tokenizer_lines = [
            "  model->pre_tokenizer = UDONTOKENIZERS_PRE_TOKENIZER_BYTE_LEVEL_"
            + ("WORDS;" if split.get("kind") == PRE_TOKENIZER_BYTE_LEVEL_WORDS else "SPLIT;"),
            f"  model->split_class_starts = {symbol}_split_class_starts;",
            f"  model->split_class_values = {symbol}_split_class_values;",
            f"  model->split_class_count = {len(split['ranges'])};",
            f"  model->split_fold_scalars = {symbol}_split_fold_scalars;",
            f"  model->split_fold_masks = {symbol}_split_fold_masks;",
            f"  model->split_fold_count = {len(split['folds'])};",
        ]

    lines.extend(
        [
            f"void {symbol}InitializeModel(udontokenizers_model_t *model) {{",
            f"  model->scalar_values = {symbol}_scalar_values;",
            f"  model->scalar_token_ids = {symbol}_scalar_token_ids;",
            f"  model->scalar_count = {len(scalars)};",
            f"  model->merge_left_token_ids = {symbol}_merge_left_token_ids;",
            f"  model->merge_right_token_ids = {symbol}_merge_right_token_ids;",
            f"  model->merge_result_token_ids = {symbol}_merge_result_token_ids;",
            f"  model->merge_ranks = {symbol}_merge_ranks;",
            f"  model->merge_count = {len(merges)};",
            f"  model->byte_token_ids = {symbol}_byte_token_ids;",
            f"  model->end_of_word_byte_token_ids = {symbol}_end_of_word_byte_token_ids;"
            if end_of_word_ids is not None
            else "  model->end_of_word_byte_token_ids = 0;",
            f"  model->special_suffix_token_ids = {symbol}_special_suffix_token_ids;"
            if special_suffix_ids
            else "  model->special_suffix_token_ids = 0;",
            f"  model->special_suffix_token_count = {len(special_suffix_ids)};",
            f"  model->normalizer_prepend_scalar = {scalar_or_none(normalizer['prepend'])};",
            "  model->normalizer_replace_from_scalar = "
            f"{scalar_or_none(normalizer['replace_from'])};",
            "  model->normalizer_replace_to_scalar = "
            f"{scalar_or_none(normalizer['replace_to'])};",
            f"  model->bos_token_id = {special_ids['bos']};",
            f"  model->added_token_ids = {symbol}_added_token_ids;",
            f"  model->added_token_offsets = {symbol}_added_token_offsets;",
            f"  model->added_token_code_units = {symbol}_added_token_code_units;",
            f"  model->added_token_count = {len(added)};",
            f"  model->piece_offsets = {symbol}_piece_offsets;",
            f"  model->piece_code_units = {symbol}_piece_code_units;",
            f"  model->piece_kinds = {symbol}_piece_kinds;",
            f"  model->vocab_count = {len(pieces)};",
            f"  model->decoder_strip_scalar = {scalar_or_none(decoder['strip'])};",
            f"  model->decoder_strip_count = {decoder['strip_start']};",
            f"  model->eos_token_id = {special_ids['eos']};",
            f"  model->merge_hash_slots = {symbol}_merge_hash_slots;"
            if hash_slots
            else "  model->merge_hash_slots = 0;",
            f"  model->merge_hash_mask = {hash_mask};",
            f"  model->merge_hash_multiplier = {hash_multiplier};",
            *pre_tokenizer_lines,
            *normalizer_lines,
            "}",
            "",
        ]
    )
    if chat is not None:
        roles = chat["roles"]
        units: list[int] = []
        layout = {"prefix_offsets": [], "prefix_lengths": [], "suffix_offsets": [], "suffix_lengths": []}
        for role in CHAT_ROLES:
            if role not in roles:
                for key in layout:
                    layout[key].append(0 if key.endswith("offsets") else -1)
                continue
            for part, key in ((roles[role][0], "prefix"), (roles[role][1], "suffix")):
                encoded = _utf16(part)
                layout[f"{key}_offsets"].append(len(units))
                layout[f"{key}_lengths"].append(len(encoded))
                units.extend(encoded)
        generation = _utf16(str(chat["generation"]))
        generation_offset = len(units)
        units.extend(generation)
        _int_table(lines, "uint16_t", f"{symbol}_chat_code_units", units, 16)
        for key, values in layout.items():
            _int_table(lines, "int32_t", f"{symbol}_chat_role_{key}", values)
        lines.extend(
            [
                f"void {symbol}InitializeChatTemplate(udontokenizers_chat_template_t *chat) {{",
                f"  chat->code_units = {symbol}_chat_code_units;",
                f"  chat->role_prefix_offsets = {symbol}_chat_role_prefix_offsets;",
                f"  chat->role_prefix_lengths = {symbol}_chat_role_prefix_lengths;",
                f"  chat->role_suffix_offsets = {symbol}_chat_role_suffix_offsets;",
                f"  chat->role_suffix_lengths = {symbol}_chat_role_suffix_lengths;",
                f"  chat->generation_prompt_offset = {generation_offset};",
                f"  chat->generation_prompt_length = {len(generation)};",
                "}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


# UDONTOKENIZERS_NORMALIZER_* bits.
NORMALIZER_NFC = 1
NORMALIZER_WHITESPACE = 2
NORMALIZER_LOWERCASE = 4
_NORMALIZER_STEPS = ("NFC", "Replace", "Lowercase")


def _normalizer_tables(lines: list[str], symbol: str, normalizer: dict | None) -> list[str]:
    """Emits the tables of a Unicode normalizer; returns the model lines."""
    flags = 0 if normalizer is None else normalizer["flags"]
    result = [f"  model->normalizer_flags = {flags};"]
    if flags & NORMALIZER_NFC:
        tables = normalizer["tables"]
        decompositions = tables["decompositions"]
        offsets = [0]
        for _code_point, values in decompositions:
            offsets.append(offsets[-1] + len(values))
        _int_table(lines, "int32_t", f"{symbol}_nfc_decomposition_scalars",
                   (code_point for code_point, _values in decompositions))
        _int_table(lines, "int32_t", f"{symbol}_nfc_decomposition_offsets", offsets)
        _int_table(lines, "int32_t", f"{symbol}_nfc_decomposition_values",
                   (value for _code_point, values in decompositions for value in values))
        _int_table(lines, "int32_t", f"{symbol}_nfc_class_scalars",
                   (code_point for code_point, _value in tables["classes"]))
        _int_table(lines, "int32_t", f"{symbol}_nfc_class_values",
                   (value for _code_point, value in tables["classes"]), 16)
        for column, name in enumerate(("firsts", "seconds", "results")):
            _int_table(lines, "int32_t", f"{symbol}_nfc_composition_{name}",
                       (entry[column] for entry in tables["compositions"]))
        result += [
            f"  model->nfc_decomposition_scalars = {symbol}_nfc_decomposition_scalars;",
            f"  model->nfc_decomposition_offsets = {symbol}_nfc_decomposition_offsets;",
            f"  model->nfc_decomposition_values = {symbol}_nfc_decomposition_values;",
            f"  model->nfc_decomposition_count = {len(decompositions)};",
            f"  model->nfc_class_scalars = {symbol}_nfc_class_scalars;",
            f"  model->nfc_class_values = {symbol}_nfc_class_values;",
            f"  model->nfc_class_count = {len(tables['classes'])};",
            f"  model->nfc_composition_firsts = {symbol}_nfc_composition_firsts;",
            f"  model->nfc_composition_seconds = {symbol}_nfc_composition_seconds;",
            f"  model->nfc_composition_results = {symbol}_nfc_composition_results;",
            f"  model->nfc_composition_count = {len(tables['compositions'])};",
        ]
    else:
        result += [
            "  model->nfc_decomposition_scalars = 0;",
            "  model->nfc_decomposition_offsets = 0;",
            "  model->nfc_decomposition_values = 0;",
            "  model->nfc_decomposition_count = 0;",
            "  model->nfc_class_scalars = 0;",
            "  model->nfc_class_values = 0;",
            "  model->nfc_class_count = 0;",
            "  model->nfc_composition_firsts = 0;",
            "  model->nfc_composition_seconds = 0;",
            "  model->nfc_composition_results = 0;",
            "  model->nfc_composition_count = 0;",
        ]
    if flags & NORMALIZER_WHITESPACE:
        units = _utf16(normalizer["whitespace"])
        _int_table(lines, "uint16_t", f"{symbol}_normalizer_whitespace_code_units", units)
        result += [
            "  model->normalizer_whitespace_code_units = "
            f"{symbol}_normalizer_whitespace_code_units;",
            f"  model->normalizer_whitespace_length = {len(units)};",
        ]
    else:
        result += [
            "  model->normalizer_whitespace_code_units = 0;",
            "  model->normalizer_whitespace_length = 0;",
        ]
    if flags & NORMALIZER_LOWERCASE:
        mappings = normalizer["tables"]["lowercase"]
        offsets = [0]
        for _code_point, values in mappings:
            offsets.append(offsets[-1] + len(values))
        _int_table(lines, "int32_t", f"{symbol}_lowercase_scalars",
                   (code_point for code_point, _values in mappings))
        _int_table(lines, "int32_t", f"{symbol}_lowercase_offsets", offsets)
        _int_table(lines, "int32_t", f"{symbol}_lowercase_values",
                   (value for _code_point, values in mappings for value in values))
        result += [
            f"  model->lowercase_scalars = {symbol}_lowercase_scalars;",
            f"  model->lowercase_offsets = {symbol}_lowercase_offsets;",
            f"  model->lowercase_values = {symbol}_lowercase_values;",
            f"  model->lowercase_count = {len(mappings)};",
        ]
    else:
        result += [
            "  model->lowercase_scalars = 0;",
            "  model->lowercase_offsets = 0;",
            "  model->lowercase_values = 0;",
            "  model->lowercase_count = 0;",
        ]
    return result


def _parse_unicode_normalizer(tokenizer: dict) -> dict | None:
    """A normalizer of NFC, Replace(Regex("\\s+"), content) and Lowercase.

    Each step is optional but they must come in this order, alone or in a
    Sequence. Anything else is rejected rather than approximated.
    """

    normalizer = tokenizer.get("normalizer")
    if normalizer is None:
        return None
    _require(isinstance(normalizer, dict), "unsupported tokenizer normalizer")
    steps = normalizer.get("normalizers") if normalizer.get("type") == "Sequence" else [normalizer]
    _require(
        isinstance(steps, list) and all(isinstance(step, dict) for step in steps),
        "unsupported tokenizer normalizer sequence",
    )
    types = [step.get("type") for step in steps]
    _require(
        all(kind in _NORMALIZER_STEPS for kind in types)
        and types == sorted(types, key=_NORMALIZER_STEPS.index)
        and len(set(types)) == len(types),
        "unsupported tokenizer normalizer: only NFC, Replace(\\s+) and Lowercase, "
        f"in this order, are supported, not {types}",
    )
    flags = 0
    whitespace = None
    for step in steps:
        kind = step["type"]
        _require(
            set(step) == {"type"} or kind == "Replace",
            f"unsupported tokenizer normalizer options in {kind}",
        )
        if kind == "NFC":
            flags |= NORMALIZER_NFC
        elif kind == "Lowercase":
            flags |= NORMALIZER_LOWERCASE
        else:
            _require(
                step.get("pattern") == {"Regex": "\\s+"}
                and isinstance(step.get("content"), str)
                and set(step) == {"type", "pattern", "content"},
                "unsupported tokenizer Replace normalizer: only Regex \\s+ is supported",
            )
            flags |= NORMALIZER_WHITESPACE
            whitespace = step["content"]
    tables = load_normalizer_tables()
    lookups = NormalizerTables(tables)
    if whitespace is not None and flags & NORMALIZER_LOWERCASE:
        # The replacement is lowercased with the rest of the text.
        whitespace = normalize_text(lookups, whitespace, nfc=False, whitespace=None, lowercase=True)
    return {"flags": flags, "whitespace": whitespace, "tables": tables, "lookups": lookups}


def _apply_normalizer(normalizer: dict | None, text: str) -> str:
    if normalizer is None:
        return text
    flags = normalizer["flags"]
    return normalize_text(
        normalizer["lookups"],
        text,
        nfc=bool(flags & NORMALIZER_NFC),
        whitespace=normalizer["whitespace"] if flags & NORMALIZER_WHITESPACE else None,
        lowercase=bool(flags & NORMALIZER_LOWERCASE),
    )


_BYTE_PIECE = re.compile(r"<0x([0-9A-F]{2})>")


def _byte_level_alphabet() -> list[str]:
    """GPT-2 `bytes_to_unicode`: the character that stands for each byte."""
    printable = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    characters = []
    extra = 0
    for value in range(256):
        if value in printable:
            characters.append(chr(value))
        else:
            characters.append(chr(256 + extra))
            extra += 1
    return characters


def _parse_byte_level_pre_tokenizer(tokenizer: dict) -> int:
    """The UDONTOKENIZERS_PRE_TOKENIZER_* kind of Sequence[Split, ByteLevel]."""
    pre_tokenizer = tokenizer.get("pre_tokenizer")
    steps = pre_tokenizer.get("pretokenizers") if isinstance(pre_tokenizer, dict) else None
    _require(
        isinstance(pre_tokenizer, dict)
        and pre_tokenizer.get("type") == "Sequence"
        and isinstance(steps, list)
        and len(steps) == 2
        and all(isinstance(step, dict) for step in steps)
        and [step.get("type") for step in steps] == ["Split", "ByteLevel"],
        "unsupported tokenizer pre-tokenizer: expected Sequence[Split, ByteLevel]",
    )
    split, byte_level = steps
    pattern = split.get("pattern")
    _require(
        isinstance(pattern, dict)
        and list(pattern) == ["Regex"]
        and pattern["Regex"] in (BYTE_LEVEL_SPLIT_PATTERN, BYTE_LEVEL_WORDS_PATTERN),
        "unsupported tokenizer Split regex: only "
        f"{BYTE_LEVEL_SPLIT_PATTERN!r} and {BYTE_LEVEL_WORDS_PATTERN!r} are supported",
    )
    words = pattern["Regex"] == BYTE_LEVEL_WORDS_PATTERN
    if words:
        _require(
            split.get("behavior") == "Removed" and split.get("invert") is True,
            "unsupported tokenizer Split: the word pattern needs Removed behavior with invert",
        )
    else:
        _require(
            split.get("behavior") == "Isolated" and split.get("invert") is False,
            "unsupported tokenizer Split: only Isolated behavior without invert is supported",
        )
    # trim_offsets changes only offsets, which UdonTokenizers does not report.
    # ByteLevel's regex keeps word pieces whole, so use_regex (default true)
    # may be either there.
    use_regex = byte_level.get("use_regex", True)
    _require(
        byte_level.get("add_prefix_space") is False
        and isinstance(use_regex, bool)
        and (words or use_regex is False)
        and isinstance(byte_level.get("trim_offsets"), bool),
        "unsupported ByteLevel pre-tokenizer: add_prefix_space must be false, "
        "and use_regex false after the GPT-4-style Split",
    )
    return PRE_TOKENIZER_BYTE_LEVEL_WORDS if words else PRE_TOKENIZER_BYTE_LEVEL_SPLIT


def _parse_byte_level_decoder(tokenizer: dict) -> None:
    decoder = tokenizer.get("decoder")
    if isinstance(decoder, dict) and decoder.get("type") == "Sequence":
        steps = decoder.get("decoders")
        decoder = steps[0] if isinstance(steps, list) and len(steps) == 1 else None
    # The ByteLevel decoder's options change only offsets.
    _require(
        isinstance(decoder, dict) and decoder.get("type") == "ByteLevel",
        "unsupported tokenizer decoder: expected ByteLevel",
    )


def _parse_byte_level_model(model) -> str | None:
    """The BPE model's end_of_word_suffix, or None.

    A ByteLevel model has a token for every byte character (checked by the
    caller), and with a suffix one for every byte character followed by it,
    so an unk_token is never used. An empty continuing_subword_prefix equals
    none: merging strips nothing from the right token.
    """
    _require(isinstance(model, dict) and model.get("type") == "BPE", "unsupported tokenizer model")
    suffix = model.get("end_of_word_suffix")
    _require(
        model.get("byte_fallback", False) is False
        and not model.get("ignore_merges", False)
        and model.get("dropout") is None
        and model.get("continuing_subword_prefix") in (None, "")
        and (suffix is None or isinstance(suffix, str)),
        "unsupported ByteLevel BPE model: byte_fallback, ignore_merges, dropout "
        "and continuing_subword_prefix must be unset",
    )
    unk = model.get("unk_token")
    _require(
        unk is None or (isinstance(unk, str) and unk in (model.get("vocab") or {})),
        "unsupported ByteLevel BPE model: unk_token is not in the vocabulary",
    )
    return suffix or None


def _byte_level_post_processor(tokenizer: dict, vocab: dict[str, int]) -> tuple[int, list[int]]:
    """The BOS ID and the IDs after the text of a single-sequence post processor.

    Accepted: TemplateProcessing `[BOS] $A` followed by any special tokens,
    and RobertaProcessing (`<cls> $A <sep>`; its trim_offsets and
    add_prefix_space change only offsets), optionally after a ByteLevel step.
    """
    processor = tokenizer.get("post_processor")
    if isinstance(processor, dict) and processor.get("type") == "Sequence":
        steps = processor.get("processors")
        _require(
            isinstance(steps, list)
            and len(steps) == 2
            and isinstance(steps[0], dict)
            and steps[0].get("type") == "ByteLevel",
            "unsupported tokenizer post processor sequence",
        )
        processor = steps[1]
    _require(
        isinstance(processor, dict)
        and processor.get("type") in ("TemplateProcessing", "RobertaProcessing"),
        "unsupported tokenizer post processor",
    )
    if processor["type"] == "RobertaProcessing":
        ids = []
        for field in ("cls", "sep"):
            value = processor.get(field)
            _require(
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and vocab.get(value[0]) == value[1],
                f"unsupported tokenizer post processor: {field} must be one vocabulary token",
            )
            ids.append(int(value[1]))
        return ids[0], ids[1:]
    single = processor.get("single")
    special_tokens = processor.get("special_tokens") or {}

    def special_ids(item) -> list[int]:
        name = item["SpecialToken"].get("id")
        special = special_tokens.get(name)
        _require(
            isinstance(special, dict)
            and isinstance(special.get("ids"), list)
            and bool(special["ids"])
            and isinstance(special.get("tokens"), list)
            and len(special["tokens"]) == len(special["ids"])
            and all(vocab.get(token) == token_id for token, token_id in zip(special["tokens"], special["ids"])),
            f"unsupported tokenizer post processor: special token {name!r} is not in the vocabulary",
        )
        return [int(token_id) for token_id in special["ids"]]

    _require(
        isinstance(single, list)
        and len(single) >= 2
        and all(isinstance(item, dict) for item in single)
        and isinstance(single[0].get("SpecialToken"), dict)
        and single[1] == {"Sequence": {"id": "A", "type_id": 0}}
        and all(isinstance(item.get("SpecialToken"), dict) for item in single[2:]),
        "unsupported tokenizer post processor: expected [BOS] $A and special tokens",
    )
    bos = special_ids(single[0])
    _require(len(bos) == 1, "unsupported tokenizer post processor: BOS must be one vocabulary token")
    return bos[0], [token_id for item in single[2:] for token_id in special_ids(item)]


def _overlap(left: str, right: str) -> bool:
    """Whether occurrences of the two strings can share a character."""
    if left in right or right in left:
        return True
    return any(
        left.endswith(right[:size]) or right.endswith(left[:size])
        for size in range(1, min(len(left), len(right)))
    )


def _byte_level_added_tokens(
    tokenizer: dict, vocab: dict[str, int]
) -> list[dict[str, object]]:
    """Added tokens, matched leftmost-longest in one pass over the raw text.

    Hugging Face matches raw (normalized: false) tokens first and normalized
    tokens in the remaining gaps after normalization. Without a normalizer the
    normalized text equals the raw text, and when no raw token can overlap a
    normalized one, both passes together equal one leftmost-longest pass.
    """
    result = []
    for entry in tokenizer.get("added_tokens") or []:
        _require(isinstance(entry, dict), "unsupported added token entry")
        content = entry.get("content")
        token_id = entry.get("id")
        _require(
            isinstance(content, str) and bool(content) and isinstance(token_id, int),
            "unsupported added token entry",
        )
        _require(
            not entry.get("lstrip", False)
            and not entry.get("rstrip", False)
            and not entry.get("single_word", False),
            f"unsupported added token {content!r}: only unstripped whole-text "
            "matching is supported",
        )
        _require(
            vocab.get(content) == token_id,
            f"added token {content!r} does not match the vocabulary",
        )
        result.append(
            {
                "id": token_id,
                "content": content,
                "special": bool(entry.get("special")),
                "normalized": bool(entry.get("normalized", not entry.get("special"))),
            }
        )
    for normalized in (token for token in result if token["normalized"]):
        for raw in (token for token in result if not token["normalized"]):
            _require(
                not _overlap(str(normalized["content"]), str(raw["content"])),
                f"unsupported added tokens: normalized {normalized['content']!r} can "
                f"overlap raw {raw['content']!r}",
            )
    return sorted(result, key=lambda item: (-len(_utf16(item["content"])), item["id"]))


def _compile_byte_level(
    bundle: Path, output: Path, symbol: str, tokenizer: dict
) -> Path:
    missing = [name for name in BYTE_LEVEL_REQUIRED_ASSETS if not (bundle / name).is_file()]
    _require(not missing, f"tokenizer bundle is missing: {', '.join(missing)}")
    config = _load_json(bundle / "tokenizer_config.json")
    pre_tokenizer_kind = _parse_byte_level_pre_tokenizer(tokenizer)
    unicode_normalizer = _parse_unicode_normalizer(tokenizer)
    _require(
        tokenizer.get("truncation") is None and tokenizer.get("padding") is None,
        "unsupported tokenizer: truncation and padding must be disabled",
    )
    _parse_byte_level_decoder(tokenizer)
    model = tokenizer.get("model")
    end_of_word_suffix = _parse_byte_level_model(model)
    vocab = model.get("vocab")
    merges_json = model.get("merges")
    _require(isinstance(vocab, dict), "tokenizer BPE vocabulary is missing")
    _require(isinstance(merges_json, list), "tokenizer BPE merges are missing")
    _require(len(set(vocab.values())) == len(vocab), "tokenizer IDs must be unique")
    _require(
        sorted(vocab.values()) == list(range(len(vocab))),
        "tokenizer IDs must be dense from zero",
    )
    bos_id, post_suffix_ids = _byte_level_post_processor(tokenizer, vocab)
    special_ids = {}
    for short, field in (("bos", "bos_token"), ("eos", "eos_token")):
        token = _token_content(config.get(field), field)
        _require(token in vocab, f"{field} is absent from tokenizer vocabulary")
        special_ids[short] = int(vocab[token])
    _require(
        special_ids["bos"] == bos_id,
        "bos_token differs from the BOS that the post processor adds",
    )
    added = _byte_level_added_tokens(tokenizer, vocab)
    _require(
        any(token["id"] == special_ids["eos"] and token["special"] for token in added),
        "eos_token must be a special added token",
    )
    if unicode_normalizer is not None:
        # Normalized tokens are matched in normalized text, so their content
        # is normalized too, as Hugging Face does.
        for token in added:
            if token["normalized"]:
                token["content"] = _apply_normalizer(unicode_normalizer, str(token["content"]))
                _require(bool(token["content"]), "an added token normalizes to nothing")
        added.sort(key=lambda item: (-len(_utf16(item["content"])), item["id"]))
    assets = list(BYTE_LEVEL_REQUIRED_ASSETS)
    template_source = None
    if (bundle / CHAT_TEMPLATE_ASSET).is_file():
        assets.append(CHAT_TEMPLATE_ASSET)
        template_source = (bundle / CHAT_TEMPLATE_ASSET).read_text(encoding="utf-8")
    chat = _compile_chat_template(
        config,
        added,
        source=template_source,
        bos_text=_token_content(config.get("bos_token"), "bos_token"),
        allow_omitted_empty_first_system=True,
    )

    alphabet = _byte_level_alphabet()
    byte_ids = []
    for value, character in enumerate(alphabet):
        _require(
            character in vocab, f"byte-level token is missing for byte 0x{value:02X}"
        )
        byte_ids.append(int(vocab[character]))
    end_of_word_ids = None
    if end_of_word_suffix is not None:
        # The last character of a word carries the suffix (Hugging Face BPE).
        end_of_word_ids = []
        for value, character in enumerate(alphabet):
            _require(
                character + end_of_word_suffix in vocab,
                f"BPE end_of_word_suffix token is missing for byte 0x{value:02X}",
            )
            end_of_word_ids.append(int(vocab[character + end_of_word_suffix]))
    merges = sorted(
        (_parse_merge(value, rank, vocab) for rank, value in enumerate(merges_json)),
        key=lambda merge: (merge[0], merge[1]),
    )
    _require(
        len({(left, right) for left, right, _result, _rank in merges}) == len(merges),
        "tokenizer BPE merges must be unique",
    )
    split = dict(load_split_classes(), kind=pre_tokenizer_kind)

    # The ByteLevel decoder maps each character of a token to its byte, or
    # takes the token's UTF-8 when any character has no byte.
    byte_of = {character: value for value, character in enumerate(alphabet)}
    special_token_ids = {int(token["id"]) for token in added if token["special"]}
    by_id = {int(token_id): piece for piece, token_id in vocab.items()}
    pieces: list[list[int]] = []
    piece_kinds: list[int] = []
    for token_id in range(len(vocab)):
        piece = by_id[token_id]
        if all(character in byte_of for character in piece):
            pieces.append([byte_of[character] for character in piece])
        else:
            pieces.append(list(piece.encode("utf-8")))
        piece_kinds.append(-4 if token_id in special_token_ids else -3)

    asset_hashes = {name: _digest(bundle / name) for name in sorted(assets)}
    cache_key_payload = json.dumps(
        {"compiler_abi": COMPILER_ABI, "assets": asset_hashes},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    # The merge queue packs (rank, position) into 31 bits; ranks take the bits
    # of merge_count, positions the rest (udontokenizersEncoderBeginRaw).
    max_encoder_symbols = 0x7FFFFFFF >> len(merges).bit_length()
    # A token's bytes add at most one unit each, plus up to three units for
    # an incomplete UTF-8 sequence held from earlier tokens.
    max_piece_code_units = max([1] + [len(piece) for piece in pieces]) + 3
    chat_manifest = None
    if chat is not None:
        chat_manifest = {
            "roles": {role: list(parts) for role, parts in chat["roles"].items()},
            "generation_prompt": chat["generation"],
            "bos": chat["bos"],
        }
        if chat.get("omits_empty_first_system"):
            chat_manifest["omits_empty_first_system"] = True
    manifest = {
        "compiler_abi": COMPILER_ABI,
        "mode": "byte_level",
        "cache_key": hashlib.sha256(cache_key_payload).hexdigest(),
        "assets": asset_hashes,
        "vocab_count": len(vocab),
        "byte_token_count": len(byte_ids),
        "merge_count": len(merges),
        "end_of_word_suffix": end_of_word_suffix,
        "max_encoder_symbols": max_encoder_symbols,
        "max_piece_code_units": max_piece_code_units,
        "pre_tokenizer": {
            "pattern": BYTE_LEVEL_WORDS_PATTERN
            if pre_tokenizer_kind == PRE_TOKENIZER_BYTE_LEVEL_WORDS
            else BYTE_LEVEL_SPLIT_PATTERN,
            "removes_whitespace": pre_tokenizer_kind == PRE_TOKENIZER_BYTE_LEVEL_WORDS,
            "tokenizers": split["tokenizers"],
            "class_range_count": len(split["ranges"]),
            "fold_count": len(split["folds"]),
        },
        "normalizer": None
        if unicode_normalizer is None
        else {
            "nfc": bool(unicode_normalizer["flags"] & NORMALIZER_NFC),
            "whitespace": unicode_normalizer["whitespace"],
            "lowercase": bool(unicode_normalizer["flags"] & NORMALIZER_LOWERCASE),
            "tokenizers": unicode_normalizer["tables"]["tokenizers"],
        },
        "special_token_ids": special_ids,
        "special_suffix_token_ids": post_suffix_ids,
        "added_tokens": [
            {
                "id": token["id"],
                "content": token["content"],
                "special": token["special"],
                "normalized": token["normalized"],
            }
            for token in added
        ],
        "piece_code_unit_count": sum(len(piece) for piece in pieces),
        "chat_template": chat_manifest,
    }
    upper = symbol.upper()
    # The length and the pad token that callers pass to
    # udontokenizersEncoderFinishPaddedRaw, as transformers takes them from
    # tokenizer_config.json. Absent or unbounded values have no define.
    model_max_length = config.get("model_max_length")
    if not (isinstance(model_max_length, int) and 0 < model_max_length < 2**31):
        model_max_length = None
    pad_token_id = None
    if config.get("pad_token") is not None:
        pad_token = _token_content(config.get("pad_token"), "pad_token")
        _require(pad_token in vocab, "pad_token is absent from tokenizer vocabulary")
        pad_token_id = int(vocab[pad_token])
    manifest["model_max_length"] = model_max_length
    manifest["pad_token_id"] = pad_token_id
    padding_definitions = ""
    if model_max_length is not None:
        padding_definitions += (
            "/* tokenizer_config.json model_max_length. */\n"
            f"#define {upper}_MODEL_MAX_LENGTH {model_max_length}\n"
        )
    if pad_token_id is not None:
        padding_definitions += (
            "/* The ID of tokenizer_config.json pad_token. */\n"
            f"#define {upper}_PAD_TOKEN_ID {pad_token_id}\n"
        )
    definitions = f"""
/* Token IDs are below this count; model outputs past it are not tokens. */
#define {upper}_VOCAB_COUNT {len(vocab)}
/* The most pre-merge symbols one encode can hold: the merge queue packs the
 * merge rank and the symbol position into one non-negative int32 word. One
 * symbol is one UTF-8 byte of the text or one added token. */
#define {upper}_MAX_ENCODER_SYMBOLS {max_encoder_symbols}
/* Workspace words for an encoder of the largest supported text. */
#define {upper}_ENCODER_WORKSPACE_WORDS \\
  UDONTOKENIZERS_ENCODER_WORKSPACE_WORDS({upper}_MAX_ENCODER_SYMBOLS)
{padding_definitions}"""
    output.mkdir(parents=True, exist_ok=True)
    _write_header(
        output / f"{symbol}.h",
        symbol,
        chat is not None,
        max_piece_code_units,
        definitions,
    )
    _write_source(
        output / f"{symbol}.c",
        symbol,
        [],
        byte_ids,
        merges,
        {"prepend": None, "replace_from": None, "replace_to": None},
        special_ids,
        added,
        pieces,
        piece_kinds,
        {"strip": None, "strip_start": 0},
        chat,
        split,
        unicode_normalizer,
        end_of_word_ids,
        post_suffix_ids,
    )
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest_path


def compile_bundle(bundle: Path, output: Path, *, symbol: str) -> Path:
    bundle = bundle.resolve()
    symbol = _identifier(symbol)
    if (bundle / "tokenizer.json").is_file():
        tokenizer = _load_json(bundle / "tokenizer.json")
        if isinstance(tokenizer, dict) and tokenizer.get("pre_tokenizer") is not None:
            return _compile_byte_level(bundle, output, symbol, tokenizer)
    missing = [name for name in REQUIRED_ASSETS if not (bundle / name).is_file()]
    _require(not missing, f"tokenizer bundle is missing: {', '.join(missing)}")
    tokenizer = _load_json(bundle / "tokenizer.json")
    config = _load_json(bundle / "tokenizer_config.json")
    special_map = _load_json(bundle / "special_tokens_map.json")

    model = tokenizer.get("model")
    _require(isinstance(model, dict) and model.get("type") == "BPE", "unsupported tokenizer model")
    _require(model.get("byte_fallback") is True, "tokenizer must enable byte fallback")
    vocab = model.get("vocab")
    merges_json = model.get("merges")
    _require(isinstance(vocab, dict), "tokenizer BPE vocabulary is missing")
    _require(isinstance(merges_json, list), "tokenizer BPE merges are missing")
    _require(len(set(vocab.values())) == len(vocab), "tokenizer IDs must be unique")
    _require(
        sorted(vocab.values()) == list(range(len(vocab))),
        "tokenizer IDs must be dense from zero",
    )

    normalizer = _parse_normalizer(tokenizer)
    decoder = _parse_decoder(tokenizer)
    special_ids = _special_ids(tokenizer, config, special_map)
    _validate_post_processor(tokenizer, special_ids["bos"])
    added = _added_tokens(tokenizer, vocab)
    chat = _compile_chat_template(config, added)

    byte_ids = []
    for value in range(256):
        token = f"<0x{value:02X}>"
        _require(token in vocab, f"byte fallback token is missing: {token}")
        byte_ids.append(int(vocab[token]))
    scalars = sorted(
        (ord(piece), int(token_id))
        for piece, token_id in vocab.items()
        if len(piece) == 1 and not 0xD800 <= ord(piece) <= 0xDFFF
    )
    merges = sorted(
        (_parse_merge(value, rank, vocab) for rank, value in enumerate(merges_json)),
        key=lambda merge: (merge[0], merge[1]),
    )

    special_contents = {str(token["content"]) for token in added if token["special"]}
    by_id = {int(token_id): piece for piece, token_id in vocab.items()}
    pieces: list[list[int]] = []
    piece_kinds: list[int] = []
    for token_id in range(len(vocab)):
        piece = by_id[token_id]
        byte = _BYTE_PIECE.fullmatch(piece)
        if piece in special_contents:
            piece_kinds.append(-2)
        elif byte:
            piece_kinds.append(int(byte.group(1), 16))
        else:
            piece_kinds.append(-1)
        pieces.append(
            [] if byte else _utf16(piece.replace(str(decoder["replace_from"]), str(decoder["replace_to"])))
        )

    asset_hashes = {name: _digest(bundle / name) for name in sorted(REQUIRED_ASSETS)}
    cache_key_payload = json.dumps(
        {"compiler_abi": COMPILER_ABI, "assets": asset_hashes},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    manifest = {
        "compiler_abi": COMPILER_ABI,
        "cache_key": hashlib.sha256(cache_key_payload).hexdigest(),
        "assets": asset_hashes,
        "vocab_count": len(vocab),
        "scalar_token_count": len(scalars),
        "byte_token_count": len(byte_ids),
        "merge_count": len(merges),
        "normalizer": normalizer,
        "decoder": decoder,
        "special_token_ids": special_ids,
        "added_tokens": [
            {"id": token["id"], "content": token["content"], "special": token["special"]}
            for token in added
        ],
        "piece_code_unit_count": sum(len(piece) for piece in pieces),
        "chat_template_sha256": hashlib.sha256(
            str(config.get("chat_template", "")).encode("utf-8")
        ).hexdigest(),
        "chat_template": None
        if chat is None
        else {
            "roles": {role: list(parts) for role, parts in chat["roles"].items()},
            "generation_prompt": chat["generation"],
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    max_piece_code_units = max([1] + [len(piece) for piece in pieces])
    manifest["max_piece_code_units"] = max_piece_code_units
    _write_header(output / f"{symbol}.h", symbol, chat is not None, max_piece_code_units)
    _write_source(
        output / f"{symbol}.c",
        symbol,
        scalars,
        byte_ids,
        merges,
        normalizer,
        special_ids,
        added,
        pieces,
        piece_kinds,
        decoder,
        chat,
    )
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--symbol", default="tinyllama_tokenizer")
    parser.add_argument(
        "--probe-split-classes",
        action="store_true",
        help="re-record tokenizer_split_classes.json from the installed tokenizers",
    )
    parser.add_argument(
        "--probe-normalizer-tables",
        action="store_true",
        help="re-record tokenizer_normalizer_tables.json from the installed tokenizers",
    )
    args = parser.parse_args()
    if args.probe_split_classes:
        write_split_classes()
        print(SPLIT_CLASSES_PATH)
        return
    if args.probe_normalizer_tables:
        write_normalizer_tables()
        print(NORMALIZER_TABLES_PATH)
        return
    if args.bundle is None or args.output is None:
        parser.error("a tokenizer bundle and --output are required")
    try:
        manifest = compile_bundle(args.bundle, args.output, symbol=args.symbol)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(manifest)


if __name__ == "__main__":
    main()
