"""Special tokens and shared lookup tables used across the parser."""

from __future__ import annotations

# Sentence boundary / unknown markers shared by the tag, word and label
# vocabularies.
START = "<START>"
STOP = "<STOP>"
UNK = "<UNK>"
ROOT = "<START>"

TAG_UNK = "UNK"

ROOT_TYPE = "<ROOT_TYPE>"

# Control characters used by the character vocabulary. We assume these never
# appear in the treebank text.
CHAR_UNK = "\0"
CHAR_START_SENTENCE = "\1"
CHAR_START_WORD = "\2"
CHAR_STOP_WORD = "\3"
CHAR_STOP_SENTENCE = "\4"
CHAR_PAD = "\5"

# Mapping from PTB-style bracket tokens to the surface form BERT/XLNet expect.
BERT_TOKEN_MAPPING = {
    "-LRB-": "(",
    "-RRB-": ")",
    "-LCB-": "{",
    "-RCB-": "}",
    "-LSB-": "[",
    "-RSB-": "]",
    "``": '"',
    "''": '"',
    "`": "'",
    "«": '"',
    "»": '"',
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "„": '"',
    "‹": "'",
    "›": "'",
}
