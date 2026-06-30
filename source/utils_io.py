"""IO constants used for text normalization."""

import re

MAX_CHAR_LENGTH = 45
NUM_CHAR_PAD = 2

# Regular expression used to normalize digits.
DIGIT_RE = re.compile(r"\d")
