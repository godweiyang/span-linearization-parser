"""Word embedding loaders for GloVe / s-skip formats."""

from __future__ import annotations

import gzip

import numpy as np

import utils_io


def load_embedding_dict(embedding: str, embedding_path: str, normalize_digits: bool = False):
    """Load word embeddings from a gzipped file.

    Returns:
        (embedding_dict, embedding_dim)
    """
    print(f"loading embedding: {embedding} from {embedding_path}")
    if embedding == "glove":
        embedd_dim = -1
        embedd_dict: dict[str, np.ndarray] = {}
        with gzip.open(embedding_path, "rt", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                tokens = line.split()
                if embedd_dim < 0:
                    embedd_dim = len(tokens) - 1
                else:
                    assert embedd_dim + 1 == len(tokens)
                embedd = np.asarray(tokens[1:], dtype=np.float32).reshape(1, -1)
                word = (
                    utils_io.DIGIT_RE.sub("0", tokens[0])
                    if normalize_digits
                    else tokens[0]
                )
                embedd_dict[word] = embedd
        return embedd_dict, embedd_dim
    elif embedding == "sskip":
        embedd_dim = -1
        embedd_dict = {}
        with gzip.open(embedding_path, "rt", encoding="utf-8") as file:
            # skip the first line
            next(file)
            for line in file:
                line = line.strip()
                if not line:
                    continue
                tokens = line.split()
                if embedd_dim < 0:
                    embedd_dim = len(tokens) - 1
                if len(tokens) < embedd_dim:
                    continue
                start = len(tokens) - embedd_dim
                word = " ".join(tokens[0:start])
                embedd = np.asarray(tokens[start:], dtype=np.float32).reshape(1, -1)
                word = (
                    utils_io.DIGIT_RE.sub("0", word) if normalize_digits else word
                )
                embedd_dict[word] = embedd
        return embedd_dict, embedd_dim
    else:
        raise ValueError("embedding should choose from [glove, sskip]")
