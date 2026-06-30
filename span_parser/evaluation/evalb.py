"""EVALB wrapper that runs the external evalb binary and parses its report."""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

from ..data import trees as trees_mod


class FScore:
    def __init__(
        self,
        recall: float,
        precision: float,
        fscore: float,
        complete_match: float,
        tagging_accuracy: float = 100,
    ) -> None:
        self.recall = recall
        self.precision = precision
        self.fscore = fscore
        self.complete_match = complete_match
        self.tagging_accuracy = tagging_accuracy

    def __str__(self) -> str:
        if self.tagging_accuracy < 100:
            return (
                f"(Recall={self.recall:.2f}, Precision={self.precision:.2f}, "
                f"FScore={self.fscore:.2f}, CompleteMatch={self.complete_match:.2f}, "
                f"TaggingAccuracy={self.tagging_accuracy:.2f})"
            )
        return (
            f"(Recall={self.recall:.2f}, Precision={self.precision:.2f}, "
            f"FScore={self.fscore:.2f}, CompleteMatch={self.complete_match:.2f})"
        )


def evalb(evalb_dir, gold_trees, predicted_trees, ref_gold_path=None):
    evalb_dir = Path(evalb_dir)
    assert evalb_dir.exists()
    evalb_program_path = evalb_dir / "evalb"
    evalb_spmrl_program_path = evalb_dir / "evalb_spmrl"
    assert evalb_program_path.exists() or evalb_spmrl_program_path.exists()

    if evalb_program_path.exists():
        evalb_param_path = evalb_dir / "nk.prm"
    else:
        evalb_program_path = evalb_spmrl_program_path
        evalb_param_path = evalb_dir / "spmrl.prm"

    assert evalb_program_path.exists()
    assert evalb_param_path.exists()

    assert len(gold_trees) == len(predicted_trees)
    for gold_tree, predicted_tree in zip(gold_trees, predicted_trees):
        assert isinstance(gold_tree, trees_mod.TreebankNode)
        assert isinstance(predicted_tree, trees_mod.TreebankNode)
        gold_leaves = list(gold_tree.leaves())
        predicted_leaves = list(predicted_tree.leaves())
        assert len(gold_leaves) == len(predicted_leaves)
        assert all(
            gold_leaf.word == predicted_leaf.word
            for gold_leaf, predicted_leaf in zip(gold_leaves, predicted_leaves)
        )

    temp_dir = tempfile.TemporaryDirectory(prefix="evalb-")
    gold_path = Path(temp_dir.name) / "gold.txt"
    predicted_path = Path(temp_dir.name) / "predicted.txt"
    output_path = Path(temp_dir.name) / "output.txt"

    with open(gold_path, "w") as outfile:
        if ref_gold_path is None:
            for tree in gold_trees:
                outfile.write(f"{tree.linearize()}\n")
        else:
            # For the SPMRL dataset our data loader performs some modifications
            # (like stripping morphological features), so we compare to the
            # raw gold file to be certain that we haven't spoiled the evaluation
            # in some way.
            with open(ref_gold_path) as goldfile:
                outfile.write(goldfile.read())

    with open(predicted_path, "w") as outfile:
        for tree in predicted_trees:
            outfile.write(f"{tree.linearize()}\n")

    with open(output_path, "w") as out:
        subprocess.run(
            [
                str(evalb_program_path),
                "-p",
                str(evalb_param_path),
                str(gold_path),
                str(predicted_path),
            ],
            stdout=out,
        )

    fscore = FScore(math.nan, math.nan, math.nan, math.nan)
    with open(output_path) as infile:
        for line in infile:
            match = re.match(r"Bracketing Recall\s+=\s+(\d+\.\d+)", line)
            if match:
                fscore.recall = float(match.group(1))
            match = re.match(r"Bracketing Precision\s+=\s+(\d+\.\d+)", line)
            if match:
                fscore.precision = float(match.group(1))
            match = re.match(r"Bracketing FMeasure\s+=\s+(\d+\.\d+)", line)
            if match:
                fscore.fscore = float(match.group(1))
            match = re.match(r"Complete match\s+=\s+(\d+\.\d+)", line)
            if match:
                fscore.complete_match = float(match.group(1))
            match = re.match(r"Tagging accuracy\s+=\s+(\d+\.\d+)", line)
            if match:
                fscore.tagging_accuracy = float(match.group(1))
                break

    success = (
        not math.isnan(fscore.fscore)
        or fscore.recall == 0.0
        or fscore.precision == 0.0
    )

    if success:
        temp_dir.cleanup()
    else:
        print("Error reading EVALB results.")
        print(f"Gold path: {gold_path}")
        print(f"Predicted path: {predicted_path}")
        print(f"Output path: {output_path}")

    return fscore
