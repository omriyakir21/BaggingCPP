"""The BaggingCPP web server's entry points: `load()` and `predict()`, called by the tool's worker."""
import os

import pandas as pd
from tubiana_lab_utils.data.inputs import FastaData, FastaFile
from tubiana_lab_utils.data.outputs import FileReference, Output, Table

from inference_api.inference import load_ensemble, predict as run_ensemble_prediction

INPUT_FASTA = "input_sequences.fasta"
PREDICTIONS_CSV = "predictions.csv"
TABLE_DECIMALS = 10

# Loading the 250 ensemble members takes ~70 s: build the ensemble once per worker process and reuse it.
_ensemble = None


def load() -> None:
    """Load the ensemble when a worker process starts, so the first job does not wait for it."""
    _get_ensemble()


def _get_ensemble():
    global _ensemble
    if _ensemble is None:
        _ensemble = load_ensemble()
    return _ensemble


def predict(sequences: FastaData | FastaFile, output_dir: str) -> dict[str, Output]:
    """Score each sequence's cell-penetrating probability: the predictions as a table and as a CSV download."""
    os.makedirs(output_dir, exist_ok=True)
    fasta_path = _write_fasta(sequences, os.path.join(output_dir, INPUT_FASTA))
    predictions_csv = os.path.join(output_dir, PREDICTIONS_CSV)
    run_ensemble_prediction(sequences_fasta=fasta_path, output_csv=predictions_csv, ensemble=_get_ensemble())
    return {
        # The CSV itself, every row and column under its own name (the table view sorts it by `prediction`).
        "table": Table.from_dataframe(pd.read_csv(predictions_csv), decimals=TABLE_DECIMALS),
        "file_reference": FileReference(path=predictions_csv),
    }


def _write_fasta(sequences: FastaData | FastaFile, path: str) -> str:
    """Write the sequences with each on a single line: `read_fasta` takes every non-header line as a sequence of
    its own, while the input may wrap them (valid FASTA)."""
    with open(path, "w") as f:
        for record in sequences.records():
            header = f"{record.seq_id} {record.description}".rstrip()
            f.write(f">{header}\n{record.sequence}\n")
    return path
