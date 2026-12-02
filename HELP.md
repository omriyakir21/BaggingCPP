## What BaggingCPP does

BaggingCPP scores peptides for their likelihood of being **cell-penetrating peptides (CPPs)**. It is an ensemble
of 250 protein-language-model classifiers trained with Positive-Unlabeled (PU) learning: known CPPs are the
positives, and a large library of naturally expressed peptides is the unlabeled set.

## Input

Upload a FASTA file or paste FASTA text.

- Up to **128 sequences** per job.
- Each sequence: letters only, at most **50 residues**. Lowercase is accepted and read as uppercase. Use the
  standard amino-acid letters.
- Each header is `>` followed by a **sequence ID**, optionally followed by a **description**:
  - the ID is everything up to the first space. It must be unique, at most 64 characters, and use only letters,
    digits and `- _ . : * # | + ~ /`;
  - the description is free text, at most 256 characters.

Example:

```
>TAT
GRKKRRQRRRPPQ
>Penetratin
RQIKIWFQNRRMKWKK
>sp|P06332|ANTP_DROME homeodomain fragment 43-58 (synthetic)
RQIKIWFQNRRMKWKK
```

## Results

The **Results** table lists every sequence you submitted, highest score first, with the score shown as a bar. Hover
over the table for its toolbar: **download it as CSV**, search, show it full screen, or hide columns. Click a column
header to sort by it.

| Column | Meaning |
|---|---|
| `sequence` | The peptide sequence |
| `label` | Its FASTA header |
| `prediction` | Predicted probability of being a CPP (0–1) |
| `model_uncertainty` | Standard deviation of the prediction across the ensemble members |

A sequence that appears in BaggingCPP's own training set is scored only by the ensemble that did not see it
during training (it was used as an *unlabeled* example by the others, which would bias its score down). Every
other sequence is scored by all 5 ensembles (250 models), and the scores are averaged.

## Good to know

- A job usually takes a few minutes; it can take longer when other jobs are queued.
- After you submit, the page address changes to a link to your job (`…/BaggingCPP/?job=…`). Keep it to come
  back to the results later.
- Optionally, enter your e-mail address before submitting: when the job ends, you get an e-mail with the link to
  your results and the CSV attached.
- Results are kept on the server for a limited time only, so save the CSV.
- If the server is busy, you will be asked to try again a few minutes later.

## Citation

If you use BaggingCPP, please cite: *BaggingCPP: An Inductive PU-Learning Framework for Discovering
Cell-Penetrating Peptides* ([OpenReview](https://openreview.net/forum?id=teu3GAjqLi)).
