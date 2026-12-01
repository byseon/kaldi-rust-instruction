# Kaldi speech recognition labs · From the shell to acoustic models

[한국어](README.ko.md)

Prepare real LibriSpeech recordings, build a toy language model and extract speech features with kaldi-rust. Train three acoustic models, inspect their decision trees and Gaussian mixtures, and design an MFCC case study of your own.

## Get started

Use Python 3.12 on an Apple Silicon Mac or x86-64 Linux with glibc 2.28 or newer (e.g. Ubuntu 24.04). Install Git and uv, then clone the course. The four recordings and their transcripts come with the checkout.

```sh
git clone https://github.com/byseon/kaldi-rust-instruction.git
cd kaldi-rust-instruction
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/jupyter lab
```

In JupyterLab, open lesson 0.0 under `notebooks/en/` and follow the links in order. Use **Run → Run All Cells** in each notebook. Both editions use the same lesson IDs and write their results under `work/`. After installation all lessons run offline.

## Lessons

- [0.0 · Shell basics](notebooks/en/0.0-shell-basics.ipynb)
- [0.1 · Check the Rust tools](notebooks/en/0.1-check-installation.ipynb)
- [1.1 · Prepare LibriSpeech recordings](notebooks/en/1.1-prepare-librispeech.ipynb)
- [1.2 · Inspect the required files](notebooks/en/1.2-required-files.ipynb)
- [1.3 · Build a language model](notebooks/en/1.3-build-language-model.ipynb)
- [1.4 · Inspect probabilities and backoff](notebooks/en/1.4-inspect-language-model.ipynb)
- [1.HW · Investigate a language model](notebooks/en/1.HW-language-model-assignment.ipynb)
- [2.0 · Read the recipe configuration](notebooks/en/2.0-recipe-configuration.ipynb)
- [2.1 · Build the Kaldi data directories](notebooks/en/2.1-prepare-data.ipynb)
- [2.2 · Inspect the data directories](notebooks/en/2.2-inspect-data.ipynb)
- [2.3 · Extract MFCCs](notebooks/en/2.3-extract-mfcc.ipynb)
- [2.4 · Inspect the MFCC archives](notebooks/en/2.4-inspect-archives.ipynb)
- [2.5 · Read and visualize MFCCs](notebooks/en/2.5-examine-mfcc.ipynb)
- [2.6 · Configure acoustic training](notebooks/en/2.6-acoustic-configuration.ipynb)
- [2.7 · Train a monophone GMM-HMM](notebooks/en/2.7-train-monophones.ipynb)
- [2.8 · Train context-dependent triphones with deltas](notebooks/en/2.8-train-delta-triphones.ipynb)
- [2.9 · Train triphones with LDA and MLLT](notebooks/en/2.9-train-lda-mllt.ipynb)
- [2.10 · Inspect the experiment directories](notebooks/en/2.10-inspect-experiments.ipynb)
- [2.11 · Analyze the decision trees and GMMs](notebooks/en/2.11-analyze-acoustic-models.ipynb)
- [2.HW · Assignment · Investigate MFCCs](notebooks/en/2.HW-mfcc-case-study.ipynb)

## Jump to the MFCC lab

Run this from the repository root, then open 2.5. It converts the recordings, prepares the train/test tables and builds the feature archives and CMVN statistics with the same recipe used in class.

```sh
.venv/bin/python recipes/course.py all
```

## Start with acoustic training

Run the data preparation command above, then start at 2.6. To prepare the models for analysis in 2.10 and 2.11 directly, run all three training stages below. The two-utterance recipe uses one emitting state per phone. Training graphs use the ordered phone transcripts recovered from the reference labels. The recipe starts with equal alignment and estimates fresh frame boundaries.

```sh
.venv/bin/python -m recipes.acoustic all
```

## Course scope and sources

This classroom edition preserves the sequence of lessons 0.0–2.11 and assignments 1.HW and 2.HW. It uses two utterances each from dev-clean and test-clean. The original IRSTLM exercise is adapted to a readable Python estimator and Rust-backed `arpa2fst`. The kaldi-rust package handles MFCC extraction, archive operations and CMVN statistics. The phone labels used in 2.5 come from the original workshop’s reference alignments. See the [source credits and licenses](NOTICE.md).
