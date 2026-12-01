# Kaldi speech recognition labs · From the shell to recognition and alignment

[한국어](README.ko.md)

Prepare real LibriSpeech recordings, build a toy language model and extract speech features with kaldi-rust. Train three acoustic models, inspect their decision trees and Gaussian mixtures, and design an MFCC case study of your own. Build a decoding graph for each model, recognize speech from a held-out speaker, and compare word errors and phone boundaries.

Michael Capizzi created the original Kaldi INSTRUCTIONAL course. This bilingual Rust edition follows Seongjin Park’s Korean adaptation and lesson numbering. [Original course](https://github.com/michaelcapizzi/kaldi/tree/7f7c87e1f3139aecfeeda4483e1defb27be64200/egs/INSTRUCTIONAL) · [Korean adaptation](https://github.com/seongjinpark-88/kaldi/tree/7454ef603b683e52b7feb413c0211040b8fa3544/egs/INSTRUCTIONAL) · [Credits](NOTICE.md)

## Get started

Use Python 3.12 on an Apple Silicon Mac or x86-64 Linux with glibc 2.28 or newer (e.g. Ubuntu 24.04). Install Git and uv, then clone the course. The recordings and their transcripts come with the checkout.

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
- [3.1 · Compile G.fst from an ARPA language model](notebooks/en/3.1-build-grammar.ipynb)
- [3.2 · Trace paths and probabilities in G.fst](notebooks/en/3.2-inspect-grammar.ipynb)
- [3.HW · Edit and test a language-model FST](notebooks/en/3.HW-manipulate-language-fst.ipynb)
- [3.3 · Compile the monophone word-search graph](notebooks/en/3.3-compile-monophone-hclg.ipynb)
- [3.4 · Compile the delta triphone graph](notebooks/en/3.4-compile-triphone-hclg.ipynb)
- [3.5 · Compile the LDA+MLLT triphone graph](notebooks/en/3.5-compile-lda-mllt-hclg.ipynb)
- [3.6 · Analyze and compare HCLG.fst](notebooks/en/3.6-analyze-hclg.ipynb)
- [4.0 · Freeze the test subset](notebooks/en/4.0-prepare-test-data.ipynb)
- [4.1 · Decode the held-out data with monophones](notebooks/en/4.1-decode-monophones.ipynb)
- [4.2 · Decode with the delta triphone model](notebooks/en/4.2-decode-triphones.ipynb)
- [4.3 · Decode with the LDA+MLLT triphone model](notebooks/en/4.3-decode-lda-mllt.ipynb)
- [4.4 · Inspect lattices, transcripts and scores](notebooks/en/4.4-inspect-decode-results.ipynb)
- [4.5 · Read training phone alignments and export TextGrids](notebooks/en/4.5-align-training-phones.ipynb)
- [4.6 · Compare forced and decoded phone timings on test speech](notebooks/en/4.6-align-test-phones.ipynb)
- [4.HW · Final experiment · Compare accuracy and runtime](notebooks/en/4.HW-final-experiment.ipynb)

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

## Start with decoding graphs

To start at 3.1 in a fresh checkout, run the data and acoustic training commands above. Follow 3.1–3.6 to compile the animal grammar and build a word-search graph for each trained model. To prepare all graphs directly for the 3.6 analysis, run the command below. The speech grammar uses the two training transcripts, and the decode check uses the same two utterances.

```sh
.venv/bin/python -m recipes.graphs all
```

## Start with held-out evaluation

From a fresh checkout, first run the data, acoustic training and graph commands above. Then open 4.0 and follow the notebooks through 4.HW. To generate the three baseline lattice decodes for 4.4 directly, run the command below. Results, CTMs and three-tier Praat TextGrids go under `work/evaluation/`. Open a TextGrid with its matching WAV.

All three recordings from speaker 1089 are scored against their full reference text. The graph has a 37-word vocabulary. In 4.6, decoded phone times are available for all three utterances. The additional recording has a complete dictionary pronunciation in the trained phone inventory, so it can also be force-aligned to its reference.

```sh
.venv/bin/python -m recipes.evaluation
```

## Course scope and sources

This classroom edition preserves the sequence of lessons 0.0–4.6 and assignments 1.HW, 2.HW, 3.HW and 4.HW. It uses two utterances from dev-clean and three from test-clean. The original IRSTLM exercise is adapted to a readable Python estimator and Rust-backed `arpa2fst`. The kaldi-rust package handles MFCC extraction, archive operations and CMVN statistics. The phone labels used in 2.5 come from the original workshop’s reference alignments. See the [source credits and licenses](NOTICE.md).

3.HW restores Capizzi’s OpenFst assignment between the grammar and HCLG labs. The [lesson crosswalk](COURSE-CROSSWALK.md) maps each notebook to its sources.
