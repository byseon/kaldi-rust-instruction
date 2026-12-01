"""Prepare the fixed test-clean cohort, decode lattices, and score word paths."""
import json
import shlex
from pathlib import Path
from time import perf_counter

import soundfile as sf

from recipes.acoustic import DELTA, LDA, MONO, ark, settings
from recipes.course import ASSETS, ROOT, WORK, config, kaldi, table, write_table

EVAL = WORK / "evaluation"
TEST = EVAL / "data"
EXTRA = ASSETS / "chapter4"
WEIGHTS = tuple(range(8, 13))


def prepare_test(limit=None):
    """Build separate evaluation tables and apply the transforms fitted in chapter 2."""
    TEST.mkdir(parents=True, exist_ok=True)
    source = WORK / "data/test"
    texts = table(source / "text") | table(EXTRA / "text")
    wavs = table(source / "wav.scp")
    for key in table(EXTRA / "text"):
        samples, rate = sf.read(EXTRA / f"{key}.flac", dtype="int16")
        if rate != 16000 or samples.ndim != 1:
            raise ValueError(f"Expected 16 kHz mono audio for {key}")
        wav = TEST / f"{key}.wav"
        sf.write(wav, samples, rate, subtype="PCM_16")
        wavs[key] = wav.relative_to(ROOT)
    if limit is not None:
        if not 1 <= limit <= len(texts):
            raise ValueError(f"Choose between 1 and {len(texts)} test utterances")
        keys = sorted(texts)[:limit]
        texts = {k: texts[k] for k in keys}
        wavs = {k: wavs[k] for k in keys}
    speakers = {k: k.split("-")[0] for k in texts}
    if set(speakers.values()) & set(table(WORK / "data/train/spk2utt")):
        raise ValueError("Test speaker appears in training")
    if texts.keys() != wavs.keys():
        raise ValueError("Test transcript and recording keys differ")
    write_table(TEST / "text", texts.items())
    write_table(TEST / "wav.scp", wavs.items())
    write_table(TEST / "utt2spk", speakers.items())
    write_table(TEST / "spk2utt", [(s, " ".join(sorted(k for k in texts if speakers[k] == s)))
                                   for s in set(speakers.values())])
    kaldi("compute-mfcc-feats", "--config=" + config()["mfcc_config"],
          f"scp:{TEST}/wav.scp", ark(TEST / "raw.ark"))
    kaldi("copy-feats", ark(TEST / "raw.ark"), f"ark,scp:{TEST}/mfcc.ark,{TEST}/feats.scp")
    kaldi("feat-to-len", f"scp:{TEST}/feats.scp", f"ark,t:{TEST}/frames")
    kaldi("compute-cmvn-stats", f"--spk2utt=ark:{TEST}/spk2utt",
          f"scp:{TEST}/feats.scp", f"ark,scp:{TEST}/stats.ark,{TEST}/cmvn.scp")
    kaldi("apply-cmvn", f"--utt2spk=ark:{TEST}/utt2spk", f"scp:{TEST}/cmvn.scp",
          f"scp:{TEST}/feats.scp", ark(TEST / "cmvn.ark"))
    kaldi("add-deltas", ark(TEST / "cmvn.ark"), ark(TEST / "delta.ark"))
    ctx = settings()["lda_mllt"]["splice_context"]
    kaldi("splice-feats", f"--left-context={ctx}", f"--right-context={ctx}",
          ark(TEST / "cmvn.ark"), ark(TEST / "splice.ark"))
    kaldi("transform-feats", LDA / "final.mat", ark(TEST / "splice.ark"), ark(TEST / "lda.ark"))


def read_vectors(path):
    result = {}
    for line in path.read_text().splitlines():
        key, *values = line.split()
        if key in result:
            raise ValueError(f"Duplicate key {key} in {path}")
        result[key] = values
    return result


def best_path(model, folder, weight):
    if weight <= 0:
        raise ValueError("LM weight must be positive")
    stem = folder / f"lmwt-{weight}"
    ids, ali = stem.with_suffix(".ids"), stem.with_suffix(".ali")
    traceback = ["lattice-best-path", f"--acoustic-scale={1/weight}",
                 ark(folder / "lat.ark"), f"ark,t:{ids}", f"ark,t:{ali}"]
    log = kaldi(*traceback)
    frames = {u: int(n) for u, n in table(TEST / "frames").items()}
    words = read_vectors(ids)
    if words.keys() != frames.keys() or {u: len(a) for u, a in read_vectors(ali).items()} != frames:
        raise ValueError("Incomplete test-set traceback")
    symbols = {i: w for w, i in table(model / "graph/words.txt").items()}
    hyp = stem.with_suffix(".txt")
    write_table(hyp, [(u, " ".join(symbols[i] for i in seq)) for u, seq in words.items()])
    scoring = ["compute-wer", "--mode=strict", ark(TEST / "text"), ark(hyp)]
    score = kaldi(*scoring).strip()
    stem.with_suffix(".wer").write_text(score + "\n")
    stem.with_suffix(".log").write_text("$ " + shlex.join(traceback) + "\n" + log +
                                      "\n$ " + shlex.join(scoring) + "\n" + score + "\n")
    return score


def decode(model, run="baseline", beam=14, max_active=500, lm_weight=10):
    """Time the search separately from best-path extraction and reference scoring."""
    if model not in (MONO, DELTA, LDA):
        raise ValueError(f"Unknown acoustic model {model}")
    if not run or Path(run).name != run or run in (".", ".."):
        raise ValueError("Choose a single directory name for this run")
    if not isinstance(lm_weight, int) or lm_weight < 1:
        raise ValueError("LM weight must be a positive integer")
    folder = EVAL / model.name / run
    folder.mkdir(parents=True, exist_ok=True)
    feats = TEST / ("lda.ark" if model == LDA else "delta.ark")
    args = [f"--beam={beam}", "--lattice-beam=4", "--min-active=20", f"--max-active={max_active}",
            "--acoustic-scale=0.1", "--allow-partial=false"]
    command = ["gmm-latgen-faster", *args, model / "final.mdl", model / "graph/HCLG.fst",
               ark(feats), ark(folder / "lat.ark")]
    start = perf_counter()
    log = kaldi(*command)
    seconds = perf_counter() - start
    (folder / "search.log").write_text("$ " + shlex.join(list(map(str, command))) + "\n" + log)
    scores = {w: best_path(model, folder, w) for w in range(max(1, lm_weight - 2), lm_weight + 3)}
    decode_score_seconds = perf_counter() - start
    kaldi("lattice-depth-per-frame", ark(folder / "lat.ark"), f"ark,t:{folder}/depth.txt")
    lengths = {u: int(n) for u, n in table(TEST / "frames").items()}
    if {k: len(v) for k, v in read_vectors(folder / "depth.txt").items()} != lengths:
        raise ValueError("Lattice depth does not cover every test frame")
    report = dict(model=model.name, graph=str((model / "graph/HCLG.fst").relative_to(ROOT)),
                  feature_archive=feats.name, search_options=args, search_seconds=seconds,
                  decode_score_seconds=decode_score_seconds, num_jobs=1, lm_weight=lm_weight,
                  test_keys=sorted(lengths), scores=scores)
    (folder / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    return folder


if __name__ == "__main__":
    prepare_test()
    for model in (MONO, DELTA, LDA):
        output = decode(model)
        print(model.name, (output / "lmwt-10.wer").read_text())
