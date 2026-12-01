"""Read Kaldi phone CTM, recover word spans and export verifiable Praat tiers."""
from collections import defaultdict
from functools import lru_cache
import math

from praatio import textgrid
import soundfile as sf
from kaldi_rust import build_lexicon_fst

from recipes.acoustic import LANG, LDA, TRAIN, ark
from recipes.course import ASSETS, ROOT, kaldi, table, write_table
from recipes.evaluation import EVAL, EXTRA, TEST, read_vectors


def dictionary():
    entries = defaultdict(list)
    for file in (ASSETS / "lexicon.txt", EXTRA / "lexicon.txt"):
        for line in file.read_text().splitlines():
            word, *pron = line.split()
            entries[word].append(tuple(pron))
    return entries


def ctm_rows(alignments, output, model=LDA):
    kaldi("ali-to-phones", "--ctm-output=true", "--frame-shift=0.01", model / "final.mdl",
          ark(alignments), output)
    symbols = {i: p for p, i in table(LANG / "phones.txt").items()}
    rows = defaultdict(list)
    for line in output.read_text().splitlines():
        key, channel, start, duration, phone = line.split()
        end = round(float(start) + float(duration), 3)
        rows[key].append((float(start), end, symbols[phone]))
    return rows


def word_intervals(rows, transcript, lexicon):
    """Match one whole dictionary pronunciation per word, allowing silence between words."""
    phones = tuple(p for _, _, p in rows)
    words = transcript.split()

    @lru_cache(None)
    def match(w, i):
        while i < len(phones) and phones[i] == "SIL":
            i += 1
        if w == len(words):
            return () if i == len(phones) else None
        for pron in lexicon[words[w]]:
            j = i + len(pron)
            if phones[i:j] == pron:
                rest = match(w + 1, j)
                if rest is not None:
                    return ((rows[i][0], rows[j-1][1], words[w]), *rest)
        return None

    spans = match(0, 0)
    if spans is None:
        raise ValueError(f"Phones do not spell the complete transcript: {transcript}")
    return list(spans)


def export_grids(ali, transcripts, data, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = ctm_rows(ali, output / "phones.ctm")
    if rows.keys() != transcripts.keys():
        raise ValueError("Transcript and CTM keys differ")
    wavs = table(data / "wav.scp")
    frames = table(data / "frames")
    lexicon = dictionary()
    for key, phones in rows.items():
        end = sf.info(ROOT / wavs[key]).duration
        if not math.isclose(phones[-1][1], int(frames[key]) * .01, abs_tol=.001):
            raise ValueError(f"CTM does not cover all feature frames: {key}")
        words = word_intervals(phones, transcripts[key], lexicon)
        sentence = [(words[0][0], words[-1][1], transcripts[key])] if words else []
        tiers = {"phones": phones, "words": words, "sentence": sentence}
        grid = textgrid.Textgrid()
        for name, spans in tiers.items():
            grid.addTier(textgrid.IntervalTier(name, spans, 0, end))
        path = output / f"{key}.TextGrid"
        grid.save(str(path), format="long_textgrid", includeBlankSpaces=True)
        recovered = textgrid.openTextgrid(str(path), includeEmptyIntervals=False)
        if any([tuple(e) for e in recovered.getTier(n).entries] != spans for n, spans in tiers.items()):
            raise ValueError(f"TextGrid round-trip mismatch: {key}")
    return output


def train_grids():
    return export_grids(LDA / "final.ali", table(TRAIN / "text"), TRAIN, EVAL / "train_grids")


def test_alignment():
    """Align covered references; separately export every open-search best path."""
    out = EVAL / "test_forced"
    out.mkdir(parents=True, exist_ok=True)
    baseline = EVAL / "lda_mllt/baseline"
    hypotheses = {u: " ".join(ws) for u, ws in read_vectors(baseline / "lmwt-10.txt").items()}
    export_grids(baseline / "lmwt-10.ali", hypotheses,
                 TEST, EVAL / "test_decoded")
    supported = set(table(LANG / "phones.txt"))
    lexicon = dictionary()
    refs = table(TEST / "text")
    vocab = {w for ref in refs.values() for w in ref.split()}
    valid = {w: [p for p in lexicon[w] if set(p) <= supported] for w in vocab}
    missing = {k: sorted({w for w in ref.split() if not valid[w]}) for k, ref in refs.items()}
    covered = {k: ref for k, ref in refs.items() if not missing[k]}
    write_table(out / "coverage.txt", [(k, "covered" if not ws else "uncovered " + " ".join(ws))
                                       for k, ws in missing.items()])
    if not covered:
        raise ValueError("No complete test reference can be represented by this model")
    words = sorted({w for ref in covered.values() for w in ref.split()})
    ids = {w: n for n, w in enumerate(words, 1)}
    write_table(out / "words.txt", [("<eps>", 0), *ids.items()])
    pronunciations = [f"{w} {1/len(valid[w])} {' '.join(p)}\n" for w in words for p in valid[w]]
    (out / "lexiconp.txt").write_text("".join(pronunciations))
    (out / "L.fst").write_bytes(build_lexicon_fst(
        out / "lexiconp.txt", LANG / "phones.txt", out / "words.txt",
        silence_phone="SIL", silence_probability=.5))
    write_table(out / "ref.int", [(k, " ".join(str(ids[w]) for w in ref.split()))
                                  for k, ref in covered.items()])
    kaldi("compile-train-graphs", LDA / "tree", LDA / "final.mdl", out / "L.fst",
          ark(out / "ref.int"), ark(out / "ref-graphs.ark"))
    kaldi("gmm-align-compiled", "--acoustic-scale=0.1", "--beam=100", "--retry-beam=1000",
          LDA / "final.mdl", ark(out / "ref-graphs.ark"), ark(TEST / "lda.ark"),
          f"ark,t:{out}/ref.ali")
    return export_grids(out / "ref.ali", covered, TEST, out)


def pronunciation_table(directory, key):
    """Recover each word's realized phone sequence and possible dictionary spellings."""
    grid = textgrid.openTextgrid(str(directory / f"{key}.TextGrid"), includeEmptyIntervals=False)
    phones = grid.getTier("phones").entries
    candidates = defaultdict(set)
    for spelling, variants in dictionary().items():
        for pron in variants:
            candidates[pron].add(spelling)
    result = []
    for start, end, word in grid.getTier("words").entries:
        pron = tuple(p.label for p in phones if start <= p.start and p.end <= end)
        choices = sorted(candidates[pron])
        if word not in choices:
            raise ValueError(f"{key}: {word} has no dictionary match for {pron}")
        result.append((start, end, " ".join(pron), " ".join(choices), word))
    path = directory / f"{key}.pronunciations.tsv"
    with path.open("w") as stream:
        stream.write("start_s\tend_s\tphones\tcandidates\tword\n")
        for row in result:
            print(*row, sep="\t", file=stream)
    return path
