"""Build the position-dependent language directory inspected in lessons 2.1–2.2."""
from collections import Counter
import shutil

from kaldi_rust import build_lexicon_fst

from recipes.course import ASSETS, WORK, config, table, write_table
from recipes.language_model import LanguageModel


def position_phones(pron):
    if len(pron) == 1:
        return (pron[0] + "_S",)
    return (pron[0] + "_B", *(p + "_I" for p in pron[1:-1]), pron[-1] + "_E")


def build_inspection_directory():
    """Use real course inputs to build a small counterpart to upstream prepare_lang."""
    base = WORK / "language-inspection"
    local, lang = base / "local", base / "lang"
    dictionary, groups = local / "dict", lang / "phones"
    for folder in (dictionary, groups):
        folder.mkdir(parents=True, exist_ok=True)

    def lines(path, rows):
        path.write_text("".join(str(row) + "\n" for row in rows))

    shutil.copyfile(ASSETS / "lexicon.txt", dictionary / "lexicon.txt")
    shutil.copyfile(ASSETS.parent / "conf/course.json", base / "course.json")
    for split in config()["splits"]:
        lines(local / f"waves.{split}", table(WORK / "data" / split / "wav.scp").values())
    sentences = list(table(WORK / "data/train/text").values())
    lm = LanguageModel(sentences, order=3)
    lm.write_arpa(local / "train.arpa")

    entries = [line.split() for line in (dictionary / "lexicon.txt").read_text().splitlines()]
    word_counts = Counter(word for word, *pron in entries)
    words = {w: i for i, w in enumerate(["<eps>", *sorted(word_counts), "<s>", "</s>", "<unk>", "#0"])}
    write_table(lang / "words.txt", words.items())
    lines(dictionary / "lexiconp.txt", (" ".join([w, str(1 / word_counts[w]), *p]) for w, *p in entries))
    lines(lang / "oov.txt", ["<unk>"])
    lines(lang / "oov.int", [words["<unk>"]])
    lines(lang / "arpa_oov.txt", sorted(set(lm.counts[()]) - set(word_counts) - {"</s>"}))

    bases = sorted({phone for _, *pron in entries for phone in pron})
    sets = [["SIL"], *[[f"{p}_{s}" for s in "BIES"] for p in bases]]
    boundaries = {"B": "begin", "I": "internal", "E": "end", "S": "singleton"}
    lines(dictionary / "nonsilence_phones.txt", bases)
    lines(dictionary / "silence_phones.txt", ["SIL"])
    lines(dictionary / "optional_silence.txt", ["SIL"])
    positioned = [(w, position_phones(p)) for w, *p in entries]
    pronunciation_counts = Counter(p for _, p in positioned)
    prefixes = {p[:i] for _, p in positioned for i in range(1, len(p))}
    used = Counter()
    ordinary, disambiguated = [], []
    for word, pron in positioned:
        row = " ".join([word, str(1 / word_counts[word]), *pron])
        ordinary.append(row)
        if pronunciation_counts[pron] > 1 or pron in prefixes:
            used[pron] += 1
            row += f" #{used[pron]}"
        disambiguated.append(row)
    silence_disambig = max(used.values(), default=0) + 1
    disambig = [f"#{i}" for i in range(silence_disambig + 1)]
    phones = {p: i for i, p in enumerate(["<eps>", *(p for family in sets for p in family), *disambig])}
    write_table(lang / "phones.txt", phones.items())

    def phone_rows(name, rows, csl=False):
        lines(groups / f"{name}.txt", (" ".join(row) for row in rows))
        lines(groups / f"{name}.int", (" ".join(str(phones[p]) for p in row) for row in rows))
        if csl:
            lines(groups / f"{name}.csl", [":".join(str(phones[p]) for row in rows for p in row)])

    phone_rows("silence", [["SIL"]], True)
    phone_rows("optional_silence", [["SIL"]], True)
    phone_rows("context_indep", [["SIL"]], True)
    phone_rows("nonsilence", sets[1:], True)
    phone_rows("disambig", [[p] for p in disambig], True)
    phone_rows("sets", sets)
    phone_rows("extra_questions", [sets[0], *[list(column) for column in zip(*sets[1:])]])
    for ext, symbolic in (("txt", True), ("int", False)):
        def phone_label(p):
            return p if symbolic else str(phones[p])
        lines(groups / f"roots.{ext}", ("shared split " + " ".join(map(phone_label, row)) for row in sets))
        lines(groups / f"word_boundary.{ext}", (phone_label(p) + " " + (boundaries[p[-1]] if "_" in p else "nonword")
                                                for row in sets for p in row))
        lines(groups / f"align_lexicon.{ext}", (" ".join([w if symbolic else str(words[w])] * 2 +
                                                       [phone_label(p) for p in pron]) for w, pron in positioned))
    for filename, rows in (("lexiconp", ordinary), ("lexiconp_disambig", disambiguated)):
        lines(lang / f"{filename}.txt", rows)
    for name, lexicon, extra in (
        ("L", "lexiconp", {}),
        ("L_disambig", "lexiconp_disambig", dict(silence_disambiguation=disambig[-1],
                                                 disambiguation_pairs=[(phones["#0"], words["#0"])])),
    ):
        (lang / f"{name}.fst").write_bytes(build_lexicon_fst(
            lang / f"{lexicon}.txt", lang / "phones.txt", lang / "words.txt",
            silence_phone="SIL", silence_probability=0.5, **extra))
    topology = ["<Topology>"]
    for family, states in ((sets[0], 5), ([p for row in sets[1:] for p in row], 3)):
        ids = " ".join(map(str, (phones[p] for p in family)))
        topology += ["<TopologyEntry>", f"<ForPhones> {ids} </ForPhones>"]
        for n in range(states):
            topology.append(f"<State> {n} <PdfClass> {n} <Transition> {n} 0.5 <Transition> {n+1} 0.5 </State>")
        topology += [f"<State> {states} </State>", "</TopologyEntry>"]
    lines(lang / "topo", [*topology, "</Topology>"])
    return base
