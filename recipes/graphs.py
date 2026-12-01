"""Compile classroom grammars and word-search HCLGs with the installed Rust tools."""
import argparse
from collections import Counter, defaultdict
from heapq import heappop, heappush
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from kaldi_rust import build_lexicon_fst

from recipes.acoustic import DELTA, LANG, LDA, MONO, TRAIN
from recipes.course import ASSETS, WORK, kaldi, table, write_table
from recipes.language_model import LanguageModel

ANIMAL = WORK / "graphs/animal"
SPEECH = WORK / "graphs/speech"


def info(graph):
    return dict(re.split(r"  +", line.strip(), maxsplit=1)
                for line in kaldi("fstinfo", graph).splitlines())


def animal_grammar(order):
    folder = ANIMAL / str(order)
    sentences = (ASSETS / "animal_corpus.txt").read_text().splitlines()
    arpa = folder / "animal.arpa"
    LanguageModel(sentences, order).write_arpa(arpa)
    graph = folder / "G.fst"
    kaldi("arpa2fst", f"--write-symbol-table={folder}/words.txt", arpa, graph)
    return graph


def read_graph(graph):
    """Read numeric fstprint rows, including omitted unit weights and final costs."""
    arcs, finals = [], {}
    for line in kaldi("fstprint", "--numeric=true", graph).splitlines():
        fields = line.split()
        if len(fields) <= 2:
            finals[int(fields[0])] = float(fields[1]) if len(fields) == 2 else 0.0
        else:
            src, dst, ilabel, olabel = map(int, fields[:4])
            cost = float(fields[4]) if len(fields) == 5 else 0.0
            arcs.append((src, dst, ilabel, olabel, cost))
    return arcs, finals


def sentence_cost(graph, sentence):
    """Compose a word chain with the animal G and find its lowest-cost final path."""
    words = table(graph.parent / "words.txt")
    # Without --disambig-symbol, arpa2fst retains explicit boundary arcs.
    tokens = ["<s>", *sentence.split(), "</s>"]
    if any(w not in words for w in tokens):
        return math.inf
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        arcs = [f"{i} {i+1} {words[w]} {words[w]}" for i, w in enumerate(tokens)]
        (folder / "chain.txt").write_text("\n".join([*arcs, str(len(tokens)), ""]))
        kaldi("fstcompile", folder / "chain.txt", folder / "chain.fst")
        result = folder / "composed.fst"
        kaldi("fstcompose", folder / "chain.fst", graph, result)
        start = int(info(result)["initial state"])
        edges, finals = read_graph(result)
    successors = defaultdict(list)
    for src, dst, _, _, cost in edges:
        if cost < 0:
            raise ValueError("Expected nonnegative costs in the animal grammar")
        successors[src].append((dst, cost))
    distances = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        cost, state = heappop(queue)
        if cost > distances[state]:
            continue
        for neighbor, weight in successors[state]:
            candidate = cost + weight
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                heappush(queue, (candidate, neighbor))
    return min((distances.get(s, math.inf) + w for s, w in finals.items()), default=math.inf)


def speech_language(order=3):
    """Build G from train text; keep dictionary pronunciations covered by the models."""
    SPEECH.mkdir(parents=True, exist_ok=True)
    sentences = list(table(TRAIN / "text").values())
    vocab = sorted({w for sentence in sentences for w in sentence.split()})
    words = {w: i for i, w in enumerate(["<eps>", *vocab, "<s>", "</s>", "<unk>", "#0"])}
    phones = {p: int(i) for p, i in table(LANG / "phones.txt").items()}
    pronunciations = []
    for line in (ASSETS / "lexicon.txt").read_text().splitlines():
        word, *pron = line.split()
        if word in vocab and all(p in phones for p in pron):
            pronunciations.append((word, tuple(pron)))
    variants = Counter(word for word, _ in pronunciations)
    if set(variants) != set(vocab):
        raise ValueError(f"Missing train pronunciations for {set(vocab) - set(variants)}")
    freq = Counter(pron for _, pron in pronunciations)
    prefixes = {pron[:n] for _, pron in pronunciations for n in range(1, len(pron))}
    used = Counter()
    entries = []
    for word, pron in pronunciations:
        suffix = []
        if freq[pron] > 1 or pron in prefixes:
            used[pron] += 1
            suffix = [f"#{used[pron]}"]
        entries.append(" ".join([word, str(1 / variants[word]), *pron, *suffix]))
    # Reserve one further symbol for optional silence, as in prepare_lang.sh.
    last = max(used.values(), default=0) + 1
    first = max(phones.values()) + 1
    phones.update({f"#{i}": first+i for i in range(last+1)})
    write_table(SPEECH / "phones.txt", phones.items())
    write_table(SPEECH / "words.txt", words.items())
    (SPEECH / "disambig.int").write_text("".join(f"{i}\n" for i in range(first, first+last+1)))
    lex = SPEECH / "lexiconp_disambig.txt"
    lex.write_text("\n".join(entries) + "\n")
    (SPEECH / "L_disambig.fst").write_bytes(build_lexicon_fst(
        lex, SPEECH / "phones.txt", SPEECH / "words.txt", silence_phone="SIL",
        silence_probability=0.5, silence_disambiguation=f"#{last}",
        disambiguation_pairs=[(phones["#0"], words["#0"])]))
    arpa = SPEECH / "train.arpa"
    LanguageModel(sentences, order).write_arpa(arpa)
    kaldi("arpa2fst", "--disambig-symbol=#0", f"--read-symbol-table={SPEECH}/words.txt",
          arpa, SPEECH / "G.fst")
    with TemporaryDirectory(dir=SPEECH) as tmp:
        d = Path(tmp)
        kaldi("fsttablecompose", SPEECH / "L_disambig.fst", SPEECH / "G.fst", d / "lg")
        kaldi("fstdeterminizestar", "--use-log=true", d / "lg", d / "det")
        kaldi("fstminimizeencoded", d / "det", d / "min")
        kaldi("fstpushspecial", d / "min", SPEECH / "LG.fst")


def compile_hclg(model):
    """Expand CLG with the model's actual tree geometry, then add HMM self-loops."""
    folder = model / "graph"
    folder.mkdir(parents=True, exist_ok=True)
    tree, mdl = model / "tree", model / "final.mdl"
    geometry = dict(line.split() for line in kaldi("tree-info", tree).splitlines())
    with TemporaryDirectory(dir=folder) as tmp:
        d = Path(tmp)
        kaldi("fstcomposecontext", f"--context-size={geometry['context-width']}",
              f"--central-position={geometry['central-position']}",
              f"--read-disambig-syms={SPEECH}/disambig.int",
              folder / "ilabels", SPEECH / "LG.fst", d / "context")
        kaldi("fstarcsort", "--sort_type=ilabel", d / "context", folder / "CLG.fst")
        kaldi("make-h-transducer", f"--disambig-syms-out={d}/tids", folder / "ilabels",
              tree, mdl, folder / "Ha.fst")
        kaldi("fsttablecompose", folder / "Ha.fst", folder / "CLG.fst", d / "composed")
        kaldi("fstdeterminizestar", "--use-log=true", d / "composed", d / "det")
        kaldi("fstrmsymbols", d / "tids", d / "det", d / "stripped")
        kaldi("fstrmepslocal", d / "stripped", d / "noeps")
        kaldi("fstminimizeencoded", d / "noeps", d / "min")
        kaldi("add-self-loops", "--self-loop-scale=0.1", mdl, d / "min", d / "looped")
        kaldi("fstconvert", "--fst_type=const", d / "looped", d / "HCLG.fst")
        if int(info(d / "HCLG.fst")["# of final states"]) < 1:
            raise ValueError(f"No complete word path for {model.name}")
        (d / "HCLG.fst").replace(folder / "HCLG.fst")
    shutil.copyfile(SPEECH / "words.txt", folder / "words.txt")
    return folder / "HCLG.fst"


def check_decode(model, features):
    """Require complete word paths for both chapter-two training recordings."""
    folder = model / "graph"
    words_out, ali_out = folder / "decoded.txt", folder / "decoded.ali"
    kaldi("gmm-decode-faster", "--allow-partial=false", "--acoustic-scale=0.1",
          model / "final.mdl", folder / "HCLG.fst", f"ark:{features}",
          f"ark,t:{words_out}", f"ark,t:{ali_out}")
    symbols = {i: w for w, i in table(folder / "words.txt").items()}
    hypothesis = {u: [symbols[i] for i in ids.split()] for u, ids in table(words_out).items()}
    lengths = {u: len(ids.split()) for u, ids in table(ali_out).items()}
    expected = {u: int(n) for u, n in table(TRAIN / "frames").items()}
    if lengths != expected or hypothesis.keys() != expected.keys():
        raise ValueError("Incomplete decode on training recordings")
    vocab = {w for transcript in table(TRAIN / "text").values() for w in transcript.split()}
    if any(not words or not set(words) <= vocab for words in hypothesis.values()):
        raise ValueError("Decoded path contains an unexpected word")
    return hypothesis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["animal", "speech", "mono", "deltas", "lda_mllt", "all"])
    parser.add_argument("--speech-order", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    stage = args.stage
    if stage in ("all", "animal"):
        for order in (2, 3):
            print(animal_grammar(order))
    if stage in ("all", "speech"):
        speech_language(args.speech_order)
    for model in (MONO, DELTA, LDA):
        if stage in ("all", model.name):
            print(compile_hclg(model))
            check_decode(model, LDA / "features.ark" if model == LDA else MONO / "delta.ark")
