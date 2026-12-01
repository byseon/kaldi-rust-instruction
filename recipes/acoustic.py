"""Small, single-job GMM-HMM training recipe for lessons 2.6–2.11."""
import argparse
from contextlib import contextmanager
from itertools import groupby
import json
import shlex

from recipes.course import ASSETS, ROOT, WORK, kaldi, table, write_table

EXP = WORK / "exp"
TRAIN = WORK / "data/train"
MONO = EXP / "mono"
DELTA = EXP / "deltas"
LDA = EXP / "lda_mllt"
LANG = EXP / "lang"


def settings():
    return json.loads((ROOT / "conf/acoustic.json").read_text())


def ark(path):
    return f"ark:{path}"


@contextmanager
def experiment(folder):
    folder.mkdir(parents=True, exist_ok=True)
    options = settings()[folder.name]
    (folder / "settings.json").write_text(json.dumps(options, indent=2) + "\n")
    with (folder / "train.log").open("w") as log:
        def run(command, *args):
            print("$", shlex.join([command, *map(str, args)]), file=log, flush=True)
            message = kaldi(command, *args)
            print(message.strip(), file=log)
            return message
        yield run, options


def prepare_language(run):
    # Keep the workshop's phone sequence but discard all reference frame times.
    # The graph accepts just that utterance's phones; alignment estimates durations.
    labels = table(ASSETS / "reference-phones.txt")
    transcripts = {}
    for utt in table(TRAIN / "text"):
        transcripts[utt] = [label.split("_")[0] for label, _ in groupby(labels[utt].split())]
    phones = sorted({p for seq in transcripts.values() for p in seq})
    ids = {p: i for i, p in enumerate(phones, start=1)}
    LANG.mkdir(parents=True, exist_ok=True)
    write_table(LANG / "phones.txt", [("<eps>", 0), *ids.items()])
    write_table(LANG / "text.int", [(u, " ".join(str(ids[p]) for p in seq))
                                    for u, seq in transcripts.items()])
    integers = list(ids.values())
    group = " ".join(map(str, integers))
    # One emitting state per phone keeps the minimum occupancy reasonable on two clips.
    (LANG / "topo").write_text(
        f"<Topology> <TopologyEntry> <ForPhones> {group} </ForPhones>\n"
        "<State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>\n"
        "<State> 1 </State> </TopologyEntry> </Topology>\n")
    (LANG / "sets.int").write_text("".join(f"{i}\n" for i in integers))
    (LANG / "roots.int").write_text("".join(f"shared split {i}\n" for i in integers))
    (LANG / "L.txt").write_text("".join(f"0 0 {i} {i}\n" for i in integers) + "0\n")
    run("fstcompile", LANG / "L.txt", LANG / "L.fst")


def compile_graphs(run, folder):
    run("compile-train-graphs", folder / "tree", folder / "0.mdl", LANG / "L.fst",
        ark(LANG / "text.int"), ark(folder / "graphs.ark"))


def check_alignment(path):
    expected = {u: int(n) for u, n in table(TRAIN / "frames").items()}
    actual = {u: len(ids.split()) for u, ids in table(path).items()}
    if actual != expected:
        raise ValueError(f"Alignment frame counts differ: {actual} vs {expected}")


def align(run, folder, model, feats, name):
    path = folder / name
    run("gmm-align-compiled", "--acoustic-scale=0.1", "--beam=200", "--retry-beam=1000",
        model, ark(folder / "graphs.ark"), ark(feats), f"ark,t:{path}")
    check_alignment(path)


def update(run, folder, model, feats, ali, target, output):
    check_alignment(ali)
    stats = folder / (output.stem + ".acc")
    run("gmm-acc-stats-ali", model, ark(feats), ark(ali), stats)
    run("gmm-est", f"--mix-up={target}", "--min-count=4", "--min-gaussian-occupancy=2",
        f"--write-occs={output.with_suffix('.occs')}", model, stats, output)


def finish(run, folder, feats, target):
    # Update once after splitting so that each new mixture sees real observations.
    update(run, folder, folder / "0.mdl", feats, folder / "seed.ali", target, folder / "1.mdl")
    align(run, folder, folder / "1.mdl", feats, "1.ali")
    update(run, folder, folder / "1.mdl", feats, folder / "1.ali", 0, folder / "final.mdl")
    align(run, folder, folder / "final.mdl", feats, "final.ali")


def monophones():
    with experiment(MONO) as (run, opts):
        prepare_language(run)
        run("apply-cmvn", f"--utt2spk=ark:{TRAIN}/utt2spk", f"scp:{TRAIN}/cmvn.scp",
            f"scp:{TRAIN}/feats.scp", ark(MONO / "cmvn.ark"))
        feats = MONO / "delta.ark"
        run("add-deltas", ark(MONO / "cmvn.ark"), ark(feats))
        dim = run("feat-to-dim", ark(feats), "-").strip()
        run("gmm-init-mono", f"--train-feats=ark:{feats}", LANG / "topo", dim,
            MONO / "0.mdl", MONO / "tree")
        compile_graphs(run, MONO)
        run("align-equal-compiled", ark(MONO / "graphs.ark"), ark(feats), f"ark,t:{MONO}/seed.ali")
        finish(run, MONO, feats, opts["gaussians"])


def context_model(run, folder, previous, feats, leaves):
    stats, questions = folder / "tree.acc", folder / "questions.int"
    run("acc-tree-stats", previous / "final.mdl", ark(feats), ark(previous / "final.ali"), stats)
    run("cluster-phones", "--pdf-class-list=0", stats, LANG / "sets.int", questions)
    run("compile-questions", LANG / "topo", questions, folder / "questions.qst")
    run("build-tree", f"--max-leaves={leaves}", "--thresh=0", "--cluster-thresh=0",
        "--round-num-leaves=false", stats, LANG / "roots.int", folder / "questions.qst",
        LANG / "topo", folder / "tree")
    run("gmm-init-model", folder / "tree", stats, LANG / "topo", folder / "0.mdl")
    run("convert-ali", previous / "final.mdl", folder / "0.mdl", folder / "tree",
        ark(previous / "final.ali"), f"ark,t:{folder}/seed.ali")
    compile_graphs(run, folder)


def triphones():
    feats = MONO / "delta.ark"
    with experiment(DELTA) as (run, opts):
        context_model(run, DELTA, MONO, feats, opts["leaves"])
        finish(run, DELTA, feats, opts["gaussians"])


def lda_mllt():
    with experiment(LDA) as (run, opts):
        splice, projected, feats = [LDA / f"{name}.ark" for name in ("splice", "lda", "features")]
        context = opts["splice_context"]
        run("splice-feats", f"--left-context={context}", f"--right-context={context}",
            ark(MONO / "cmvn.ark"), ark(splice))
        run("ali-to-post", ark(DELTA / "final.ali"), ark(LDA / "delta.post"))
        run("acc-lda", DELTA / "final.mdl", ark(splice), ark(LDA / "delta.post"), LDA / "lda.acc")
        run("est-lda", f"--dim={opts['lda_dim']}", LDA / "lda.mat", LDA / "lda.acc")
        run("transform-feats", LDA / "lda.mat", ark(splice), ark(projected))
        context_model(run, LDA, DELTA, projected, opts["leaves"])
        update(run, LDA, LDA / "0.mdl", projected, LDA / "seed.ali", opts["gaussians"], LDA / "1.mdl")
        align(run, LDA, LDA / "1.mdl", projected, "1.ali")
        run("ali-to-post", ark(LDA / "1.ali"), ark(LDA / "1.post"))
        run("gmm-acc-mllt", "--rand-prune=0", LDA / "1.mdl", ark(projected),
            ark(LDA / "1.post"), LDA / "mllt.acc")
        run("est-mllt", LDA / "mllt.mat", LDA / "mllt.acc")
        run("compose-transforms", LDA / "mllt.mat", LDA / "lda.mat", LDA / "final.mat")
        run("transform-feats", LDA / "final.mat", ark(splice), ark(feats))
        run("gmm-transform-means", LDA / "mllt.mat", LDA / "1.mdl", LDA / "2.mdl")
        update(run, LDA, LDA / "2.mdl", feats, LDA / "1.ali", 0, LDA / "final.mdl")
        align(run, LDA, LDA / "final.mdl", feats, "final.ali")


if __name__ == "__main__":
    stages = {"mono": monophones, "deltas": triphones, "lda_mllt": lda_mllt}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*stages, "all"])
    stage = parser.parse_args().stage
    for name, train in stages.items():
        if stage in ("all", name):
            train()
            print(name, EXP / name / "final.mdl")
