"""One fMLLR/SAT update for the lesson 0.1 installation demo."""
import shutil

from recipes.acoustic import LDA, TRAIN, ark, update
from recipes.course import WORK, kaldi, table
from recipes.evaluation import EVAL, TEST, best_path
from recipes.graphs import compile_hclg


def speaker_features(folder, data, model, features, alignment):
    """Estimate one diagonal affine transform per speaker from aligned frames."""
    folder.mkdir(parents=True, exist_ok=True)
    expected = {u: int(n) for u, n in table(data / "frames").items()}
    counts = {u: len(seq.split()) for u, seq in table(alignment).items()}
    if counts != expected:
        raise ValueError("First-pass frame alignment does not match the features")
    post = folder / "post.ark"
    transforms = folder / "transforms.ark"
    adapted = folder / "features.ark"
    kaldi("ali-to-post", ark(alignment), ark(post))
    kaldi("gmm-est-fmllr", "--fmllr-update-type=diag", f"--spk2utt=ark:{data}/spk2utt",
          model, ark(features), ark(post), f"ark,t:{transforms}")
    kaldi("transform-feats", f"--utt2spk=ark:{data}/utt2spk", ark(transforms),
          ark(features), ark(adapted))
    kaldi("feat-to-len", ark(adapted), f"ark,t:{folder}/frames")
    if table(folder / "frames") != table(data / "frames"):
        raise ValueError("Adapted feature archive lost frames")
    return adapted


def run():
    sat = WORK / "exp/sat"
    initial = LDA / "final.mdl"
    train_ali = LDA / "final.ali"
    train_feats = speaker_features(sat / "train", TRAIN, initial, LDA / "features.ark", train_ali)
    model = sat / "final.mdl"
    update(kaldi, sat, initial, train_feats, train_ali, 0, model)
    shutil.copyfile(LDA / "tree", sat / "tree")
    graph = compile_hclg(sat)

    # These transition IDs come from the baseline word search on held-out audio.
    first_pass = EVAL / "lda_mllt/baseline/lmwt-10.ali"
    test_feats = speaker_features(sat / "test", TEST, model, TEST / "lda.ark", first_pass)
    output = EVAL / "sat/demo"
    output.mkdir(parents=True, exist_ok=True)
    kaldi("gmm-latgen-faster", "--beam=14", "--lattice-beam=4", "--min-active=20",
          "--max-active=500", "--acoustic-scale=0.1", "--allow-partial=false",
          model, graph, ark(test_feats), ark(output / "lat.ark"))
    print("sat", best_path(sat, output, 10))


if __name__ == "__main__":
    run()
