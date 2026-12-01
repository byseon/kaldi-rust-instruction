"""Inspect actual word arcs and phone durations in a held-out decoder run."""
from collections import defaultdict

import numpy as np

from recipes.course import kaldi, table
from recipes.acoustic import ark
from recipes.intervals import ctm_rows


def lattice_arcs(folder, model, key):
    """Read a single compact lattice from a text archive produced at unit scales."""
    path = folder / "lattices.txt"
    kaldi("lattice-scale", "--lm-scale=1", "--acoustic-scale=1",
          ark(folder / "lat.ark"), f"ark,t:{path}")
    words = {i: w for w, i in table(model / "graph/words.txt").items()}
    arcs = []
    for block in path.read_text().strip().split("\n\n"):
        utterance, *rows = block.splitlines()
        if utterance.strip() != key:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) == 4:
                src, dst, label, weight = fields
                graph, acoustic, _ = weight.split(",")
                arcs.append((int(src), int(dst), words[label], float(graph), float(acoustic)))
        return arcs
    raise KeyError(key)


def phone_summary(folder, model):
    rows = ctm_rows(folder / "lmwt-10.ali", folder / "best-path.ctm", model)
    durations = defaultdict(list)
    for phones in rows.values():
        for start, end, phone in phones:
            durations[phone].append(round((end - start) * 100))
    frames = sum(map(sum, durations.values()))
    summary = []
    for phone, lengths in sorted(durations.items()):
        summary.append((phone, len(lengths), 100 * sum(lengths) / frames,
                        np.median(lengths), np.mean(lengths), np.percentile(lengths, 95)))
    edges = [(key, phones[0][2], phones[-1][2]) for key, phones in rows.items()]
    return summary, edges
