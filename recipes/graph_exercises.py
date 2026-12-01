"""Inspect and edit the small animal grammars used in the graph lessons."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from recipes.course import kaldi, table
from recipes.graphs import info, read_graph


def compile_variant(graph, output, arcs):
    """Compile edited numeric arcs while preserving the original state IDs and finals."""
    if output.parent.resolve() == graph.parent.resolve():
        raise ValueError("Place the experiment in its own directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    start = int(info(graph)["initial state"])
    _, finals = read_graph(graph)
    # fstcompile takes its start state from the first row. Sort other rows by label.
    ordered = sorted(arcs, key=lambda a: (a[0] != start, a[0], a[2], a[1]))
    rows = [" ".join(map(str, arc)) for arc in ordered]
    rows.extend(f"{state} {cost}" for state, cost in finals.items())
    with TemporaryDirectory() as temp:
        source = Path(temp) / "edit.txt"
        source.write_text("\n".join(rows) + "\n")
        kaldi("fstcompile", "--keep_state_numbering=true", source, output)
    copyfile(graph.with_name("words.txt"), output.with_name("words.txt"))
    return output


def compose_sentence(graph, sentence, folder):
    """Write the linear word acceptor and its composition with the actual grammar."""
    words = table(graph.with_name("words.txt"))
    tokens = ["<s>", *sentence.split(), "</s>"]
    rows = [f"{i} {i + 1} {words[w]} {words[w]}" for i, w in enumerate(tokens)]
    folder.mkdir(parents=True, exist_ok=True)
    source, chain, composed = (folder / name for name in ("chain.txt", "chain.fst", "composed.fst"))
    source.write_text("\n".join([*rows, str(len(tokens)), ""]))
    kaldi("fstcompile", source, chain)
    kaldi("fstcompose", chain, graph, composed)
    return chain, composed


def shortest_trace(composed):
    """Recover the best accepting path in this acyclic sentence composition."""
    with TemporaryDirectory() as temp:
        ordered = Path(temp) / "ordered.fst"
        kaldi("fsttopsort", composed, ordered)
        arcs, finals = read_graph(ordered)
        start = int(info(ordered)["initial state"])
    costs = {start: 0.0}
    incoming = {}
    for arc in sorted(arcs):
        src, dst, _, _, cost = arc
        if src >= dst:
            raise ValueError("Expected a topologically sorted sentence graph")
        candidate = costs.get(src, float("inf")) + cost
        if candidate < costs.get(dst, float("inf")):
            costs[dst] = candidate
            incoming[dst] = arc
    end = min(finals, key=lambda state: costs[state] + finals[state])
    final_cost = finals[end]
    path = []
    while end != start:
        arc = incoming[end]
        path.append(arc)
        end = arc[0]
    return list(reversed(path)), final_cost


def plot_connections(graph, ax):
    """Draw every connection by source/destination ID, including backoff arcs."""
    arcs, _ = read_graph(graph)
    for is_epsilon, marker, label in ((False, "o", "word"), (True, "x", "<eps>")):
        pairs = [(s, t) for s, t, symbol, _, _ in arcs if (symbol == 0) == is_epsilon]
        if pairs:
            x, y = zip(*pairs)
            ax.scatter(x, y, s=20, marker=marker, label=label)
    ax.set(xlabel="source state", ylabel="destination state")
    ax.legend()


def draw_bigram(arcs, state_name, finals, ax):
    """Draw the animal history states with their backoff hub at the center."""
    import math
    from matplotlib.lines import Line2D

    hub, = [state for state, word in state_name.items() if word == "<backoff>"]
    outer = sorted(set(state_name) - {hub})
    positions = {hub: (0, 0)}
    for index, state in enumerate(outer):
        angle = 2 * math.pi * index / len(outer)
        positions[state] = (math.cos(angle), math.sin(angle))
    for src, dst, label, _, _ in arcs:
        color = "#ae5400" if label == 0 else "#28557a"
        ax.annotate("", xy=positions[dst], xytext=positions[src],
                    arrowprops=dict(arrowstyle="-|>", color=color, alpha=0.6,
                                    connectionstyle="arc3,rad=0.13", shrinkA=12, shrinkB=12))
    for state, (x, y) in positions.items():
        ax.scatter(x, y, s=340, facecolor="white", edgecolor="black", zorder=3)
        if state in finals:
            ax.scatter(x, y, s=245, facecolor="none", edgecolor="black", zorder=4)
        ax.text(x, y, str(state), ha="center", va="center", zorder=5)
        ax.text(1.15*x, 1.12*y if state != hub else -0.10, state_name[state],
                ha="center", va="center", fontsize=8)
    ax.legend(handles=[Line2D([], [], color="#28557a", label="word"),
                       Line2D([], [], color="#ae5400", label="<eps>")], loc="upper right")
    ax.set(xlim=(-1.4, 1.4), ylim=(-1.25, 1.25), aspect="equal")
    ax.axis("off")
