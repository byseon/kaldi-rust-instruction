"""A small interpolated Witten–Bell model for hand-checking ARPA tables."""
from collections import Counter, defaultdict
from math import log10


class LanguageModel:
    def __init__(self, sentences, order=2, boundaries=True):
        if order < 1:
            raise ValueError("order must be positive")
        self.order = order
        self.boundaries = boundaries
        self.counts = defaultdict(Counter)
        for sentence in sentences:
            words = sentence.split()
            if boundaries:
                words = ["<s>", *words, "</s>"]
            for i, word in enumerate(words):
                if word == "<s>":
                    continue
                for n in range(min(order - 1, i) + 1):
                    self.counts[tuple(words[i-n:i])][word] += 1
        self.counts[()]["<unk>"] += 1

    def backoff(self, history):
        counts = self.counts.get(history, {})
        return len(counts) / (sum(counts.values()) + len(counts)) if counts else 1.0

    def prob(self, word, history=()):
        history = tuple(history)[-(self.order - 1):] if self.order > 1 else ()
        base = self.counts[()]
        if word not in base:
            word = "<unk>"
        if not history:
            return base[word] / sum(base.values())
        counts = self.counts.get(history, {})
        weight = self.backoff(history)
        observed = counts.get(word, 0) / max(1, sum(counts.values()) + len(counts))
        return observed + weight * self.prob(word, history[1:])

    def score(self, sentence):
        words = sentence.split()
        history = ["<s>"] if self.boundaries else []
        if self.boundaries:
            words.append("</s>")
        total = 0.0
        for word in words:
            total += log10(self.prob(word, history))
            history.append(word)
        return total

    def write_arpa(self, path):
        sections = [dict() for _ in range(self.order)]
        if self.boundaries:
            sections[0][("<s>",)] = -99.0
        for history, counts in self.counts.items():
            for word in counts:
                sections[len(history)][(*history, word)] = log10(self.prob(word, history))
        lines = ["\\data\\"]
        lines.extend(f"ngram {n}={len(rows)}" for n, rows in enumerate(sections, 1))
        for n, rows in enumerate(sections, 1):
            lines.extend(["", f"\\{n}-grams:"])
            for gram, logp in sorted(rows.items()):
                fields = [f"{logp:.7f}", " ".join(gram)]
                if n < self.order:
                    fields.append(f"{log10(self.backoff(gram)):.7f}")
                lines.append("\t".join(fields))
        lines.extend(["", "\\end\\", ""])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines))
