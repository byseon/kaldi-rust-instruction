"""Small audio and language-model experiments for the introductory labs."""
import numpy as np
import soundfile as sf

from recipes.language_model import LanguageModel


def downsample_8k(source, destination):
    """Low-pass a mono 16 kHz recording before keeping every second sample."""
    samples, rate = sf.read(source)
    if rate != 16000 or samples.ndim != 1:
        raise ValueError("Expected a 16 kHz mono recording")
    # A 3.6 kHz cutoff leaves a transition band below the new Nyquist frequency.
    t = np.arange(-63, 64)
    cutoff = 3600 / rate
    kernel = 2 * cutoff * np.sinc(2 * cutoff * t) * np.hamming(len(t))
    padded = np.pad(samples, (63, 63))
    filtered = np.convolve(padded, kernel / kernel.sum(), mode="valid")
    sf.write(destination, filtered[::2], 8000, subtype="PCM_16")


def count_pruned_model(sentences, cutoff):
    """Fit a trigram and discard rare higher-order counts before interpolation."""
    if cutoff < 1:
        raise ValueError("Expected a positive minimum count")
    model = LanguageModel(sentences, 3)
    for history, continuations in model.counts.items():
        if history:
            for word in list(continuations):
                if continuations[word] < cutoff:
                    del continuations[word]
    return model
