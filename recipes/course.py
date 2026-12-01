"""Run stages from the command line or import them from the course notebooks."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
WORK = ROOT / "work"


def config():
    return json.loads((ROOT / "conf/course.json").read_text())


def table(path):
    return dict(line.split(maxsplit=1) for line in path.read_text().splitlines())


def write_table(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{key} {value}\n" for key, value in sorted(entries)))


def kaldi(command, *args):
    """Use the console tool installed alongside this notebook kernel."""
    executable = Path(sys.executable).parent / command
    result = subprocess.run([str(executable), *map(str, args)], cwd=ROOT,
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{command} exited {result.returncode}\n{result.stderr}")
    return result.stdout + result.stderr


def convert():
    raw = WORK / "wav"
    raw.mkdir(parents=True, exist_ok=True)
    for clip in sorted((ASSETS / "audio").glob("*.flac")):
        samples, rate = sf.read(clip, dtype="int16")
        assert rate == 16000 and samples.ndim == 1, clip
        sf.write(raw / clip.with_suffix(".wav").name, samples, rate, subtype="PCM_16")
    return raw


def prepare():
    transcripts = table(ASSETS / "transcripts.txt")
    for split, keys in config()["splits"].items():
        folder = WORK / "data" / split
        speakers = {}
        for key in keys:
            if not (WORK / "wav" / f"{key}.wav").is_file():
                raise FileNotFoundError("Run the convert stage first")
            speakers.setdefault(key.split("-")[0], []).append(key)
        write_table(folder / "text", [(k, transcripts[k]) for k in keys])
        write_table(folder / "wav.scp", [(k, f"work/wav/{k}.wav") for k in keys])
        write_table(folder / "utt2spk", [(k, k.split("-")[0]) for k in keys])
        write_table(folder / "spk2utt", [(s, " ".join(sorted(u))) for s, u in speakers.items()])
    lang = WORK / "data/lang"
    for name, vocab in [("words", {w for text in transcripts.values() for w in text.split()}),
                        ("phones", set((ASSETS / "phones.txt").read_text().split()))]:
        symbols = ["<eps>", *sorted(vocab)]
        write_table(lang / f"{name}.txt", [(s, i) for i, s in enumerate(symbols)])


def extract():
    for split in config()["splits"]:
        folder = Path("work/data") / split
        output = Path("work/mfcc") / split
        (ROOT / output).mkdir(parents=True, exist_ok=True)
        raw = f"{output}/raw.ark"
        logs = []
        commands = [
            ("compute-mfcc-feats", "--config=" + config()["mfcc_config"],
             f"scp:{folder}/wav.scp", f"ark:{raw}"),
            ("copy-feats", f"ark:{raw}", f"ark,scp:{output}/features.ark,{folder}/feats.scp"),
            ("compute-cmvn-stats", f"--spk2utt=ark:{folder}/spk2utt",
             f"scp:{folder}/feats.scp", f"ark,scp:{output}/cmvn.ark,{folder}/cmvn.scp"),
            ("feat-to-len", f"scp:{folder}/feats.scp", f"ark,t:{folder}/frames"),
        ]
        for command in commands:
            logs.append("$ " + " ".join(command) + "\n" + kaldi(*command))
        (ROOT / output / "extract.log").write_text("\n".join(logs))
        (ROOT / output / "mfcc.conf").write_bytes((ROOT / config()["mfcc_config"]).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["convert", "prepare", "extract", "all"])
    stage = parser.parse_args().stage
    stages = {"convert": convert, "prepare": prepare, "extract": extract}
    for name, run in stages.items():
        if stage in (name, "all"):
            run()
            print(name, WORK)
