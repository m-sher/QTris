"""Retain qualifying zero-garbage finisher replays and audit the saved frames."""

from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
from importlib.abc import MetaPathFinder
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

from qtris.demo.replay_archive import archive_evaluation


class NoTensorFlow(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "tensorflow" or fullname.startswith("tensorflow."):
            raise ImportError("Gallery verification only uses the game core")
        return None


def gallery(trace, verified, target=None):
    raw = trace.read_bytes()
    if trace.suffix == ".gz":
        raw = decompress(raw)
    data = json.loads(raw)
    proof = json.loads(verified.read_bytes())
    assert proof["raw_sha256"] == sha256(raw).hexdigest()
    sys.meta_path.insert(0, guard := NoTensorFlow())
    saved = []
    try:
        from verify_finish_polish import MatchedEnv

        module = ModuleType("qtris.survival.game")
        module.__dict__.update(MatchedEnv.play.__globals__)
        with patch.dict(sys.modules, {module.__name__: module}):
            ranking = sorted(
                data["arms"], key=lambda arm: rank(proof["arms"][arm]["totals"])
            )
            for arm in ranking:
                entries = [
                    dict(
                        trajectory=g["trajectory"],
                        seed=g["seed"],
                        locks=g["locks"],
                        died=g["own_death"],
                        counts=dict(attack=g["realized_attack"], breaks=g["breaks"]),
                        payable=g["cashable_terminal_surge_potential"],
                    )
                    for g in data[arm]
                ]
                archive = archive_evaluation(
                    entries,
                    title=f"{arm.capitalize()} terminal finisher, indexed wildcard197",
                    cap=data["cap"],
                    source=trace,
                    directory=target,
                )
                if archive is None:
                    continue
                entry = json.loads(decompress(archive.read_bytes()))
                game = next(g for g in entries if g["seed"] == entry["seed"])
                assert len(entry["frames"]) == data["cap"] + 1
                attack = 0
                for frame, event in zip(
                    entry["frames"][1:], game["trajectory"], strict=True
                ):
                    attack += event["effect"][3]
                    assert frame["keys"] == event["keys"][: event["keys"].index(10) + 1]
                    assert frame["pieces"] == event["pieces_after"]
                    assert [
                        frame[k] for k in ("bank", "combo", "lines", "last_attack")
                    ] == event["effect"][:4]
                    assert frame["attack"] == attack
                    assert [
                        sum((v != "0") << i for i, v in enumerate(row))
                        for row in frame["rows"]
                    ] == event["board"][-24:]
                saved.append(
                    dict(
                        arm=arm,
                        path=str(archive.resolve().relative_to(Path.cwd())),
                        seed=entry["seed"],
                        records=entry["records"],
                        verified_frames=data["cap"],
                        generated=entry["generated"],
                        payable=entry["terminal_payable"],
                    )
                )
    finally:
        sys.meta_path.remove(guard)
    assert "tensorflow" not in sys.modules
    return saved


def rank(totals):
    app = totals["total_app"]
    return totals["deaths"], totals["censored"], totals["breaks"], -(app or 0)


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("trace", "verified", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--directory", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    result = gallery(args.trace, args.verified, args.directory)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)


if __name__ == "__main__":
    main()
