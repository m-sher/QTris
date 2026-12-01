"""Compare the exact tensors in two uncompressed placement checkpoints."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
import struct

import numpy as np


TABLE_MAGIC = bytes.fromhex("57fb808b247547db")
VARIABLE = "/.ATTRIBUTES/VARIABLE_VALUE"
SHARD = ".data-00000-of-00001"
SUFFIXES = (".index", SHARD, ".objective.json")


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def fingerprints(prefix):
    targets = [Path(str(prefix) + suffix) for suffix in SUFFIXES]
    return {p.name: digest(p) for p in targets}


def varint(data, offset=0):
    value = 0
    for shift in range(0, 70, 7):
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 128:
            return value, offset
    raise ValueError("Invalid checkpoint varint")


def block(table, handle, offset=0):
    start, offset = varint(handle, offset)
    length, offset = varint(handle, offset)
    end = start + length
    if table[end] != 0:
        raise ValueError("Expected an uncompressed TensorBundle index block")
    return table[start:end], offset


def entries(data):
    restarts = struct.unpack_from("<I", data, len(data) - 4)[0]
    end = len(data) - 4 * (restarts + 1)
    previous = b""
    offset = 0
    while offset < end:
        shared, offset = varint(data, offset)
        key_size, offset = varint(data, offset)
        value_size, offset = varint(data, offset)
        name = previous[:shared] + data[offset : offset + key_size]
        offset += key_size
        yield name, data[offset : offset + value_size]
        offset += value_size
        previous = name
    if offset != end:
        raise ValueError("Index keys extend past the end of a block")


def fields(message):
    offset = 0
    while offset < len(message):
        tag, offset = varint(message, offset)
        number, wire = divmod(tag, 8)
        if wire == 0:
            value, offset = varint(message, offset)
        elif wire == 2:
            length, offset = varint(message, offset)
            value = message[offset : offset + length]
            offset += length
        elif wire == 5:
            value = message[offset : offset + 4]
            offset += 4
        else:
            raise ValueError("Unexpected BundleEntryProto field type")
        yield number, value


def variables(prefix):
    table = Path(str(prefix) + ".index").read_bytes()
    footer = table[-48:]
    if footer[-8:] != TABLE_MAGIC:
        raise ValueError("TensorBundle table signature differs")
    _, offset = block(table, footer)
    directory, _ = block(table, footer, offset)
    shard = Path(str(prefix) + SHARD).read_bytes()
    weights = {}
    for _, handle in entries(directory):
        section, _ = block(table, handle)
        for key, value in entries(section):
            name = key.decode()
            if not (name.startswith("model/") and name.endswith(VARIABLE)):
                continue
            entry = dict(fields(value))
            if entry[1] != 1 or entry.get(3, 0) != 0 or 7 in entry:
                raise ValueError("Expected full float32 parameters in the first shard")
            start = entry.get(4, 0)
            end = start + entry[5]
            if end > len(shard):
                raise ValueError("Tensor data exceeds its shard")
            weights[name.removesuffix(VARIABLE)] = entry[2], shard[start:end]
    return weights


def compare(parent, candidate):
    before, after = map(variables, (parent, candidate))
    if not before or before.keys() != after.keys():
        raise ValueError("Checkpoint variables differ in identity")
    last = max(int(k.split("/")[2]) for k in before if "/piece_decoder_layers/" in k)
    layer = f"model/piece_decoder_layers/{last}/cross_attention/"
    changes = {}
    for name, (shape, baseline) in before.items():
        tuned_shape, tuned = after[name]
        if tuned_shape != shape or len(tuned) != len(baseline):
            raise ValueError(f"Tensor shape differs for {name}")
        if tuned != baseline:
            a, b = (np.frombuffer(data, dtype="<f4") for data in (baseline, tuned))
            changes[name] = float(np.max(np.abs(a - b)))
    expected = {k for k in before if k.startswith(layer)}
    if set(changes) != expected or not np.isfinite(list(changes.values())).all():
        raise ValueError("Change set is outside the last piece cross-attention layer")
    return {
        "model_tensors": len(before),
        "unchanged_tensors": len(before) - len(changes),
        "changed_tensors_max_abs_delta": changes,
    }


def verify(parent, candidate, labels, fit):
    receipt = json.loads(fit.read_bytes())
    source, trained = map(fingerprints, (parent, candidate))
    if (
        source != receipt["source_sha256"]
        or source[parent.name + ".objective.json"]
        != trained[candidate.name + ".objective.json"]
        or digest(labels) != receipt["dataset_sha256"]
    ):
        raise ValueError("Parent, training labels or objective differs from the fit")
    audit = compare(parent, candidate)
    np.testing.assert_array_equal(
        sorted(audit["changed_tensors_max_abs_delta"].values()),
        sorted(receipt["max_weight_changes"]),
    )
    with np.load(labels, allow_pickle=False) as data:
        policy = data["policy_mask"]
        train = np.flatnonzero((data["split"] == 1) & policy)
        sample = np.random.default_rng(receipt["seed"]).choice(
            train, receipt["batch"] * receipt["optimizer_steps"], replace=False
        )
        valid = (data["split"] == 2) & policy
        lookup = data["group"]
        if (
            sorted(set(lookup[train])) != receipt["train_seeds"]
            or sorted(set(lookup[valid])) != receipt["validation_seeds"]
            or valid.sum() != receipt["validation_rows"]
        ):
            raise ValueError("Dataset split differs from the fit receipt")
        seeds, draws = np.unique(lookup[sample], return_counts=True)
        audit["sampled_train_rows_per_seed"] = {
            int(seed): int(n) for seed, n in zip(seeds, draws, strict=True)
        }
    return dict(
        **audit,
        parent=source,
        candidate=trained,
        dataset_sha256=digest(labels),
        fit_sha256=digest(fit),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "candidate", "labels", "fit", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = verify(args.parent, args.candidate, args.labels, args.fit)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
