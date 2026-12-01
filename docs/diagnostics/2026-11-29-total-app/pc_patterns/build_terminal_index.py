"""Build native public repair filters and their reverse-geometry tables."""

from argparse import ArgumentParser
from pathlib import Path
from subprocess import run


P = Path(__file__).resolve().parent
ENGINE = P.parents[3] / "tetrisenv/TetrisEnv"
STRICT = P / "column_pc_repair_strict.c"


def patch(source, name, output):
    run(
        ["patch", "--batch", "--output", str(output), str(source), str(P / name)],
        check=True,
    )


def build(folder, reference, physical_three):
    folder.mkdir(parents=True, exist_ok=False)
    reverse = folder / "reverse_compact.cpp"
    patch(P / "reverse_pc.cpp", "reverse_terminal_geometry.patch", reverse)
    guarded = folder / "guarded.c"
    patch(STRICT, "column_terminal_index.patch", guarded)
    guarded.write_text(
        guarded.read_text().replace(
            '"../../../../tetrisenv/TetrisEnv/b2b_search.c"', '"b2b_search.c"'
        )
    )
    folded = folder / "folded.c"
    folded.write_text(
        guarded.read_text().replace(
            "column_terminal_index.h", "column_terminal_folded.h"
        )
    )
    prefix = folder / "prefix.c"
    patch(folded, "column_terminal_prefix.patch", prefix)

    def compile_c(source, output, shared=False):
        flags = ["-shared", "-fPIC"] if shared else []
        run(
            [
                "gcc",
                "-std=c11",
                "-O3",
                "-fopenmp",
                *flags,
                "-I",
                P,
                "-I",
                ENGINE,
                source,
                ENGINE / "pathfinder.c",
                "-lm",
                "-o",
                folder / output,
            ],
            check=True,
        )

    for src, out in (
        (STRICT, "control.so"),
        (guarded, "guarded.so"),
        (folded, "folded.so"),
        (prefix, "stream6.so"),
    ):
        compile_c(src, out, shared=True)
    compile_c(P / "terminal_index_physical.c", "physical")
    run(["g++", "-std=c++17", "-O3", reverse, "-o", folder / "generate"], check=True)
    run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            P / "terminal_index_stream.cpp",
            "-o",
            folder / "stream",
        ],
        check=True,
    )

    def generate(depth, height):
        run(
            [
                folder / "generate",
                folder / f"compact{depth}",
                "--height",
                str(height),
                "--depth",
                str(depth),
                "--recipes",
                folder / f"compactwords{depth}",
            ],
            check=True,
        )

    generate(2, 6)
    if reference:
        generate(3, 4)
    run(
        [
            folder / "physical",
            folder / "compact2",
            folder / "compactwords2",
            folder / "physical2",
            folder / "physicalwords2",
        ],
        check=True,
    )
    candidates = [folder / "starts3.bin"] if physical_three else []
    run(
        [
            folder / "stream",
            folder / "physical2",
            folder / "physicalwords2",
            "6",
            "22",
            folder / "physical6-b22.bin",
            *candidates,
        ],
        check=True,
    )
    if physical_three:
        compile_c(P / "terminal_index_three.c", "three")
        run(
            [
                folder / "three",
                *candidates,
                folder / "physical2",
                folder / "physicalwords2",
                folder / "physical3",
                folder / "physicalwords3",
            ],
            check=True,
        )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--exact-reference",
        action="store_true",
        help="Also write the full four-row geometric table for the exact lookup comparison.",
    )
    p.add_argument(
        "--physical-three",
        action="store_true",
        help="Enumerate movement for every candidate third-last board.",
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh directory")
    build(args.output.resolve(), args.exact_reference, args.physical_three)


if __name__ == "__main__":
    main()
