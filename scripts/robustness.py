"""Add a seventh optimizer, ``lw-min-c``, and recount significant Sharpe differences.

Writes ``results/robustness/lw_min_c.md``. Reads the same four Ken French files as
``reproduce.py`` and checks their SHA-256 against ``results/data_vintage.json`` first, so
the counts are on the data the published tables used. It makes no network calls.

    uv run python scripts/robustness.py [--data-dir DIR] [--fast]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from occam import data, pipeline, robust, shrunk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "robustness" / "lw_min_c.md"
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce import samples_for  # noqa: E402


def check_vintage(data_dir: Path) -> None:
    recorded = json.loads((ROOT / "results" / "data_vintage.json").read_text(encoding="utf-8"))
    for name, info in recorded["files"].items():
        digest = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        if digest != info["sha256"]:
            raise SystemExit(f"{name} differs from the file the published tables used")


def check_published(sample: pipeline.Sample, six: list[list[str]]) -> None:
    """Stop unless the six-rule counts equal those in the published ``results/summary.md``."""
    text = (ROOT / "results" / "summary.md").read_text(encoding="utf-8")
    header = f"## {sample.title}:"
    section = text[text.index(header) :].split("\n## ", 1)[0]
    published = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 3 and cells[1].isdigit():
            published[cells[0]] = cells[1:]
    for name, above, below in six:
        if published.get(name) != [above, below]:
            raise SystemExit(
                f"{sample.title}, {name}: {above}/{below} here, published {published.get(name)}"
            )


def counts(cells: list[pipeline.Cell], rules: tuple[str, ...]) -> list[list[str]]:
    mine = [c for c in cells if c.rule in rules]
    rows = []
    tests = [("Jobson-Korkie with Memmel's correction", [c.jk_p for c in mine])]
    tests.append(("Ledoit-Wolf HAC", [c.hac_p for c in mine]))
    tests.append((f"Ledoit-Wolf bootstrap, blocks of {robust.BLOCK}", [c.boot for c in mine]))
    for name, ps in tests:
        above, below = pipeline._count(mine, [p < pipeline.ALPHA for p in ps])
        rows.append([name, str(above), str(below)])
    above, below = pipeline._count(mine, pipeline.holm([c.boot for c in mine]))
    rows.append([f"Ledoit-Wolf bootstrap, blocks of {robust.BLOCK}, Holm", str(above), str(below)])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--fast", action="store_true", help="499 bootstrap draws")
    args = parser.parse_args()
    check_vintage(args.data_dir)
    started = time.perf_counter()
    datasets = data.build_datasets(args.data_dir)
    draws = 499 if args.fast else robust.DRAWS
    rules = ("ew", *pipeline.OPTIMIZERS, shrunk.NAME)
    seven = (*pipeline.OPTIMIZERS, shrunk.NAME)

    lines = [
        f"# Seventh optimizer: `{shrunk.NAME}`, {shrunk.DESCRIPTION}",
        "",
        f"Bootstrap draws: {draws}. 120-month window. Written by `scripts/robustness.py`.",
        "Sharpe ratios are monthly; p-values are two-sided against `ew`: Jobson-Korkie with",
        f"Memmel's correction, then the bootstrap with blocks of {robust.BLOCK}.",
    ]
    for sample in samples_for(120):
        cells = [
            c
            for d in datasets.values()
            for c in pipeline.evaluate(d, sample, rules, draws, shrunk.RULE_TABLE)
        ]
        lines += ["", f"## {sample.label}", ""]
        header = ["rule", *(d.label for d in datasets.values())]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for rule in ("ew", "min-c", "lw-min", shrunk.NAME):
            row = [rule]
            for key in datasets:
                c = next(c for c in cells if c.dataset == key and c.rule == rule)
                cell = f"{c.sharpe:.4f}"
                if rule != "ew":
                    cell += f" ({c.jk_p:.2f}, {c.boot:.2f})"
                row.append(cell)
            lines.append("| " + " | ".join(row) + " |")
        lines += [
            "",
            "| test | six rules, 24: above | below | seven rules, 28: above | below |",
            "|---|---|---|---|---|",
        ]
        six = counts(cells, pipeline.OPTIMIZERS)
        check_published(sample, six)
        for old, new in zip(six, counts(cells, seven), strict=True):
            lines.append(f"| {old[0]} | {old[1]} | {old[2]} | {new[1]} | {new[2]} |")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"done in {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
