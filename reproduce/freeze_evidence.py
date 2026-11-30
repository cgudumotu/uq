"""Freeze the evidence: hash the originals, extract their saved outputs, write stripped copies.

Step 1 of the erratum (MISSION REPRO-5a, 5b, 5c; P-08 decided 2026-11-02: extract before stripping).

    python -m reproduce.freeze_evidence --source <folder holding the original .ipynb files> \
        [--pdf <UQ_DNN_Thesis.pdf>] [--external reproduce/evidence_external.csv]

The originals are never modified: this script only reads them. It writes:

    legacy/notebooks/<name>.ipynb          a copy with every output and execution count removed (5b)
    reproduce/provenance/<name>.json       every saved output, by cell, exactly as found (5c)
    reproduce/EVIDENCE.md                  SHA-256, size and cell count of every evidence file (5a)

Why hash first: a checksum taken before anything else runs proves that the file we worked from is
the file Carol has. Why extract before stripping: the saved outputs are the only record of what the
notebooks printed when they were last run, and some published numbers can be matched to them.
Files that are evidence but are not copied here (the Ishigami notebooks, hashed on Carol's
computer) are listed in --external and copied into EVIDENCE.md as given.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import nbformat

NOTEBOOKS = ("Refactor_snn", "Refactor_donn", "Refactor_denn", "Refactor_bnn", "Refactor_mcdnn")


def sha256_of(path: Path) -> str:
    """Hex digest of a file, read in chunks so large files do not fill memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_outputs(nb: nbformat.NotebookNode) -> list[dict]:
    """Every output of every code cell, with the cell's 0-based index (all cells, code cells)."""
    records = []
    code_index = -1
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        code_index += 1
        for out in cell.get("outputs", []):
            rec = {"cell": i, "code_cell": code_index, "output_type": out.output_type}
            if out.output_type == "stream":
                rec["name"] = out.name
                rec["text"] = "".join(out.text) if isinstance(out.text, list) else out.text
            elif out.output_type in ("execute_result", "display_data"):
                data = out.get("data", {})
                if "text/plain" in data:
                    rec["text"] = (
                        "".join(data["text/plain"])
                        if isinstance(data["text/plain"], list)
                        else data["text/plain"]
                    )
                rec["mime_types"] = sorted(data.keys())
            elif out.output_type == "error":
                rec["ename"], rec["evalue"] = out.ename, out.evalue
            records.append(rec)
    return records


def strip_outputs(nb: nbformat.NotebookNode) -> nbformat.NotebookNode:
    """The notebook with outputs and execution counts removed; code and markdown untouched."""
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("executionInfo", None)
            cell.metadata.pop("outputId", None)
    nb.metadata.pop("widgets", None)
    return nb


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--source",
        required=True,
        type=Path,
        help="folder holding the original notebooks (read only)",
    )
    ap.add_argument(
        "--pdf", type=Path, default=None, help="the thesis PDF, hashed into EVIDENCE.md"
    )
    ap.add_argument("--notebooks", type=Path, default=Path("legacy/notebooks"))
    ap.add_argument("--provenance", type=Path, default=Path("reproduce/provenance"))
    ap.add_argument("--evidence", type=Path, default=Path("reproduce/EVIDENCE.md"))
    ap.add_argument(
        "--external",
        type=Path,
        default=None,
        help="CSV (file,bytes,sha256,note) of evidence hashed elsewhere",
    )
    ap.add_argument(
        "--origin",
        default="",
        help="where the originals live, for the record (e.g. a Windows path)",
    )
    args = ap.parse_args()
    args.notebooks.mkdir(parents=True, exist_ok=True)
    args.provenance.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in NOTEBOOKS:
        src = args.source / f"{name}.ipynb"
        if not src.exists():
            raise SystemExit(f"missing original: {src}")
        digest, size = sha256_of(src), src.stat().st_size  # 1. hash the original first
        nb = nbformat.read(src, as_version=4)  # 2. read (never write) it
        outputs = extract_outputs(nb)  # 3. keep what it printed
        (args.provenance / f"{name}.json").write_text(
            json.dumps(outputs, indent=1), encoding="utf-8"
        )
        dest = args.notebooks / f"{name}.ipynb"
        nbformat.write(strip_outputs(nb), dest)  # 4. write a clean copy
        rows.append(
            {
                "file": f"{name}.ipynb",
                "bytes": size,
                "sha256": digest,
                "cells": len(nb.cells),
                "code_cells": sum(c.cell_type == "code" for c in nb.cells),
                "saved_outputs": len(outputs),
                "copy_sha256": sha256_of(dest),
            }
        )
        print(
            f"{name}: {len(nb.cells)} cells, {len(outputs)} saved outputs, sha256 {digest[:12]}..."
        )

    lines = [
        "# Evidence (MISSION REPRO-5a)",
        "",
        f"Frozen {datetime.now(timezone.utc).isoformat(timespec='seconds')} "
        "by `reproduce/freeze_evidence.py`. "
        f"Originals: `{args.origin or args.source}`. The originals are never modified; "
        "`legacy/notebooks/` holds copies with outputs stripped (5b) and "
        "`reproduce/provenance/` the outputs they held (5c).",
        "",
        "## The five sine-benchmark notebooks",
        "",
        "| File | Bytes | SHA-256 | Cells (all code) | Saved outputs "
        "| SHA-256 of the stripped copy |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['file']} | {r['bytes']} | `{r['sha256']}` | {r['cells']} "
            f"| {r['saved_outputs']} | `{r['copy_sha256']}` |"
        )
    if args.pdf:
        lines += [
            "",
            "## The thesis",
            "",
            "| File | Bytes | SHA-256 |",
            "|---|---|---|",
            f"| {args.pdf.name} | {args.pdf.stat().st_size} | `{sha256_of(args.pdf)}` |",
        ]
    if args.external:
        lines += [
            "",
            "## Evidence hashed where it lives (not copied into this repository)",
            "",
            "| File | Bytes | SHA-256 | Note |",
            "|---|---|---|---|",
        ]
        with args.external.open(newline="", encoding="utf-8") as f:
            for e in csv.DictReader(f):
                lines.append(f"| {e['file']} | {e['bytes']} | `{e['sha256']}` | {e['note']} |")
    args.evidence.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"evidence record written to {args.evidence}")


if __name__ == "__main__":
    main()
