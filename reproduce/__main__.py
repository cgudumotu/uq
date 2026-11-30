"""`python -m reproduce all`: the one command of MISSION REPRO-1.

all       run the seeded reproduction, then the comparison tables, then the band plots
run       the reproduction only (same flags as reproduce.run_all)
compare   the tables only, from an existing output folder
plot      the figures only, from an existing output folder
"""

from __future__ import annotations

import sys

from reproduce import compare, plot_bands, run_all

USAGE = __doc__


def main(argv: list[str]) -> None:
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return
    command, rest = argv[0], argv[1:]
    if command == "run":
        sys.argv = ["reproduce.run_all", *rest]
        run_all.main()
    elif command == "compare":
        sys.argv = ["reproduce.compare", *rest]
        compare.main()
    elif command == "plot":
        sys.argv = ["reproduce.plot_bands", *rest]
        plot_bands.main()
    elif command == "all":
        sys.argv = ["reproduce.run_all", *rest]
        run_all.main()
        out = rest[rest.index("--out") + 1] if "--out" in rest else "reproduce/output"
        sys.argv = ["reproduce.compare", "--results", out]
        compare.main()
        sys.argv = ["reproduce.plot_bands", "--results", out]
        plot_bands.main()
    else:
        raise SystemExit(f"unknown command {command!r}\n{USAGE}")


if __name__ == "__main__":
    main(sys.argv[1:])
