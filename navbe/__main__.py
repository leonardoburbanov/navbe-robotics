"""Command line: uv run python -m navbe run <experiment.yaml>"""

import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "run":
        raise SystemExit("uso: python -m navbe run configs/experiments/so101_bc.yaml")
    from navbe import experiments

    experiments.run(Path(sys.argv[2]))


if __name__ == "__main__":
    main()
