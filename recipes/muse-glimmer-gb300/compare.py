"""Run the same stateless tasks against one locally served model."""

import argparse
from pathlib import Path

import history
import pilot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="TensorFold --name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=18777)
    parser.add_argument("--brief", action="store_true", help="Add the concise-answer system prompt")
    args = parser.parse_args()
    pilot.collect(
        args.port,
        args.output,
        pilot.CASES | pilot.FOLLOWUP | history.CASES,
        model=args.model,
        brief=args.brief,
    )


if __name__ == "__main__":
    main()
