"""Short timing run of one training mode on dev-clean; checkpoints are temporary."""

import sys
import tempfile

import data
import train


def main():
    """Run 40 steps of the mode given on the command line."""
    data.SPLITS["train"] = data.SPLITS["dev"]
    with tempfile.TemporaryDirectory() as out:
        sys.argv = ["train", sys.argv[1], "--out", out, "--steps", "40",
                    "--eval-every", "40", "--eval-limit", "40"]
        train.main()


if __name__ == "__main__":
    main()
