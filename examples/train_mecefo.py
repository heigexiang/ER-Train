"""Start a dense pipeline with live worker recovery."""

import sys

from er_train.mecefo.__main__ import main

if __name__ == "__main__":
    main(["run", *sys.argv[1:]])
