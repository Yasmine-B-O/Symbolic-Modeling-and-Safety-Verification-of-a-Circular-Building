
"""
validation.py

Validation of a controller obtained using the
compositional abstraction.

The original successors_box() is used as the reference.
"""

import numpy as np

from successors import successors_box
from synthesis import (
    bs_get,
    ctrl_of,
    ctrl_const,
    bitset_size
)


def validate_global_controller(
    W,
    ctrl,
    N,
    tab,
    verbose=True
):
    """
    Verify that every winning state has a selected
    control whose original successor box is contained
    in the winning set.

    Returns True if all checks pass.
    """

    total = 10 ** N

    if len(W) != bitset_size(N):
        raise ValueError("Invalid winning-set bitset")

    lo = np.zeros(N, dtype=np.int64)
    hi = np.zeros(N, dtype=np.int64)

    checked = 0

    for k in range(total):

        if not bs_get(W, k):
            continue

        # Recover the selected global command.
        c = ctrl_of(ctrl, k, N)

        if not (0 <= c < 3 ** N):
            raise AssertionError(
                f"Invalid command at state {k}"
            )

        # Evaluate the ORIGINAL transition model.
        if not successors_box(k, c, N, tab, lo, hi):
            raise AssertionError(
                f"Unsafe transition at state {k}"
            )

        # Check every cell in the successor box.
        idx = lo.copy()

        while True:

            successor = 0
            power = 1

            for i in range(N):
                successor += int(idx[i]) * power
                power *= 10

            if not bs_get(W, successor):
                raise AssertionError(
                    f"Controller leaves W: "
                    f"state={k}, command={c}, "
                    f"successor={successor}"
                )

            j = 0

            while j < N:
                idx[j] += 1

                if idx[j] <= hi[j]:
                    break

                idx[j] = lo[j]
                j += 1

            if j == N:
                break

        checked += 1

    if verbose:
        print("Controller validation passed.")
        print("Winning states checked:", checked)

    return True
