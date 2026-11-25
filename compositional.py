
"""
compositional.py

Method 1:
    1. Partition the system into local blocks.
    2. Build local abstractions.
    3. Compose local abstractions.
    4. Supply the composed model to global synthesis.

The current implementation uses exact interface matching (epsilon = 0).
It preserves the original interval transition abstraction.
"""

from dataclasses import dataclass
import numpy as np

from conventions import ND, NU
from local_table import build_local_table, flatten


# ---------------------------------------------------------
# 1. Partition the system
# ---------------------------------------------------------

def partition_system(N, block_size=2):
    """
    Divide N dimensions into consecutive blocks.

    Example:
        partition_system(6, 2)
        -> [[0, 1], [2, 3], [4, 5]]
    """

    if N < 1:
        raise ValueError("N must be positive")

    if block_size < 1:
        raise ValueError("block_size must be positive")

    return [
        list(range(start, min(start + block_size, N)))
        for start in range(0, N, block_size)
    ]


# ---------------------------------------------------------
# 2. Build a local abstraction
# ---------------------------------------------------------

def build_local_abstraction(block, N, tab):
    """
    Describe one local block.

    Each coordinate i depends on:
        previous = (i - 1) % N
        current  = i
        next     = (i + 1) % N
        input    = u_i

    Boundary variables are the neighboring dimensions
    that are outside this block.

    The transition table is shared between all blocks.
    """

    block = tuple(block)

    if not block:
        raise ValueError("A block cannot be empty")

    if len(set(block)) != len(block):
        raise ValueError("A block contains duplicate dimensions")

    if any(i < 0 or i >= N for i in block):
        raise ValueError("Invalid dimension in block")

    block_set = set(block)
    interfaces = set()

    for i in block:
        previous = (i - 1) % N
        following = (i + 1) % N

        if previous not in block_set:
            interfaces.add(previous)

        if following not in block_set:
            interfaces.add(following)

    return {
        "dimensions": block,
        "interfaces": tuple(sorted(interfaces)),
        "transition_table": tab,
        "N": N
    }


# ---------------------------------------------------------
# 3. Composed abstraction
# ---------------------------------------------------------

@dataclass
class ComposedModel:
    """
    On-demand composition of local abstractions.

    No global transition table is stored.

    The successor box is calculated by combining the
    local transition bounds of all blocks.
    """

    N: int
    local_models: list
    tab: np.ndarray

    def successors_box(self, k, c, lo, hi):
        """
        Calculate the global successor box of state k
        under global command c.

        k = sum(k_i * 10**i)
        c = sum(c_i * 3**i)

        Returns:
            1: successor box is inside [0, 9]^N
            0: at least one successor coordinate is outside
        """

        N = self.N

        # Decode the global state.
        digits = [
            (k // (10 ** i)) % 10
            for i in range(N)
        ]

        # Decode the global control.
        controls = [
            (c // (3 ** i)) % 3
            for i in range(N)
        ]

        # Compose the local successor bounds.
        for local_model in self.local_models:

            for i in local_model["dimensions"]:

                previous = (i - 1) % N
                following = (i + 1) % N

                k_prev = digits[previous]
                k_cur = digits[i]
                k_next = digits[following]
                u = controls[i]

                # Same indexing convention as successors.py.
                idx = (
                    ((k_prev * ND + k_cur) * ND + k_next)
                    * NU + u
                ) * 2

                lower = int(self.tab[idx])
                upper = int(self.tab[idx + 1])

                if lower < 0 or upper >= ND:
                    return 0

                lo[i] = lower
                hi[i] = upper

        return 1


# ---------------------------------------------------------
# 4. Compose all local abstractions
# ---------------------------------------------------------

def compose_abstractions(local_models, N, epsilon=0.0):
    """
    Compose local abstractions into one global model.

    For now, only exact interface matching is implemented.
    """

    if epsilon != 0.0:
        raise NotImplementedError(
            "Approximate composition with epsilon > 0 "
            "requires the formal error-bound and simulation "
            "conditions to be implemented first."
        )

    if not local_models:
        raise ValueError("No local models were provided")

    dimensions = []

    for model in local_models:
        if model["N"] != N:
            raise ValueError("Inconsistent system dimensions")

        dimensions.extend(model["dimensions"])

    # Every original dimension must appear exactly once.
    if sorted(dimensions) != list(range(N)):
        raise ValueError(
            "Blocks must cover every dimension exactly once"
        )

    # All blocks must use the same transition table.
    tab = local_models[0]["transition_table"]

    for model in local_models:
        if model["transition_table"] is not tab:
            raise ValueError(
                "All local models must share the same table"
            )

    return ComposedModel(
        N=N,
        local_models=local_models,
        tab=tab
    )


# ---------------------------------------------------------
# 5. Complete compositional preparation
# ---------------------------------------------------------

def build_compositional_model(N, block_size=2, epsilon=0.0):
    """
    Execute partitioning, local abstraction construction,
    and composition.

    Returns:
        blocks
        local_models
        global_model
    """

    # Load the original local transition table once.
    table, safe, elapsed = build_local_table()
    tab = flatten(table)

    # Step 1: partition.
    blocks = partition_system(N, block_size)

    # Step 2: build local abstractions.
    local_models = [
        build_local_abstraction(block, N, tab)
        for block in blocks
    ]

    # Step 3: compose.
    global_model = compose_abstractions(
        local_models,
        N,
        epsilon
    )

    return blocks, local_models, global_model


if __name__ == "__main__":

    N = 6

    blocks, local_models, global_model = (
        build_compositional_model(N, block_size=2)
    )

    print("Blocks:", blocks)

    for i, model in enumerate(local_models):
        print(
            f"Block {i + 1}:",
            model["dimensions"],
            "Interfaces:",
            model["interfaces"]
        )

    print("Composed model created successfully.")
