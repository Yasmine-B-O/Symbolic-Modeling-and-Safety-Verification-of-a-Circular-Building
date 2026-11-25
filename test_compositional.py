
import numpy as np

from local_table import build_local_table, flatten
from successors import successors_box
from compositional import build_compositional_model
from synthesis import synthesize, bs_count
from validation import validate_global_controller


def test_composed_successors(N=3, block_size=2, samples=1000):
    """
    Compare composed successor bounds against the
    original successor implementation.
    """

    table, safe, elapsed = build_local_table()
    tab = flatten(table)

    blocks, local_models, model = build_compositional_model(
        N,
        block_size=block_size
    )

    rng = np.random.default_rng(42)

    lo_original = np.zeros(N, dtype=np.int64)
    hi_original = np.zeros(N, dtype=np.int64)

    lo_composed = np.zeros(N, dtype=np.int64)
    hi_composed = np.zeros(N, dtype=np.int64)

    total_states = 10 ** N
    total_commands = 3 ** N

    for _ in range(samples):

        k = int(rng.integers(total_states))
        c = int(rng.integers(total_commands))

        ok_original = successors_box(
            k, c, N, tab,
            lo_original, hi_original
        )

        ok_composed = model.successors_box(
            k, c,
            lo_composed, hi_composed
        )

        assert ok_original == ok_composed, (
            f"Safety mismatch: state={k}, command={c}"
        )

        if ok_original:
            assert np.array_equal(
                lo_original, lo_composed
            ), f"Lower-bound mismatch: state={k}, command={c}"

            assert np.array_equal(
                hi_original, hi_composed
            ), f"Upper-bound mismatch: state={k}, command={c}"

    print(
        f"Composed transition test passed "
        f"(N={N}, samples={samples})."
    )


def test_controller(N=3, block_size=2):
    """
    Synthesize a controller and validate it against
    the original transition model.
    """

    from synthesis import synthesize_compositional

    W, ctrl, iterations, model = synthesize_compositional(
        N=N,
        block_size=block_size,
        epsilon=0.0
    )

    validate_global_controller(
        W,
        ctrl,
        N,
        model.tab
    )

    print("Winning states:", bs_count(W, N))
    print("Iterations:", iterations)


if __name__ == "__main__":

    # Test the local-to-global transition composition.
    for N in (3, 4, 5):
        test_composed_successors(
            N=N,
            block_size=2
        )

    # Test the complete controller for a small system.
    test_controller(N=3, block_size=2)


def successors_box_python(k, c, N, tab, lo, hi):
    """
    Pure Python version of successors_box.

    Supports arbitrary-size Python integers.
    """

    k_first = k % 10
    k_prev = k // (10 ** (N - 1))
    k_cur = k_first
    k_rest = k // 10
    c_rest = c

    for i in range(N):

        u = c_rest % 3
        c_rest //= 3

        if i < N - 1:
            k_next = k_rest % 10
            k_rest //= 10
        else:
            k_next = k_first

        idx = (
            (((k_prev * 10 + k_cur) * 10 + k_next) * 3 + u)
            * 2
        )

        a = int(tab[idx])
        b = int(tab[idx + 1])

        if a < 0 or b > 9:
            return 0

        lo[i] = a
        hi[i] = b

        k_prev = k_cur
        k_cur = k_next

    return 1



def test_large_transition_equivalence(N, samples=10000):

    import random
    import numpy as np

    from local_table import build_local_table, flatten
    from compositional import build_compositional_model

    table, _, _ = build_local_table()
    tab = flatten(table)

    _, _, model = build_compositional_model(
        N=N,
        block_size=2
    )

    rng = random.Random(42)

    lo_original = np.zeros(N, dtype=np.int64)
    hi_original = np.zeros(N, dtype=np.int64)

    lo_composed = np.zeros(N, dtype=np.int64)
    hi_composed = np.zeros(N, dtype=np.int64)

    for _ in range(samples):

        # Python arbitrary-precision integers
        k = rng.randrange(10**N)
        c = rng.randrange(3**N)

        original_ok = successors_box_python(
            k, c, N, tab,
            lo_original, hi_original
        )

        composed_ok = model.successors_box(
            k, c,
            lo_composed, hi_composed
        )

        assert original_ok == composed_ok

        if original_ok:
            assert np.array_equal(
                lo_original, lo_composed
            )

            assert np.array_equal(
                hi_original, hi_composed
            )

    print(
        f"N={N}: {samples} Python transition "
        "comparisons passed"
    )


if __name__ == "__main__":
    for N in (100, 200):
        test_large_transition_equivalence(N)