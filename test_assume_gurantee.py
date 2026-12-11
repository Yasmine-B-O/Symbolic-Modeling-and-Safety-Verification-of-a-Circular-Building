import time
import tracemalloc

from compotional_synthesis import (
    bs_from_states,
    bs_get,
    ctrl_const,
    ctrl_of,
    local_ctrl_of,
    synthesize_assume_guarantee,
    synthesize_py,
)


def _reference_W(N, init_set):
    """Exact global reference safe states and iteration count on small N."""
    W0 = bs_from_states(init_set, N)
    W_ref, _ctrl_ref, iters = synthesize_py(N, W0)
    ref_safe = {k for k in range(10**N) if bs_get(W_ref, k)}
    return ref_safe, iters


def _ag_admitted_states(ag_result, N):
    """Return global states k where all blocks have a local control command."""
    return {
        k for k in range(10**N)
        if local_ctrl_of(ag_result, k) is not None
    }


def _check_ag_consistency(ag_result):
    """Check internal consistency across block controllers and guaranteed sets."""
    N = ag_result.N
    assert ag_result.iterations >= 1, "Iterations must be >= 1"
    assert len(ag_result.block_controllers) >= 1, "Expected at least one BlockController"

    recomputed_guaranteed = {i: set() for i in range(N)}
    for bc in ag_result.block_controllers:
        assert set(bc.local_ctrl.keys()) == bc.safe_local_states, (
            f"Block {bc.block_id}: local_ctrl keys do not match safe_local_states"
        )
        for st in bc.safe_local_states:
            for pos, d in enumerate(bc.dimensions):
                recomputed_guaranteed[d].add(st[pos])

    assert ag_result.guaranteed_coord_sets == recomputed_guaranteed, (
        "guaranteed_coord_sets does not match safe_local_states"
    )


def test_assume_guarantee_small_n(
    N,
    name,
    init_states,
    block_size=2,
    epsilon=0.0,
    reference_fn=_reference_W,
):
    """Validate soundness, conservatism, and consistency on small N."""
    print(f"\n--- AG Small-N Validation: {name} (N={N}) ---")

    init_set = set(init_states)
    allowed_coords = {
        i: {((s // (10**i)) % 10) for s in init_set}
        for i in range(N)
    }

    ref_safe, _ref_iters = reference_fn(N, init_set)

    ag_res = synthesize_assume_guarantee(
        N=N,
        block_size=block_size,
        epsilon=epsilon,
        allowed_coords=allowed_coords,
    )
    _check_ag_consistency(ag_res)

    ag_safe = _ag_admitted_states(ag_res, N)

    # 1. Soundness: no unsafe states accepted outside the global reference
    unsafe_admitted = ag_safe - ref_safe
    assert len(unsafe_admitted) == 0, (
        f"Soundness violation: unsafe states kept -> {sorted(unsafe_admitted)[:10]}"
    )

    # 2. Conservatism: AG safe states are a subset of reference safe states
    assert ag_safe.issubset(ref_safe), (
        "Conservatism violation: AG safe states exceed global reference"
    )
    conservative_gap = len(ref_safe) - len(ag_safe)

    print(
        f"AG OK: |safe_AG|={len(ag_safe)} / |safe_ref|={len(ref_safe)} "
        f"(conservative gap={conservative_gap}, iterations={ag_res.iterations})"
    )


def test_assume_guarantee_useful_commands(
    N,
    name,
    init_states,
    block_size=2,
    epsilon=0.0,
):
    """Check whether AG loses useful control commands compared to synthesize_py."""
    print(f"\n--- AG Useful Commands Check: {name} (N={N}) ---")

    init_set = set(init_states)
    allowed_coords = {
        i: {((s // (10**i)) % 10) for s in init_set}
        for i in range(N)
    }

    W0 = bs_from_states(init_set, N)
    W_ref, ref_ctrl, _ref_iters = synthesize_py(N, W0)
    const_cmd = ctrl_const(N)

    ag_res = synthesize_assume_guarantee(
        N=N,
        block_size=block_size,
        epsilon=epsilon,
        allowed_coords=allowed_coords,
    )
    _check_ag_consistency(ag_res)

    ref_cmd_count = 0
    ag_cmd_count = 0
    lost_commands = 0
    diff_commands = 0
    non_const_ref_lost = 0

    for k in range(10**N):
        has_ref = bool(bs_get(W_ref, k))
        ref_cmd = ctrl_of(ref_ctrl, k, N) if has_ref else None
        ag_cmd = local_ctrl_of(ag_res, k)

        if ref_cmd is not None:
            ref_cmd_count += 1
        if ag_cmd is not None:
            ag_cmd_count += 1

        if ref_cmd is not None and ag_cmd is None:
            lost_commands += 1
            if ref_cmd != const_cmd:
                non_const_ref_lost += 1
        elif ref_cmd is not None and ag_cmd is not None and ag_cmd != ref_cmd:
            diff_commands += 1

    print(
        f"Commands: |ref_cmds|={ref_cmd_count}, |ag_cmds|={ag_cmd_count}, "
        f"lost={lost_commands} (non-const lost={non_const_ref_lost}), "
        f"different_cmd={diff_commands}"
    )
    return {
        "ref_cmds": ref_cmd_count,
        "ag_cmds": ag_cmd_count,
        "lost_commands": lost_commands,
        "non_const_ref_lost": non_const_ref_lost,
        "diff_commands": diff_commands,
    }


def test_assume_guarantee_scale(
    N_values=(3, 5, 10, 25, 50),
    block_size=2,
    epsilon=0.0,
    peak_mem_limit_mb=1.0,
):
    """Validate convergence and extra memory (< 1 MB) up to N = 50."""
    print("\n--- AG Scale & Memory Validation ---")

    for N in N_values:
        tracemalloc.start()
        t0 = time.perf_counter()
        ag_res = synthesize_assume_guarantee(
            N=N,
            block_size=block_size,
            epsilon=epsilon,
        )
        elapsed = time.perf_counter() - t0
        _current, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        _check_ag_consistency(ag_res)
        peak_mb = peak_bytes / (1024 * 1024)

        assert peak_mb < peak_mem_limit_mb, (
            f"Memory exceeded at N={N}: {peak_mb:.3f} MB >= {peak_mem_limit_mb} MB"
        )

        print(
            f"N={N:2d}: time={elapsed:.3f}s, peak_traced_mem={peak_mb:.3f} MB, "
            f"blocks={len(ag_res.block_controllers)}, itérations={ag_res.iterations}"
        )


if __name__ == "__main__":
    test_assume_guarantee_small_n(
        N=3,
        name="all_states_n3",
        init_states=range(10**3),
        block_size=2,
        epsilon=0.0,
    )
    # Scenario A: Edge/boundary values only across rooms at N=3
    edge_init = [
            k for k in range(10**3)
            if all(((k // (10**i)) % 10) in {0, 1, 8, 9} for i in range(3))
        ]
    test_assume_guarantee_useful_commands(
            N=3,
            name="edge_cells_n3",
            init_states=edge_init,
            block_size=2,
            epsilon=0.0,
        )
    
        # Scenario B: Asymmetric room restrictions (room 0 low, room 1 high) at N=3
    asymmetric_init = [
            k for k in range(10**3)
            if (k % 10) in {0, 1, 2} and ((k // 10) % 10) in {7, 8, 9}
        ]
    test_assume_guarantee_useful_commands(
            N=3,
            name="asymmetric_r0_low_r1_high_n3",
            init_states=asymmetric_init,
            block_size=2,
            epsilon=0.0,
        )
    
    test_assume_guarantee_scale(
        N_values=(3, 5, 10, 25, 50),
        block_size=2,
        epsilon=0.0,
        peak_mem_limit_mb=1.0,
    )

    