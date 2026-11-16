import building_model.py


def get_cell_bounds(cell_tuple):
    temp = 17.0
    bounds = []
    for k in cell_tuple:
        bounds.append([temp*SCALE, (temp+0.5)*SCALE])
        temp+=0.5

    return bounds


def compute_successor_box(cell_tuple, command_tuple):
    N = len(cell_tuple)
    cell_bounds = get_cell_bounds(cell_tuple)
    
    next_cell_bounds = []
    
    for i in range(N):
        left_idx = (i - 1) % N
        right_idx = (i + 1) % N
        
        curr_low, curr_high = cell_bounds[i]
        left_low, left_high = cell_bounds[left_idx]
        right_low, right_high = cell_bounds[right_idx]
        c = command_tuple[i]

        next_low = f_exact(curr_low, left_low, right_low, c)
        next_high = f_exact(curr_high, left_high, right_high, c)
        
        next_cell_bounds.append((next_low, next_high))
        
    return next_cell_bounds


def touched_cells(next_bounds):
    room_cells = []
    for low, high in next_bounds:
        low_c = low / SCALE
        high_c = high / SCALE
        
        # Discretization indices following the project rules
        ilo = int(np.floor((low_c - 17.0) / 0.5))
        ihi = int(np.floor((high_c - 17.0) / 0.5))
        
        min_k = max(0, ilo)
        max_k = min(9, ihi)
        room_cells.append(range(min_k, max_k + 1))
        
    return list(itertools.product(*room_cells))

def oracle_W(N):
    all_states = set(itertools.product(range(10), repeat=N))
    all_commands = list(itertools.product([0, 1, 2], repeat=N))
    
    W = set(all_states)
    controller = {}
    
    iteration = 0
    while True:
        iteration += 1
        new_W = set()
        new_controller = {}
        
        for state in W:
            found_safe_command = False
            for cmd in all_commands:
                succ_bounds = compute_successor_box(state, cmd)
                succ_cells = touched_cells(succ_bounds)
                
                is_safe = True
                for sc in succ_cells:
                    if any(k < 0 or k > 9 for k in sc) or sc not in W:
                        is_safe = False
                        break
                        
                if is_safe:
                    found_safe_command = True
                    new_controller[state] = cmd
                    break
                    
            if found_safe_command:
                new_W.add(state)
                
        if new_W == W:
            print(f"Oracle converged after {iteration} iteration(s) for N={N}.")
            break
        W = new_W
        controller = new_controller
        
    return W, controller

if __name__ == "__main__":
    print("--- Running Oracle for N=3 ---")
    W_3, ctrl_3 = oracle_W(3)
    print(f"Total winning states for N=3: {len(W_3)} out of 1000 (Expected: 1000)")
