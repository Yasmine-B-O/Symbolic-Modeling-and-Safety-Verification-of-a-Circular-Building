"""Shared conventions (Step 0). Do not change without warning the team."""
ND, NU = 10, 3                      # cells per room, number of power levels
T_MIN, T_MAX, CELL_W = 17.0, 22.0, 0.5
U_VALUES = (0.0, 0.3, 0.6)          # u_i = 0.3 * c_i
SCALE = 2000                        # all temperatures are stored as T * 2000 (exact ints)
# cell (k_0..k_{N-1})    -> int  sum k_i * 10**i
# command (c_0..c_{N-1}) -> int  sum c_i * 3**i
# Model: T_i+ = T_i + 0.45(T_{i-1}+T_{i+1}-2T_i) + 0.045(-1-T_i) + 0.09(50-T_i) u_i