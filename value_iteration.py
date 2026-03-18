import numpy as np
from gridworld import GridWorld

def run_value_iteration(env, threshold=1e-6, max_iteration=2):
    """
    Finds optimal utilities and policy using Value Iteration.
    [cite: 29, 30]
    """
    # Initialize utilities to zero
    U = np.zeros((env.rows, env.cols))
    # Track the utility of the Start state for the iteration plot [cite: 30]
    start_history = []
    
    iteration = 0
    while True:
        U_new = np.copy(U)
        delta = 0
        
        # Iterate over every state in the grid
        for r in range(env.rows):
            for c in range(env.cols):
                # Skip wall states [cite: 29]
                if env.walls[r, c]:
                    continue
                
                # Calculate expected utility for each action 
                action_values = []
                for action in env.actions:
                    expected_value = 0
                    # Get the (probability, next_state) pairs [cite: 25, 26]
                    transitions = env.get_transition_prob(r, c, action)
                    
                    for prob, (next_r, next_c) in transitions:
                        expected_value += prob * U[next_r, next_c]
                    
                    action_values.append(expected_value)
                
                # Bellman Equation: U(s) = R(s) + gamma * max(Expected Utility) [cite: 31]
                U_new[r, c] = env.rewards[r, c] + env.gamma * max(action_values)
                
                # Track the maximum change for convergence check
                delta = max(delta, abs(U_new[r, c] - U[r, c]))
        
        U = U_new
        start_history.append(U[env.start_pos])
        iteration += 1
        
        
        # if iteration > max_iteration:
        #     break
            
        # Check for convergence
        if delta < threshold:
            print(f"Value Iteration converged after {iteration} iterations.")
            break
        
    
    # Extract the optimal policy based on the final utilities [cite: 29]
    policy = np.full((env.rows, env.cols), None)
    for r in range(env.rows):
        for c in range(env.cols):
            if env.walls[r, c]:
                continue
            
            best_action = None
            best_val = -float('inf')
            
            for action in env.actions:
                val = sum(p * U[nr, nc] for p, (nr, nc) in env.get_transition_prob(r, c, action))
                if val > best_val:
                    best_val = val
                    best_action = action
            policy[r, c] = best_action
            
    return U, policy, start_history

# --- Execution ---
env = GridWorld()

# 1. Calculate Utilities and Policy
final_U, optimal_policy, history = run_value_iteration(env)

# 2. Visualize the results [cite: 46, 47]
env.visualize_grid(final_U, policy=optimal_policy, title="Optimal Policy & Utilities (Value Iteration)")

# 3. Plot Utility estimates over time 
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 5))
plt.plot(history)
plt.xlabel("Iterations")
plt.ylabel(f"Utility of Start State {env.start_pos}")
plt.title("Convergence of Utility Estimates")
plt.grid(True)
plt.show()