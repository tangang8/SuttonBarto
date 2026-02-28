#!/usr/bin/env python3

"""
Visualize value functions and policy for Jack's Car Rental
"""

import numpy as np
import matplotlib.pyplot as plt
from jacks_car_rental import JacksCarRental, JacksCarRentalPolicyIterationAgent

def visualize_value_function_2d(agent, title="Value Function"):
    """Create a 2D heatmap of the value function"""
    max_cars = agent.env.max_cars
    value_grid = np.zeros((max_cars + 1, max_cars + 1))
    
    # Fill the grid with values
    for i in range(max_cars + 1):
        for j in range(max_cars + 1):
            state = (i, j)
            value_grid[i, j] = agent.v.get(state, 0)
    
    plt.figure(figsize=(10, 8))
    im = plt.imshow(value_grid, cmap='viridis', origin='lower')
    plt.colorbar(im, label='Value')
    plt.xlabel('Cars at Location 2')
    plt.ylabel('Cars at Location 1')
    plt.title(title)
    
    # Add value annotations for smaller grids
    if max_cars <= 10:
        for i in range(max_cars + 1):
            for j in range(max_cars + 1):
                plt.text(j, i, f'{value_grid[i, j]:.0f}', 
                        ha='center', va='center', 
                        color='white' if value_grid[i, j] < value_grid.max()/2 else 'black',
                        fontsize=8)
    
    plt.tight_layout()
    plt.show()

def visualize_policy_2d(agent, title="Policy"):
    """Create a 2D visualization of the policy"""
    max_cars = agent.env.max_cars
    policy_grid = np.zeros((max_cars + 1, max_cars + 1))
    
    # Fill the grid with best actions
    for i in range(max_cars + 1):
        for j in range(max_cars + 1):
            state = (i, j)
            if state in agent.pi and agent.pi[state]:
                best_action = max(agent.pi[state], key=agent.pi[state].get)
                policy_grid[i, j] = best_action
            else:
                policy_grid[i, j] = 0
    
    plt.figure(figsize=(10, 8))
    im = plt.imshow(policy_grid, cmap='RdBu_r', origin='lower', 
                   vmin=min(agent.env.actions.keys()), vmax=max(agent.env.actions.keys()))
    plt.colorbar(im, label='Action (Transfer)')
    plt.xlabel('Cars at Location 2')
    plt.ylabel('Cars at Location 1')
    plt.title(title)
    
    # Add action annotations
    if max_cars <= 15:
        for i in range(max_cars + 1):
            for j in range(max_cars + 1):
                action = int(policy_grid[i, j])
                if action != 0:
                    plt.text(j, i, str(action), ha='center', va='center', 
                           color='white' if abs(action) > 2 else 'black', 
                           fontweight='bold', fontsize=8)
    
    plt.tight_layout()
    plt.show()

def print_value_table(agent, max_display=10):
    """Print value function as a table"""
    max_cars = min(agent.env.max_cars, max_display)
    
    print(f"\n{'='*60}")
    print("VALUE FUNCTION TABLE")
    print(f"{'='*60}")
    
    # Header
    print("Loc1\\Loc2", end="")
    for j in range(max_cars + 1):
        print(f"{j:>7}", end="")
    print()
    
    # Values
    for i in range(max_cars + 1):
        print(f"{i:>8}", end="")
        for j in range(max_cars + 1):
            state = (i, j)
            value = agent.v.get(state, 0)
            print(f"{value:>7.0f}", end="")
        print()

def print_policy_table(agent, max_display=10):
    """Print policy as a table"""
    max_cars = min(agent.env.max_cars, max_display)
    
    print(f"\n{'='*60}")
    print("POLICY TABLE (Best Actions)")
    print(f"{'='*60}")
    
    # Header
    print("Loc1\\Loc2", end="")
    for j in range(max_cars + 1):
        print(f"{j:>5}", end="")
    print()
    
    # Actions
    for i in range(max_cars + 1):
        print(f"{i:>8}", end="")
        for j in range(max_cars + 1):
            state = (i, j)
            if state in agent.pi and agent.pi[state]:
                best_action = max(agent.pi[state], key=agent.pi[state].get)
                print(f"{best_action:>5}", end="")
            else:
                print(f"{'--':>5}", end="")
        print()
    
    print("\nAction meanings:")
    print("  Positive: Transfer cars from Location 1 to Location 2")
    print("  Negative: Transfer cars from Location 2 to Location 1")
    print("  Zero: No transfer")

def analyze_specific_states(agent):
    """Analyze specific states that should show transfer behavior"""
    print(f"\n{'='*60}")
    print("DETAILED STATE ANALYSIS")
    print(f"{'='*60}")
    
    # States that should favor negative transfers (2→1)
    imbalanced_states = [
        ((1, 4), "Low cars at 1, high at 2 - should transfer 2→1"),
        ((0, 5), "Empty at 1, full at 2 - should transfer 2→1"),
        ((2, 8), "Low at 1, high at 2 - should transfer 2→1"),
        ((4, 1), "High at 1, low at 2 - should transfer 1→2"),
        ((8, 2), "High at 1, low at 2 - should transfer 1→2"),
        ((5, 0), "Full at 1, empty at 2 - should transfer 1→2"),
    ]
    
    for state, description in imbalanced_states:
        if state[0] <= agent.env.max_cars and state[1] <= agent.env.max_cars:
            print(f"\nState {state}: {description}")
            print(f"Value: {agent.v.get(state, 0):.2f}")
            
            if state in agent.pi and agent.pi[state]:
                # Show all actions and their Q-values
                q_values = {}
                for action in agent.env.actions:
                    if agent.env.check_valid_action(state, action):
                        q_value = 0
                        for prob, next_state, reward in agent.env.p[state][action]:
                            q_value += prob * (reward + agent.gamma * agent.v[next_state])
                        q_values[action] = q_value
                
                # Sort by Q-value
                sorted_q = sorted(q_values.items(), key=lambda x: x[1], reverse=True)
                
                print(f"  {'Action':<8} {'Transfer':<12} {'Q-Value':<10} {'Policy':<8}")
                print("  " + "-" * 40)
                
                for action, q_val in sorted_q[:3]:  # Show top 3
                    transfer = agent.env.actions[action]
                    policy_prob = agent.pi[state].get(action, 0.0)
                    star = "⭐" if policy_prob > 0 else ""
                    print(f"  {action:<8} {str(transfer):<12} {q_val:<10.2f} {policy_prob:<8.3f} {star}")

def run_iteration_by_iteration_analysis():
    """Run policy iteration step by step and show value evolution"""
    print("🔍 STEP-BY-STEP POLICY ITERATION ANALYSIS")
    print("=" * 60)
    
    # Create smaller environment for easier visualization
    env = JacksCarRental(max_cars=5, max_transfers=2)
    agent = JacksCarRentalPolicyIterationAgent(env=env, gamma=0.9, theta=0.1)
    
    print("Initial state:")
    print_value_table(agent)
    print_policy_table(agent)
    analyze_specific_states(agent)
    
    # Run iterations
    for iteration in range(5):  # Max 5 iterations
        print(f"\n{'='*60}")
        print(f"ITERATION {iteration + 1}")
        print(f"{'='*60}")
        
        # Policy evaluation
        print("Running policy evaluation...")
        agent.evaluate_policy()
        
        print(f"Values after evaluation:")
        print_value_table(agent)
        
        # Policy improvement
        print("Running policy improvement...")
        old_policy = {s: dict(actions) for s, actions in agent.pi.items()}
        agent.improve_policy()
        
        print(f"Policy after improvement:")
        print_policy_table(agent)
        
        # Check for changes
        policy_changed = False
        for state in agent.pi:
            old_best = max(old_policy[state], key=old_policy[state].get) if old_policy[state] else None
            new_best = max(agent.pi[state], key=agent.pi[state].get) if agent.pi[state] else None
            if old_best != new_best:
                policy_changed = True
                break
        
        if not policy_changed:
            print("✅ Policy converged!")
            break
        
        analyze_specific_states(agent)
    
    print(f"\n{'='*60}")
    print("FINAL ANALYSIS")
    print(f"{'='*60}")
    
    # Look for negative actions in the final policy
    negative_action_count = 0
    total_states = 0
    
    for state, actions in agent.pi.items():
        if actions:
            best_action = max(actions, key=actions.get)
            total_states += 1
            if best_action < 0:
                negative_action_count += 1
    
    print(f"States with negative transfer actions: {negative_action_count}/{total_states}")
    print(f"Percentage: {100 * negative_action_count / total_states:.1f}%")
    
    if negative_action_count == 0:
        print("❌ No negative transfer actions found!")
        print("This suggests there might be an issue with:")
        print("  1. Reward calculation")
        print("  2. Environment dynamics")
        print("  3. Expected demand vs available inventory")
    else:
        print("✅ Found negative transfer actions as expected")

if __name__ == "__main__":
    run_iteration_by_iteration_analysis() 