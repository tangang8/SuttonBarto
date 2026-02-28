#!/usr/bin/env python3

"""
Comprehensive debugging and analysis tools for Jack's Car Rental
Combines visualization, step-by-step analysis, and deep policy debugging
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import sys
import os
from collections import defaultdict
import random

sys.path.append(os.path.dirname(__file__))
from jacks_car_rental import JacksCarRental, JacksCarRentalPolicyIterationAgent

class JacksCarRentalAnalyzer:
    """Comprehensive analyzer for Jack's Car Rental debugging"""
    
    def __init__(self, max_cars=5, max_transfers=2):
        """Initialize analyzer"""
        self.max_cars = max_cars
        self.max_transfers = max_transfers
        self.env = None
        self.agent = None
        
    def setup(self):
        """Setup environment and agent"""
        print(f"Setting up environment ({self.max_cars}x{self.max_cars}, {self.max_transfers} transfers)...")
        self.env = JacksCarRental(max_cars=self.max_cars, max_transfers=self.max_transfers)
        self.agent = JacksCarRentalPolicyIterationAgent(env=self.env, gamma=0.9, theta=0.1)
        print("✓ Setup complete")
    
    # ===== INDIVIDUAL STATE-ACTION ANALYSIS =====
    
    def analyze_state_action(self, state, action, show_details=True):
        """Deep analysis of a single state-action pair"""
        print(f"\n{'='*60}")
        print(f"ANALYZING STATE {state} WITH ACTION {action}")
        print(f"{'='*60}")
        
        # Basic info
        transfer = self.env.actions[action]
        print(f"Action {action}: Transfer {transfer} cars")
        print(f"  Interpretation: {self._interpret_action(action)}")
        
        # Check validity
        valid = self.env.check_valid_action(state, action)
        print(f"Action valid: {valid}")
        
        if not valid:
            print("❌ Invalid action - analysis terminated")
            return
        
        # Get transitions
        if state not in self.env.p or action not in self.env.p[state]:
            print("❌ No transitions found")
            return
            
        transitions = self.env.p[state][action]
        print(f"Number of transitions: {len(transitions)}")
        
        # Analyze rewards
        rewards = [reward for _, _, reward in transitions]
        expected_reward = sum(prob * reward for prob, _, reward in transitions)
        
        print(f"Expected reward: {expected_reward:.2f}")
        print(f"Reward range: [{min(rewards)}, {max(rewards)}]")
        
        if show_details:
            print("\nSample transitions:")
            print(f"{'Prob':<8} {'Next State':<12} {'Reward':<8}")
            print("-" * 35)
            
            for i, (prob, next_state, reward) in enumerate(transitions[:5]):
                print(f"{prob:<8.4f} {str(next_state):<12} {reward:<8}")
            
            if len(transitions) > 5:
                print(f"... and {len(transitions) - 5} more")
    
    def _interpret_action(self, action):
        """Interpret what an action means"""
        if action == 0:
            return "No transfer"
        elif action > 0:
            return f"Move {action} cars from Location 1 → Location 2"
        else:
            return f"Move {abs(action)} cars from Location 2 → Location 1"
    
    # ===== Q-VALUE AND POLICY ANALYSIS =====
    
    def analyze_q_values(self, states=None, show_all_actions=False):
        """Analyze Q-values for specific states"""
        if states is None:
            # Default to some interesting states
            states = [
                (0, 0), (1, 4), (4, 1), (2, 3), 
                (self.max_cars, 0), (0, self.max_cars),
                (self.max_cars//2, self.max_cars//2)
            ]
            # Filter to valid states
            states = [s for s in states if s[0] <= self.max_cars and s[1] <= self.max_cars]
        
        print(f"\n{'='*80}")
        print("Q-VALUE ANALYSIS")
        print(f"{'='*80}")
        
        for state in states:
            print(f"\nState {state}:")
            if state not in self.agent.pi:
                print("  ❌ State not in policy")
                continue
            
            # Calculate Q-values
            q_values = {}
            for action in self.env.actions:
                if self.env.check_valid_action(state, action):
                    q_value = 0
                    for prob, next_state, reward in self.env.p[state][action]:
                        q_value += prob * (reward + self.agent.gamma * self.agent.v[next_state])
                    q_values[action] = q_value
            
            # Sort by Q-value
            sorted_q = sorted(q_values.items(), key=lambda x: x[1], reverse=True)
            
            # Show results
            num_to_show = len(sorted_q) if show_all_actions else min(3, len(sorted_q))
            
            print(f"  {'Action':<8} {'Transfer':<15} {'Q-Value':<10} {'Policy':<8} {'Optimal'}")
            print("  " + "-" * 55)
            
            for i, (action, q_val) in enumerate(sorted_q[:num_to_show]):
                transfer = self.env.actions[action]
                policy_prob = self.agent.pi[state].get(action, 0.0)
                optimal = "⭐" if policy_prob > 0 else ""
                
                print(f"  {action:<8} {str(transfer):<15} {q_val:<10.2f} {policy_prob:<8.3f} {optimal}")
    
    def find_negative_transfer_states(self):
        """Find states where negative transfers (2→1) are optimal"""
        print(f"\n{'='*60}")
        print("NEGATIVE TRANSFER ANALYSIS")
        print(f"{'='*60}")
        
        negative_optimal_states = []
        negative_suboptimal_states = []
        
        for state in self.env.state_space:
            if state in self.agent.pi:
                # Get best action
                best_action = max(self.agent.pi[state], key=self.agent.pi[state].get)
                
                if best_action < 0:
                    negative_optimal_states.append(state)
                
                # Check if any negative action has decent Q-value
                q_values = {}
                for action in self.env.actions:
                    if self.env.check_valid_action(state, action):
                        q_value = 0
                        for prob, next_state, reward in self.env.p[state][action]:
                            q_value += prob * (reward + self.agent.gamma * self.agent.v[next_state])
                        q_values[action] = q_value
                
                if q_values:
                    max_q = max(q_values.values())
                    negative_actions = [a for a in q_values if a < 0]
                    
                    for neg_action in negative_actions:
                        q_diff = max_q - q_values[neg_action]
                        if q_diff < 2.0:  # Close to optimal
                            negative_suboptimal_states.append((state, neg_action, q_diff))
        
        print(f"States with optimal negative transfers: {len(negative_optimal_states)}")
        for state in negative_optimal_states[:5]:
            best_action = max(self.agent.pi[state], key=self.agent.pi[state].get)
            print(f"  State {state}: Action {best_action} ({self._interpret_action(best_action)})")
        
        print(f"\nStates with near-optimal negative transfers: {len(negative_suboptimal_states)}")
        for state, action, q_diff in sorted(negative_suboptimal_states, key=lambda x: x[2])[:5]:
            print(f"  State {state}: Action {action} (Q-gap: {q_diff:.2f})")
        
        total_states = len(self.env.state_space)
        percentage = 100 * len(negative_optimal_states) / total_states
        print(f"\nNegative transfer percentage: {percentage:.1f}% ({len(negative_optimal_states)}/{total_states})")
        
        if len(negative_optimal_states) == 0:
            print("❌ NO NEGATIVE TRANSFERS FOUND!")
            print("This suggests a potential issue with the algorithm.")
        
        return negative_optimal_states, negative_suboptimal_states
    
    # ===== VISUALIZATION =====
    
    def create_value_table(self, max_display=None):
        """Create a readable value function table"""
        if max_display is None:
            max_display = min(self.max_cars, 10)
        
        print(f"\n{'='*60}")
        print("VALUE FUNCTION TABLE")
        print(f"{'='*60}")
        
        # Header
        print("Loc1\\Loc2", end="")
        for j in range(max_display + 1):
            print(f"{j:>8}", end="")
        print()
        
        # Values
        for i in range(max_display + 1):
            print(f"{i:>8}", end="")
            for j in range(max_display + 1):
                state = (i, j)
                value = self.agent.v.get(state, 0)
                print(f"{value:>8.0f}", end="")
            print()
    
    def create_policy_table(self, max_display=None):
        """Create a readable policy table"""
        if max_display is None:
            max_display = min(self.max_cars, 10)
        
        print(f"\n{'='*60}")
        print("POLICY TABLE (Best Actions)")
        print(f"{'='*60}")
        
        # Header
        print("Loc1\\Loc2", end="")
        for j in range(max_display + 1):
            print(f"{j:>6}", end="")
        print()
        
        # Actions
        for i in range(max_display + 1):
            print(f"{i:>8}", end="")
            for j in range(max_display + 1):
                state = (i, j)
                if state in self.agent.pi and self.agent.pi[state]:
                    best_action = max(self.agent.pi[state], key=self.agent.pi[state].get)
                    print(f"{best_action:>6}", end="")
                else:
                    print(f"{'--':>6}", end="")
            print()
        
        print("\nLegend:")
        print("  Positive: Transfer cars from Location 1 → Location 2")
        print("  Negative: Transfer cars from Location 2 → Location 1")
        print("  Zero: No transfer")
    
    def save_value_heatmap(self, filename="value_function.png"):
        """Save value function as heatmap"""
        value_grid = np.zeros((self.max_cars + 1, self.max_cars + 1))
        
        for i in range(self.max_cars + 1):
            for j in range(self.max_cars + 1):
                state = (i, j)
                value_grid[i, j] = self.agent.v.get(state, 0)
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(value_grid, cmap='viridis', origin='lower')
        plt.colorbar(im, label='Value')
        plt.xlabel('Cars at Location 2')
        plt.ylabel('Cars at Location 1')
        plt.title('Value Function')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved value heatmap: {filename}")
    
    def save_policy_heatmap(self, filename="policy.png"):
        """Save policy as heatmap"""
        policy_grid = np.zeros((self.max_cars + 1, self.max_cars + 1))
        
        for i in range(self.max_cars + 1):
            for j in range(self.max_cars + 1):
                state = (i, j)
                if state in self.agent.pi and self.agent.pi[state]:
                    best_action = max(self.agent.pi[state], key=self.agent.pi[state].get)
                    policy_grid[i, j] = best_action
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(policy_grid, cmap='RdBu_r', origin='lower', 
                       vmin=min(self.env.actions.keys()), vmax=max(self.env.actions.keys()))
        plt.colorbar(im, label='Action')
        plt.xlabel('Cars at Location 2')
        plt.ylabel('Cars at Location 1')
        plt.title('Optimal Policy')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved policy heatmap: {filename}")
    
    # ===== STEP-BY-STEP ANALYSIS =====
    
    def run_step_by_step_analysis(self, max_iterations=3):
        """Run policy iteration step by step with detailed analysis"""
        print(f"\n{'='*80}")
        print("STEP-BY-STEP POLICY ITERATION ANALYSIS")
        print(f"{'='*80}")
        
        # Initial state
        print("=== INITIAL STATE ===")
        self.create_value_table()
        self.create_policy_table()
        
        # Key states to track
        key_states = [(1, 4), (4, 1), (2, 3), (0, self.max_cars), (self.max_cars, 0)]
        key_states = [s for s in key_states if s[0] <= self.max_cars and s[1] <= self.max_cars]
        
        self.analyze_q_values(key_states)
        
        # Run iterations
        for iteration in range(max_iterations):
            print(f"\n{'='*80}")
            print(f"ITERATION {iteration + 1}")
            print(f"{'='*80}")
            
            # Store old state for comparison
            old_values = dict(self.agent.v)
            old_policy = {s: dict(actions) for s, actions in self.agent.pi.items()}
            
            # Run one iteration
            print("Running policy evaluation...")
            self.agent.evaluate_policy()
            
            print("Running policy improvement...")
            self.agent.improve_policy()
            
            # Analyze changes
            value_changes = sum(abs(self.agent.v[s] - old_values[s]) for s in self.agent.v)
            print(f"Total value change: {value_changes:.2f}")
            
            # Check policy changes
            policy_changes = 0
            for state in self.agent.pi:
                old_best = max(old_policy[state], key=old_policy[state].get) if old_policy[state] else None
                new_best = max(self.agent.pi[state], key=self.agent.pi[state].get) if self.agent.pi[state] else None
                if old_best != new_best:
                    policy_changes += 1
            
            print(f"Policy changes: {policy_changes} states")
            
            # Show current state
            self.create_value_table()
            self.create_policy_table()
            self.analyze_q_values(key_states)
            
            if self.agent.optimal:
                print("✅ CONVERGED!")
                break
        
        # Final analysis
        print(f"\n{'='*80}")
        print("FINAL ANALYSIS")
        print(f"{'='*80}")
        
        self.find_negative_transfer_states()
    
    # ===== MAIN DEBUGGING FUNCTIONS =====
    
    def debug_reward_calculation(self):
        """Debug reward calculation for specific scenarios"""
        print(f"\n{'='*60}")
        print("REWARD CALCULATION DEBUG")
        print(f"{'='*60}")
        
        scenarios = [
            ((1, 4), -1, "Low-High inventory, transfer 2→1"),
            ((4, 1), 1, "High-Low inventory, transfer 1→2"),
            ((2, 2), 0, "Balanced inventory, no transfer"),
            ((0, self.max_cars), -1, "Empty-Full, transfer 2→1"),
            ((self.max_cars, 0), 1, "Full-Empty, transfer 1→2"),
        ]
        
        for state, action, description in scenarios:
            if state[0] <= self.max_cars and state[1] <= self.max_cars:
                print(f"\n{description}")
                self.analyze_state_action(state, action, show_details=False)
    
    def run_comprehensive_analysis(self):
        """Run all analysis functions"""
        print("🔍 COMPREHENSIVE JACK'S CAR RENTAL ANALYSIS")
        print("=" * 80)
        
        # Setup
        self.setup()
        
        # Debug reward calculation
        self.debug_reward_calculation()
        
        # Run step-by-step analysis
        self.run_step_by_step_analysis()
        
        # Save visualizations
        self.save_value_heatmap()
        self.save_policy_heatmap()
        
        print(f"\n{'='*80}")
        print("ANALYSIS COMPLETE")
        print(f"{'='*80}")

def quick_debug(max_cars=3, max_transfers=1):
    """Quick debugging session"""
    analyzer = JacksCarRentalAnalyzer(max_cars=max_cars, max_transfers=max_transfers)
    analyzer.setup()
    
    # Just run a few key analyses
    analyzer.debug_reward_calculation()
    analyzer.agent.evaluate_policy()
    analyzer.agent.improve_policy()
    analyzer.find_negative_transfer_states()
    analyzer.create_policy_table()

def full_analysis(max_cars=5, max_transfers=2):
    """Full analysis session"""
    analyzer = JacksCarRentalAnalyzer(max_cars=max_cars, max_transfers=max_transfers)
    analyzer.run_comprehensive_analysis()

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        quick_debug()
    else:
        full_analysis() 