#!/usr/bin/env python3

"""
Modified Jack's Car Rental Environment
Inherits from JacksCarRental but allows customization of dynamics computation
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from jacks_car_rental import JacksCarRental, JacksCarRentalPolicyIterationAgent
import numpy as np
from collections import defaultdict

class JacksCarRentalModified(JacksCarRental):
    """
    Modified version of Jack's Car Rental that allows customization of dynamics computation
    """
    
    def __init__(self, 
                 requests_lambda=[3, 4], 
                 returns_lambda=[3, 2],
                 rental_fee=10, 
                 transfer_fee=-2, 
                 max_cars=20, 
                 max_transfers=5,
                 overflow_fee=-4, 
                 overflow_limit = 10, 
                 modification_name="modified"):
        """
        Initialize modified environment
        
        Args:
            modification_name: String to identify this modification in cache files
        """
        self.modification_name = modification_name
        self.overflow_fee = overflow_fee 
        self.overflow_limit = overflow_limit 
        super().__init__(requests_lambda, returns_lambda, rental_fee, 
                        transfer_fee, max_cars, max_transfers)
    
    def _get_cache_key(self):
        """Override cache key to include modification name"""
        params = {
            'requests_lambda': self.requests_lambda,
            'returns_lambda': self.returns_lambda,
            'rental_fee': self.rental_fee,
            'transfer_fee': self.transfer_fee,
            'max_cars': self.max_cars,
            'max_transfers': len(self.actions),
            'truncation_prob': self.truncation_prob,
            'overflow_fee': self.overflow_fee, 
            'overflow_limit': self.overflow_limit,
            'modification': self.modification_name  # Add modification identifier
        }
        # Create a hash of the parameters
        param_str = str(sorted(params.items()))
        import hashlib
        return hashlib.md5(param_str.encode()).hexdigest()
    
    def _get_cache_filename(self):
        """Override to use separate cache directory for modified environments"""
        cache_dir = "dynamics_cache_modified"
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        cache_key = self._get_cache_key()
        return os.path.join(cache_dir, f"dynamics_{cache_key}.pkl")
    
    def clear_cache(self):
        """Clear the cached dynamics for current modified environment parameters"""
        cache_file = self._get_cache_filename()
        if os.path.exists(cache_file):
            os.remove(cache_file)
            print(f"✅ Cleared modified environment cache: {cache_file}")
        else:
            print("No modified environment cache file to clear")
    
    @staticmethod
    def clear_all_modified_cache():
        """Clear all cached dynamics files for modified environments"""
        cache_dir = "dynamics_cache_modified"
        if os.path.exists(cache_dir):
            import shutil
            shutil.rmtree(cache_dir)
            print("✅ Cleared all modified environment dynamics cache")
        else:
            print("No modified environment cache directory to clear")
    
    
    def compute_reward(self, intermediate_state, req1, req2, a): 
        transfer_fee_mod = self.transfer_fee * abs(a) if a <= 0 else self.transfer_fee * (a-1)
        overflow_fee_mod = self.overflow_fee * ((intermediate_state[0] > self.overflow_limit) + (intermediate_state[1] > self.overflow_limit))

        return int(self.rental_fee * (req1 + req2) + transfer_fee_mod + overflow_fee_mod)



class JacksCarRentalModifiedPolicyIterationAgent(JacksCarRentalPolicyIterationAgent):
    """
    Modified Policy Iteration Agent that saves plots in a separate directory
    """
    
    def __init__(self, env: JacksCarRentalModified, gamma=0.9, theta=0.1):
        """
        Initialize the modified policy iteration agent
        
        Args:
            env: JacksCarRentalModified environment
            gamma: Discount factor
            theta: Convergence threshold
        """
        # Initialize parent class
        super().__init__(env, gamma, theta)
        
        # Override plot directory for modified environment
        self.plot_dir = "policy_iteration_plots_modified"
        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir)
    
    def save_policy_plot(self):
        """Save the current policy as an image file (modified version)"""
        # Create grid for policy visualization
        max_cars = self.env.max_cars
        policy_grid = np.zeros((max_cars + 1, max_cars + 1))
        
        # Fill the grid with best actions
        for i in range(max_cars + 1):
            for j in range(max_cars + 1):
                state = (i, j)
                if state in self.pi and self.pi[state]:
                    best_action = max(self.pi[state], key=self.pi[state].get)
                    policy_grid[i, j] = best_action
                else:
                    policy_grid[i, j] = 0  # Default to no action
        
        # Create the plot
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 8))
        
        # Plot policy as heatmap
        im = plt.imshow(policy_grid, cmap='RdBu_r', origin='lower', 
                       vmin=min(self.env.actions.keys()), vmax=max(self.env.actions.keys()))
        
        # Add colorbar
        cbar = plt.colorbar(im)
        cbar.set_label('Action (Cars to Transfer)', rotation=270, labelpad=20)
        
        # Add grid lines and labels
        plt.xlabel('Cars at Location 2')
        plt.ylabel('Cars at Location 1')
        plt.title(f'Modified Policy at Iteration {self.iteration_count}')
        
        # Add text annotations for actions
        for i in range(max_cars + 1):
            for j in range(max_cars + 1):
                action = int(policy_grid[i, j])
                if action != 0:
                    plt.text(j, i, str(action), ha='center', va='center', 
                           color='white' if abs(action) > 2 else 'black', fontweight='bold')
        
        plt.tight_layout()
        
        # Save the plot
        filename = f"{self.plot_dir}/policy_iteration_{self.iteration_count:03d}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()  # Close the figure to free memory
        print(f"Saved modified policy plot: {filename}")

    def save_value_function_plot(self):
        """Save the current value function as an image file (modified version)"""
        # Create grid for value function visualization
        max_cars = self.env.max_cars
        value_grid = np.zeros((max_cars + 1, max_cars + 1))
        
        # Fill the grid with values
        for i in range(max_cars + 1):
            for j in range(max_cars + 1):
                state = (i, j)
                value_grid[i, j] = self.v.get(state, 0)
        
        # Create the plot
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 8))
        
        # Plot value function as heatmap
        im = plt.imshow(value_grid, cmap='viridis', origin='lower')
        
        # Add colorbar
        cbar = plt.colorbar(im)
        cbar.set_label('Value', rotation=270, labelpad=20)
        
        # Add grid lines and labels
        plt.xlabel('Cars at Location 2')
        plt.ylabel('Cars at Location 1')
        plt.title(f'Modified Value Function at Iteration {self.iteration_count}')
        
        # Add text annotations for values (only for smaller grids to avoid clutter)
        if max_cars <= 10:
            for i in range(max_cars + 1):
                for j in range(max_cars + 1):
                    value = value_grid[i, j]
                    plt.text(j, i, f'{value:.1f}', ha='center', va='center', 
                           color='white' if value > np.mean(value_grid) else 'black', 
                           fontsize=8, fontweight='bold')
        
        plt.tight_layout()
        
        # Save the plot
        filename = f"{self.plot_dir}/value_function_{self.iteration_count:03d}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()  # Close the figure to free memory
        print(f"Saved modified value function plot: {filename}")


if __name__ == "__main__":
    print("Creating Jack's Car Rental Modified environment...")
    env = JacksCarRentalModified(max_cars=20, max_transfers=5) 
    print("Environment creation completed successfully!")
    
    print("\nCreating Modified Policy Iteration Agent...")
    agent = JacksCarRentalModifiedPolicyIterationAgent(env=env, gamma=0.9, theta=0.001)

    print("\nRunning policy iteration...")
    agent.iterate_policy() 
    agent.render(mode='both')
    
    print(f"\nPolicy iteration completed after {agent.iteration_count} iterations!")
    
    print("\nFinal policy summary:")
    agent.print_policy_summary()
    
    print("\nFinal policy analysis:")
    agent.analyze_policy()