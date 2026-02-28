
import numpy as np 
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for silent saving
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.stats import poisson 
import time
from tqdm import tqdm
import os
import pickle
import hashlib 

class JacksCarRental:

    def __init__(
        self, 
        requests_lambda = [3, 4], 
        returns_lambda = [3, 2],
        rental_fee = 10, 
        transfer_fee = -2, 
        max_cars = 20, 
        max_transfers = 5, 
    ):
    
        self.requests_lambda = requests_lambda
        self.returns_lambda= returns_lambda
        self.rental_fee = rental_fee
        self.transfer_fee = transfer_fee
        self.max_cars = max_cars
        self.actions = {i: (-i, i) for i in range(-max_transfers, max_transfers+1)}

        # self.terminal_state = (0, 0)

        # stop computing probabilities for P(X = x) when P(X > x) < truncation_prob
        self.truncation_prob = 0.001 

        self._compute_probabilities()

        self.state_space = [(i, j) for i in range(self.max_cars+1) for j in range(self.max_cars+1)]

        # Env Transition Dynamics with caching
        self.p = self._load_or_compute_dynamics()

    def _compute_probabilities(self): 
        """
        Compute the possible number of requests and returns for each lot, truncating the Poisson distribution
        """
        max_requests = [int(poisson.ppf(1-self.truncation_prob, lam)) for lam in self.requests_lambda]
        max_returns = [int(poisson.ppf(1-self.truncation_prob, lam)) for lam in self.returns_lambda]
        
        # Compute possible values that number of requests/returns for each lot
        self.requests1_vals = np.arange(max_requests[0] + 1)
        self.requests2_vals = np.arange(max_requests[1] + 1)
        self.returns1_vals = np.arange(max_returns[0] + 1)
        self.returns2_vals = np.arange(max_returns[1] + 1)
        

        # Compute PMF for Requests & Returns for each lot 
        self.prob_requests1 = poisson.pmf(k=self.requests1_vals, mu=self.requests_lambda[0])
        self.prob_requests2 = poisson.pmf(k=self.requests2_vals, mu=self.requests_lambda[1])

        self.prob_returns1 = poisson.pmf(k=self.returns1_vals, mu=self.returns_lambda[0])
        self.prob_returns2 = poisson.pmf(k=self.returns2_vals, mu=self.returns_lambda[1])
    
    def _get_cache_key(self):
        """Generate a unique cache key based on environment parameters"""
        params = {
            'requests_lambda': self.requests_lambda,
            'returns_lambda': self.returns_lambda,
            'rental_fee': self.rental_fee,
            'transfer_fee': self.transfer_fee,
            'max_cars': self.max_cars,
            'max_transfers': len(self.actions),  # derived from actions
            'truncation_prob': self.truncation_prob
        }
        # Create a hash of the parameters
        param_str = str(sorted(params.items()))
        return hashlib.md5(param_str.encode()).hexdigest()
    
    def _get_cache_filename(self):
        """Get the cache filename for current parameters"""
        cache_dir = "dynamics_cache"
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        cache_key = self._get_cache_key()
        return os.path.join(cache_dir, f"dynamics_{cache_key}.pkl")
    
    def _load_or_compute_dynamics(self):
        """Load dynamics from cache or compute if not cached"""
        cache_file = self._get_cache_filename()
        
        # Try to load from cache
        if os.path.exists(cache_file):
            try:
                print(f"Loading cached dynamics from {cache_file}...")
                with open(cache_file, 'rb') as f:
                    dynamics = pickle.load(f)
                print("✅ Successfully loaded cached dynamics!")
                return dynamics
            except Exception as e:
                print(f"⚠️  Failed to load cache: {e}")
                print("Computing dynamics from scratch...")
        else:
            print("No cached dynamics found. Computing from scratch...")
        
        # Compute dynamics
        dynamics = self._compute_all_dynamics()
        
        # Save to cache
        try:
            print(f"Saving dynamics to cache: {cache_file}")
            with open(cache_file, 'wb') as f:
                pickle.dump(dynamics, f)
            print("✅ Successfully cached dynamics for future use!")
        except Exception as e:
            print(f"⚠️  Failed to save cache: {e}")
        
        return dynamics
    
    def _compute_all_dynamics(self):
        """Compute all environment dynamics (the original computation)"""
        dynamics = defaultdict(dict)
        
        print("Computing environment dynamics...")
        total_computations = len(self.state_space) * len(self.actions)
        completed = 0
        
        # Try using tqdm, fallback to simple progress if not available
        try:
            with tqdm(total=total_computations, desc="Building transition model") as pbar:
                for s in self.state_space:
                    for a in self.actions: 
                        dynamics[s][a] = self._compute_single_dynamics(s=s, a=a)
                        pbar.update(1)
        except ImportError:
            # Fallback: Simple progress updates
            print(f"Total computations: {total_computations}")
            for s in self.state_space:
                for a in self.actions: 
                    dynamics[s][a] = self._compute_single_dynamics(s=s, a=a)
                    completed += 1
                    
                    # Update every 5% or every 100 computations
                    if completed % max(1, total_computations // 20) == 0:
                        percentage = (completed / total_computations) * 100
                        print(f"Progress: {percentage:.1f}% ({completed}/{total_computations})")
        
        return dynamics

    def _compute_change_in_state(self, s, change): 
        return (int(s[0] + change[0]), int(s[1] + change[1]))
    
    def _check_impossible_state(self, s): 
        """
        You cannot rent more cars than you have. Checks that parking lot cars are not negative. 
        """
        return True if (s[0] < 0) or (s[1] < 0) else False 
        
    def _check_overflow_state(self, s): 
        """
        Lots with more than max_cars cars are sent back to company 
        """
        return (min(self.max_cars, s[0]), min(self.max_cars, s[1]))

    def check_valid_action(self, s, a): 
        new_s = self._compute_change_in_state(s=s, change=self.actions[a])

        return True if (new_s[0] >= 0 and new_s[1] >= 0) else False 

    def compute_reward(self, intermediate_state, req1, req2, a): 
        return int(self.rental_fee * (req1 + req2) + self.transfer_fee * abs(a))

    def _compute_single_dynamics(self, s, a): 
        transitions = [] 

        if not self.check_valid_action(s=s, a=a): 
            return []
        
        # Apply Action 
        intermediate_s = self._compute_change_in_state(s=s, change=self.actions[a])
        intermediate_s = self._check_overflow_state(s=intermediate_s)
        for req1 in self.requests1_vals: 
            if intermediate_s[0] - req1 < 0: 
                continue 
            for req2 in self.requests2_vals: 
                if intermediate_s[1] - req2 < 0: 
                    continue 
                for ret1 in self.returns1_vals: 
                    for ret2 in self.returns2_vals: 
                        lot1_change = ret1 - req1
                        lot2_change = ret2 - req2

                        change = (lot1_change, lot2_change)
                        # Change inventory after requests/transfers 
                        next_s = self._compute_change_in_state(s=intermediate_s, change=change) 
                        next_s = self._check_overflow_state(s=next_s)
                        prob = float(self.prob_requests1[req1] * self.prob_returns1[ret1] * self.prob_requests2[req2] * self.prob_returns2[ret2])
                        reward = self.compute_reward(intermediate_state=intermediate_s, req1=req1, req2=req2, a=a)
                        transitions.append([prob, next_s, reward])

        # Normalize probabilities to sum to 1
        if transitions:
            total_prob = sum(prob for prob, _, _ in transitions)
            if total_prob > 0:
                # Normalize each probability
                for transition in transitions:
                    transition[0] = transition[0] / total_prob
                
                return transitions
            else:
                # If total probability is 0, this shouldn't happen but handle gracefully
                return []
        else:
            return []

    
    def clear_cache(self):
        """Clear the cached dynamics for current parameters"""
        cache_file = self._get_cache_filename()
        if os.path.exists(cache_file):
            os.remove(cache_file)
            print(f"✅ Cleared original environment cache: {cache_file}")
        else:
            print("No original environment cache file to clear")
    
    @staticmethod
    def clear_all_original_cache():
        """Clear all cached dynamics files for original environments"""
        cache_dir = "dynamics_cache"
        if os.path.exists(cache_dir):
            import shutil
            shutil.rmtree(cache_dir)
            print("✅ Cleared all original environment dynamics cache")
        else:
            print("No original environment cache directory to clear")
    
    @staticmethod
    def clear_all_cache():
        """Clear all cached dynamics files (both original and modified)"""
        # Clear original cache
        cache_dir = "dynamics_cache"
        if os.path.exists(cache_dir):
            import shutil
            shutil.rmtree(cache_dir)
            print("✅ Cleared all original environment dynamics cache")
        else:
            print("No original environment cache directory to clear")
        
        # Clear modified cache
        cache_dir_modified = "dynamics_cache_modified"
        if os.path.exists(cache_dir_modified):
            import shutil
            shutil.rmtree(cache_dir_modified)
            print("✅ Cleared all modified environment dynamics cache")
        else:
            print("No modified environment cache directory to clear")
    
    def get_cache_info(self):
        """Get information about the current cache"""
        cache_file = self._get_cache_filename()
        cache_key = self._get_cache_key()
        
        print(f"Cache key: {cache_key}")
        print(f"Cache file: {cache_file}")
        
        if os.path.exists(cache_file):
            file_size = os.path.getsize(cache_file)
            print(f"Cache exists: {file_size / 1024 / 1024:.2f} MB")
            
            # Try to get creation time
            creation_time = os.path.getctime(cache_file)
            print(f"Created: {time.ctime(creation_time)}")
        else:
            print("Cache does not exist")


class JacksCarRentalPolicyIterationAgent: 

    def __init__(
        self, 
        env: JacksCarRental,  
        gamma = 0.9, 
        theta = 0.0001,
    ):
        self.env = env 
        self.gamma = gamma
        self.theta = theta 
        self.pi = self._initialize_policy()
        self.v = {s: 0.0 for s in self.env.state_space}
        self.optimal = False
        self.iteration_count = 0
        
        # Create directory for saving plots
        self.plot_dir = "policy_iteration_plots"
        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir) 
    
    def _initialize_policy(self):
        """
        Initialize uniform random policy over valid actions for each state
        """
        policy = {}
        
        for s in self.env.state_space:
            # Find all valid actions for this state
            valid_actions = []
            for a in self.env.actions:
                if self.env.check_valid_action(s=s, a=a):
                    valid_actions.append(a)
            
            # Initialize uniform probabilities over valid actions
            if valid_actions:
                uniform_prob = 1.0 / len(valid_actions)
                policy[s] = {action: uniform_prob for action in valid_actions}
            else:
                # If no valid actions (shouldn't happen), create empty dict
                policy[s] = {}
        
        return policy
    
    def evaluate_policy(self): 
        while True: 
            delta = 0 

            for s in self.env.state_space: 
                old_v = self.v[s]
                
                new_v = 0
                for action, action_prob in self.pi[s].items():
                    if action_prob > 0:  # Only consider actions with non-zero probability
                        for prob, new_s, reward in self.env.p[s][action]:
                            new_v += action_prob * prob * (reward + self.gamma * self.v[new_s])
                
                self.v[s] = new_v
                delta = max(delta, abs(new_v - old_v))
            if delta < self.theta: 
                break 

    def improve_policy(self): 
        policy_stable = True

        for s in self.env.state_space: 
            old_a = max(self.pi[s], key=self.pi[s].get)
            q_sa = {}
            for a in self.env.actions: 
                if self.env.check_valid_action(s=s, a=a): 
                    q_sa[a] = 0
                    for prob, new_s, reward in self.env.p[s][a]:
                        q_sa[a] += prob * (reward + self.gamma * self.v[new_s])
            # Get all actions with maximum Q-value
            max_value = max(q_sa.values())
            new_a = [action for action, value in q_sa.items() if value == max_value]
            
            # Create uniform probability over all optimal actions
            uniform_prob = 1.0 / len(new_a)
            new_pi_s = {action: uniform_prob if action in new_a else 0.0 for action in self.pi[s].keys()}
            
            self.pi[s] = new_pi_s 

            if old_a not in new_a: 
                policy_stable = False 
        
        if policy_stable: 
            self.optimal = True 
    
    def iterate_policy(self): 
        # Save initial policy and value function
        self.save_policy_plot()
        self.save_value_function_plot()
        
        while not self.optimal:  
            print('Evaluating Policy...')
            self.evaluate_policy() 
            print('Improving Policy...')
            self.improve_policy()
            self.iteration_count += 1
            self.save_policy_plot()  # Save plot after each iteration
            self.save_value_function_plot()  # Save value function after each iteration
            print(f"Completed iteration {self.iteration_count}")
            
    
    def save_policy_plot(self):
        """Save the current policy as an image file"""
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
        plt.title(f'Policy at Iteration {self.iteration_count}')
        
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
        print(f"Saved policy plot: {filename}")

    def save_value_function_plot(self):
        """Save the current value function as an image file"""
        # Create grid for value function visualization
        max_cars = self.env.max_cars
        value_grid = np.zeros((max_cars + 1, max_cars + 1))
        
        # Fill the grid with values
        for i in range(max_cars + 1):
            for j in range(max_cars + 1):
                state = (i, j)
                value_grid[i, j] = self.v.get(state, 0)
        
        # Create the plot
        plt.figure(figsize=(10, 8))
        
        # Plot value function as heatmap
        im = plt.imshow(value_grid, cmap='viridis', origin='lower')
        
        # Add colorbar
        cbar = plt.colorbar(im)
        cbar.set_label('Value', rotation=270, labelpad=20)
        
        # Add grid lines and labels
        plt.xlabel('Cars at Location 2')
        plt.ylabel('Cars at Location 1')
        plt.title(f'Value Function at Iteration {self.iteration_count}')
        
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
        print(f"Saved value function plot: {filename}")

    def render(self, mode='policy', figsize=(12, 5)):
        """
        Render the agent's policy and/or value function
        
        Args:
            mode: 'policy', 'value', or 'both'
            figsize: Figure size for matplotlib plots
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        if mode in ['policy', 'both']:
            self._render_policy(figsize)
        
        if mode in ['value', 'both']:
            self._render_value_function(figsize)
    
    def _render_policy(self, figsize):
        """Render the policy as a grid showing the best action for each state"""
        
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
        plt.figure(figsize=figsize)
        
        # Plot policy as heatmap
        im = plt.imshow(policy_grid, cmap='RdBu_r', origin='lower', 
                       vmin=min(self.env.actions.keys()), vmax=max(self.env.actions.keys()))
        
        # Add colorbar
        cbar = plt.colorbar(im)
        cbar.set_label('Action (Cars to Transfer)', rotation=270, labelpad=20)
        
        # Add grid lines and labels
        plt.xlabel('Cars at Location 2')
        plt.ylabel('Cars at Location 1')
        plt.title('Optimal Policy (Jack\'s Car Rental)')
        
        # Add text annotations for actions
        for i in range(max_cars + 1):
            for j in range(max_cars + 1):
                action = int(policy_grid[i, j])
                if action != 0:
                    plt.text(j, i, str(action), ha='center', va='center', 
                           color='white' if abs(action) > 2 else 'black', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    def _render_value_function(self, figsize):
        """Render the value function as a 3D surface or heatmap"""
        import matplotlib.pyplot as plt
        import numpy as np
        from mpl_toolkits.mplot3d import Axes3D
        
        max_cars = self.env.max_cars
        value_grid = np.zeros((max_cars + 1, max_cars + 1))
        
        # Fill the grid with values
        for i in range(max_cars + 1):
            for j in range(max_cars + 1):
                state = (i, j)
                value_grid[i, j] = self.v.get(state, 0)
        
        # Create subplots for both 2D and 3D views
        fig = plt.figure(figsize=(15, 6))
        
        # 2D Heatmap
        ax1 = fig.add_subplot(121)
        im = ax1.imshow(value_grid, cmap='viridis', origin='lower')
        ax1.set_xlabel('Cars at Location 2')
        ax1.set_ylabel('Cars at Location 1')
        ax1.set_title('Value Function (2D)')
        plt.colorbar(im, ax=ax1, label='Value')
        
        # 3D Surface
        ax2 = fig.add_subplot(122, projection='3d')
        X, Y = np.meshgrid(range(max_cars + 1), range(max_cars + 1))
        surf = ax2.plot_surface(X, Y, value_grid, cmap='viridis', alpha=0.8)
        ax2.set_xlabel('Cars at Location 2')
        ax2.set_ylabel('Cars at Location 1')
        ax2.set_zlabel('Value')
        ax2.set_title('Value Function (3D)')
        
        plt.tight_layout()
        plt.show()
    
    def print_policy_summary(self, sample_states=None):
        """Print a text summary of the policy for specific states"""
        if sample_states is None:
            # Default sample states (corners and center)
            max_cars = self.env.max_cars
            sample_states = [
                (0, 0), (0, max_cars), (max_cars, 0), (max_cars, max_cars),
                (max_cars//2, max_cars//2), (max_cars//4, 3*max_cars//4)
            ]
        
        print("\n" + "="*60)
        print("POLICY SUMMARY")
        print("="*60)
        print(f"{'State':<15} {'Best Action':<12} {'Probability':<12} {'Value':<10}")
        print("-"*60)
        
        for state in sample_states:
            if state in self.pi and self.pi[state]:
                best_action = max(self.pi[state], key=self.pi[state].get)
                best_prob = self.pi[state][best_action]
                value = self.v.get(state, 0)
                
                print(f"{str(state):<15} {best_action:<12} {best_prob:<12.3f} {value:<10.2f}")
            else:
                print(f"{str(state):<15} {'N/A':<12} {'N/A':<12} {0:<10.2f}")
        
        print("="*60)
        print("Action meanings:")
        print("  Positive: Transfer cars from Location 1 to Location 2")
        print("  Negative: Transfer cars from Location 2 to Location 1")
        print("  Zero: No transfer")
    
    def analyze_policy(self):
        """Analyze the policy and provide insights"""
        print("\n" + "="*60)
        print("POLICY ANALYSIS")
        print("="*60)
        
        # Count action frequencies
        action_counts = {}
        total_states = 0
        
        for state, actions in self.pi.items():
            if actions:
                best_action = max(actions, key=actions.get)
                action_counts[best_action] = action_counts.get(best_action, 0) + 1
                total_states += 1
        
        print("Action distribution:")
        for action in sorted(action_counts.keys()):
            count = action_counts[action]
            percentage = 100 * count / total_states
            print(f"  Action {action:2d}: {count:3d} states ({percentage:5.1f}%)")
        
        # Find most common action
        most_common_action = max(action_counts, key=action_counts.get)
        print(f"\nMost common action: {most_common_action}")
        
        # Value function statistics
        values = list(self.v.values())
        print(f"\nValue function statistics:")
        print(f"  Min value: {min(values):8.2f}")
        print(f"  Max value: {max(values):8.2f}")
        print(f"  Mean value: {np.mean(values):8.2f}")
        print(f"  Std value: {np.std(values):8.2f}")
    
    def print_policy_summary(self, sample_states=None):
        """Print a text summary of the policy for specific states"""
        if sample_states is None:
            # Default sample states (corners and center)
            max_cars = self.env.max_cars
            sample_states = [
                (0, 0), (0, max_cars), (max_cars, 0), (max_cars, max_cars),
                (max_cars//2, max_cars//2), (max_cars//4, 3*max_cars//4)
            ]
        
        print("\n" + "="*60)
        print("POLICY SUMMARY")
        print("="*60)
        print(f"{'State':<15} {'Best Action':<12} {'Probability':<12} {'Value':<10}")
        print("-"*60)
        
        for state in sample_states:
            if state in self.pi and self.pi[state]:
                best_action = max(self.pi[state], key=self.pi[state].get)
                best_prob = self.pi[state][best_action]
                value = self.v.get(state, 0)
                
                print(f"{str(state):<15} {best_action:<12} {best_prob:<12.3f} {value:<10.2f}")
            else:
                print(f"{str(state):<15} {'N/A':<12} {'N/A':<12} {0:<10.2f}")
        
        print("="*60)
        print("Action meanings:")
        print("  Positive: Transfer cars from Location 1 to Location 2")
        print("  Negative: Transfer cars from Location 2 to Location 1")
        print("  Zero: No transfer")
   
            



def main():
    print("Creating Jack's Car Rental environment...")
    env = JacksCarRental(max_cars=20, max_transfers=5)  # Smaller for testing
    print("Environment creation completed successfully!")
    
    print("\nCreating Policy Iteration Agent...")
    agent = JacksCarRentalPolicyIterationAgent(env=env, gamma=0.9, theta=0.0001)

    print("\nRunning policy iteration...")
    agent.iterate_policy() 
    agent.render(mode='both')
    
    print(f"\nPolicy iteration completed after {agent.iteration_count} iterations!")
    
    print("\nFinal policy summary:")
    agent.print_policy_summary()
    
    print("\nFinal policy analysis:")
    agent.analyze_policy()

    
    # Uncomment the following lines to run policy iteration and render results
    # print("\nRunning policy iteration...")
    # iterations = agent.policy_iteration(max_iterations=10)
    # print(f"Converged after {iterations} iterations")
    # 
    # print("\nFinal policy analysis:")
    # agent.analyze_policy()
    # agent.print_policy_summary()
    # 
    # # Render the results (requires matplotlib)
    # try:
    #     agent.render(mode='both')
    # except ImportError:
    #     print("Matplotlib not available, skipping visualization")

if __name__ == "__main__":
    main()
