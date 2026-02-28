
import numpy as np 
from collections import defaultdict
from gambler import Gambler
import matplotlib.pyplot as plt 


class GamblerValueIterationAgent(): 

    def __init__(
        self,
        env: Gambler, 
        theta = 0.0001, 
        gamma = 1
    ):
        self.theta = theta
        self.env = env
        self.gamma = gamma 
        
        self.v = self._initialize_v() 
        self.pi = self._initialize_pi()
        
        # Track sweeps for visualization
        self.v_history = []
        self.iteration_count = 0

    def _initialize_v(self): 
        v = {}
        for s in self.env.state_space:
            v[s] = 0
        return v 

    def _initialize_pi(self): 
        pi = {} 
        for s in self.env.nonterminal_states: 
            pi[s] = {'best_actions': [0], 'best_value': 0.0, 'action_values': {}}
        return pi 
    
    def value_iteration(self): 
        print("Starting value iteration...")
        
        # Save initial value function
        self.v_history.append(self.v.copy())

        iteration = 0 
        while True:
            delta = 0  
            for s in self.env.nonterminal_states: 
                old_v = self.v[s]
                
                # Track all action values for this state
                action_values = {}
                best_v = float('-inf')
                best_actions = []

                for a in self.env.get_valid_actions_from_state(s=s): 
                    action_value = 0 
                    for prob, next_s, reward in self.env.p[s][a]:
                        action_value +=  prob * (reward + self.gamma * self.v[next_s])
                    
                    action_values[a] = action_value
                    
                    # Check if this action is better than current best
                    if action_value > best_v:
                        best_v = action_value
                        best_actions = [a]  # Start new list with this action
                    elif abs(action_value - best_v) < 1e-10:  # Tie (within floating point precision)
                        best_actions.append(a)

                # Update value function
                self.v[s] = best_v 
                
                # Store comprehensive policy information
                self.pi[s] = {
                    'best_actions': best_actions,
                    'best_value': best_v,
                    'action_values': action_values.copy(),
                    'num_optimal': len(best_actions)
                }

                delta = max(delta, abs(best_v - old_v))
            
            self.v_history.append(self.v.copy())
            iteration +=1 
            print(f"Iteration {iteration}: delta = {delta:.6f}")

            if delta < self.theta: 
                print(f"✅ Value iteration converged after {iteration} iterations!")
                self.iteration_count = iteration
                break

    def get_policy_action(self, state, strategy='first'):
        """
        Get policy action for a state using different tie-breaking strategies.
        
        Args:
            state: The state to get action for
            strategy: 'first', 'last', 'random', 'all'
        
        Returns:
            Action(s) based on strategy
        """
        if state not in self.pi:
            return None
            
        best_actions = self.pi[state]['best_actions']
        
        if strategy == 'first':
            return best_actions[0]
        elif strategy == 'last':
            return best_actions[-1]
        elif strategy == 'random':
            return np.random.choice(best_actions)
        elif strategy == 'all':
            return best_actions
        else:
            return best_actions[0]

    def render_value_function(self, save_path=None):
        """Render the final value function."""
        plt.figure(figsize=(12, 6))
        
        states = sorted(self.env.nonterminal_states)
        values = [self.v[s] for s in states]
        
        plt.plot(states, values, 'b-', linewidth=2, marker='o', markersize=4, alpha=0.7)
        plt.xlabel('Capital (State)', fontsize=12)
        plt.ylabel('Value Function V(s)', fontsize=12)
        plt.title(f'Optimal Value Function\n(ph={self.env.ph}, γ={self.gamma})', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, self.env.max_capital)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Value function plot saved to: {save_path}")
        
        plt.show()

    def render_final_policy(self, save_path=None, strategy='first', show_ties=True):
        """
        Render the final policy with tie information.
        
        Args:
            save_path (str, optional): Path to save the plot
            strategy (str): Tie-breaking strategy for display
            show_ties (bool): Whether to highlight states with multiple optimal actions
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        states = sorted(self.env.nonterminal_states)
        actions = [self.get_policy_action(s, strategy) for s in states]
        num_optimal = [self.pi[s]['num_optimal'] for s in states]
        
        # Plot 1: Policy actions
        colors = ['lightcoral' if n > 1 else 'skyblue' for n in num_optimal]
        bars = ax1.bar(states, actions, alpha=0.7, color=colors, edgecolor='navy')
        ax1.set_xlabel('Capital (State)', fontsize=12)
        ax1.set_ylabel('Optimal Action (Bet Amount)', fontsize=12)
        ax1.set_title(f'Optimal Policy (Strategy: {strategy})\n🔴 = Multiple optimal actions', fontsize=13)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Plot 2: Number of optimal actions
        ax2.bar(states, num_optimal, alpha=0.7, color='lightgreen', edgecolor='darkgreen')
        ax2.set_xlabel('Capital (State)', fontsize=12)
        ax2.set_ylabel('Number of Optimal Actions', fontsize=12)
        ax2.set_title('Number of Equally Optimal Actions per State', fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(0, max(num_optimal) + 0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Policy plot saved to: {save_path}")
        
        plt.show()

    def render_results(self, save_path=None, strategy='first'):
        """Render both the value function and policy in a combined plot."""
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12))
        
        states = sorted(self.env.nonterminal_states)
        values = [self.v[s] for s in states]
        actions = [self.get_policy_action(s, strategy) for s in states]
        num_optimal = [self.pi[s]['num_optimal'] for s in states]
        
        # Plot value function
        ax1.plot(states, values, 'b-', linewidth=2, marker='o', markersize=3, alpha=0.8)
        ax1.set_xlabel('Capital (State)', fontsize=12)
        ax1.set_ylabel('Value Function V(s)', fontsize=12)
        ax1.set_title(f'Optimal Value Function (ph={self.env.ph}, γ={self.gamma})', fontsize=13)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, self.env.max_capital)
        
        # Plot policy with tie highlighting
        colors = ['lightcoral' if n > 1 else 'skyblue' for n in num_optimal]
        ax2.bar(states, actions, alpha=0.7, color=colors, edgecolor='darkred', width=0.8)
        ax2.set_xlabel('Capital (State)', fontsize=12)
        ax2.set_ylabel('Optimal Action (Bet Amount)', fontsize=12)
        ax2.set_title(f'Optimal Policy (🔴 = Ties, Strategy: {strategy})', fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_xlim(0, self.env.max_capital)
        
        # Plot number of optimal actions
        ax3.bar(states, num_optimal, alpha=0.7, color='lightgreen', edgecolor='darkgreen')
        ax3.set_xlabel('Capital (State)', fontsize=12)
        ax3.set_ylabel('Number of Optimal Actions', fontsize=12)
        ax3.set_title(f'Action Degeneracy (Converged in {self.iteration_count} iterations)', fontsize=13)
        ax3.grid(True, alpha=0.3, axis='y')
        ax3.set_xlim(0, self.env.max_capital)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Combined results plot saved to: {save_path}")
        
        plt.show()

    def render_value_evolution(self, save_path=None):
        """Render the evolution of value function across all sweeps."""
        if not self.v_history:
            print("❌ No value function history to plot. Run value_iteration() first.")
            return
        
        plt.figure(figsize=(14, 8))
        
        states = sorted(self.env.nonterminal_states)
        
        # Plot every few iterations to avoid clutter
        plot_every = max(1, len(self.v_history) // 15)
        
        for i, v_snapshot in enumerate(self.v_history[::plot_every]):
            values = [v_snapshot[s] for s in states]
            alpha = 0.2 + 0.8 * (i / max(1, len(self.v_history[::plot_every]) - 1))
            color_intensity = i / max(1, len(self.v_history[::plot_every]) - 1)
            
            plt.plot(states, values, alpha=alpha, 
                    color=plt.cm.Blues(0.3 + 0.7 * color_intensity),
                    linewidth=1.5,
                    label=f'Iteration {i * plot_every}' if i % 3 == 0 else '')
        
        # Highlight final iteration
        final_values = [self.v_history[-1][s] for s in states]
        plt.plot(states, final_values, 'r-', linewidth=3, 
                label=f'Final (Iteration {len(self.v_history)-1})')
        
        plt.xlabel('Capital (State)', fontsize=12)
        plt.ylabel('Value Function V(s)', fontsize=12)
        plt.title(f'Value Function Evolution\n(ph={self.env.ph}, converged in {self.iteration_count} iterations)', 
                 fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Value evolution plot saved to: {save_path}")
        
        plt.show()

    def analyze_results(self):
        """Print detailed analysis of the final results."""
        print("\n" + "="*60)
        print("VALUE ITERATION RESULTS")
        print("="*60)
        print(f"Converged in: {self.iteration_count} iterations")
        print(f"Convergence threshold: {self.theta}")
        print(f"Discount factor: {self.gamma}")
        print(f"Win probability: {self.env.ph}")
        
        # Policy analysis
        first_actions = [self.get_policy_action(s, 'first') for s in self.env.nonterminal_states]
        num_optimal_counts = [self.pi[s]['num_optimal'] for s in self.env.nonterminal_states]
        
        print(f"\nPolicy Statistics:")
        print(f"  Mean bet (first choice): {np.mean(first_actions):.2f}")
        print(f"  Max bet: {max(first_actions)}")
        print(f"  Min bet: {min(first_actions)}")
        print(f"  States with ties: {sum(1 for n in num_optimal_counts if n > 1)}")
        print(f"  Max ties in one state: {max(num_optimal_counts)}")
        print(f"  States with no bet (action=0): {sum(1 for s in self.env.nonterminal_states if 0 in self.pi[s]['best_actions'])}")
        
        # Value function analysis
        values = [self.v[s] for s in self.env.nonterminal_states]
        print(f"\nValue Function Statistics:")
        print(f"  Min value: {min(values):.4f}")
        print(f"  Max value: {max(values):.4f}")
        print(f"  Mean value: {np.mean(values):.4f}")
        print(f"  Std value: {np.std(values):.4f}")
        
        # Find interesting states
        max_value_state = max(self.env.nonterminal_states, key=lambda s: self.v[s])
        states_with_most_ties = [s for s in self.env.nonterminal_states if self.pi[s]['num_optimal'] == max(num_optimal_counts)]
        
        print(f"\nInteresting States:")
        print(f"  Highest value state: {max_value_state} (V={self.v[max_value_state]:.4f})")
        print(f"  Best actions for state {max_value_state}: {self.pi[max_value_state]['best_actions']}")
        print(f"  States with most ties: {states_with_most_ties[:5]} (showing first 5)")
        
        # Show some example states with their ties
        example_states = [1, 25, 50, 75, 99]
        print(f"\nExample States (showing all optimal actions):")
        for s in example_states:
            if s in self.env.nonterminal_states:
                best_actions = self.pi[s]['best_actions']
                print(f"  State {s:2d}: V={self.v[s]:.4f}, π={best_actions} ({len(best_actions)} optimal)")

    def print_detailed_policy(self, max_states=20):
        """Print detailed policy information for debugging."""
        print(f"\nDETAILED POLICY (first {max_states} states):")
        print("State | Value   | Optimal Actions | Action Values")
        print("-" * 60)
        
        for i, s in enumerate(sorted(self.env.nonterminal_states)[:max_states]):
            best_actions = self.pi[s]['best_actions']
            action_values = self.pi[s]['action_values']
            
            print(f"{s:5d} | {self.v[s]:7.4f} | {best_actions} | ", end="")
            print({a: f"{v:.4f}" for a, v in sorted(action_values.items())})


def main():
    print("🎰 Creating Gambler environment...")
    
    try:
        env = Gambler(ph=0.4, max_capital=100)
        print("✅ Environment created successfully!")
        
        agent = GamblerValueIterationAgent(env=env, theta=1e-10)
        
        # Run value iteration
        agent.value_iteration()
        
        # Analyze results
        agent.analyze_results()
        
        # Print detailed policy for first few states
        agent.print_detailed_policy(max_states=100)
        
        # Render all visualizations
        print("\n🎨 Generating visualizations...")
        agent.render_results(save_path="gambler_results.png", strategy='first')
        agent.render_value_evolution(save_path="value_evolution.png")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure the Gambler class is properly implemented!")


if __name__ == "__main__":
    main()



    
    

