from typing import Dict, List, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
import os
import itertools
from windygw import WindyGridworld, WindyGridworldSARSAAgent
from windykingsgw import WindyKingsGridworld

class ParameterSweep:
    """Evaluate different parameter combinations for convergence speed"""
    
    def __init__(self, env_class, env_kwargs=None):
        self.env_class = env_class
        self.env_kwargs = env_kwargs or {}
        self.results = []
    
    def run_experiment(self, param_grid: Dict[str, List], 
                      num_runs: int = 3, 
                      stability_threshold: float = 1.5,
                      max_episodes: int = 10000) -> List[Dict]:
        """
        Run parameter sweep to find fastest convergence
        
        Args:
            param_grid: Dictionary of parameter names to lists of values
            num_runs: Number of independent runs per parameter combination
            stability_threshold: Maximum std deviation for stable learning
            max_episodes: Maximum episodes to run each experiment
            
        Returns:
            List of results with convergence metrics
        """
        # Generate all parameter combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(itertools.product(*param_values))
        
        print(f"🧪 Running parameter sweep with {len(param_combinations)} combinations")
        print(f"📊 {num_runs} runs per combination = {len(param_combinations) * num_runs} total experiments")
        
        for i, param_combo in enumerate(param_combinations):
            # Create parameter dictionary
            params = dict(zip(param_names, param_combo))
            
            print(f"\n🔬 Experiment {i+1}/{len(param_combinations)}: {params}")
            
            convergence_episodes = []
            final_avg_steps_list = []
            
            for run in range(num_runs):
                # Create environment and agent with fixed num_episodes
                env = self.env_class(**self.env_kwargs)
                agent = WindyGridworldSARSAAgent(env=env, num_episodes=max_episodes, **params)
                
                # Train and track performance
                performance_data = agent.sarsa(track_performance=True)
                
                # Calculate convergence metrics
                convergence_ep = self._find_convergence_episode(
                    performance_data, stability_threshold
                )
                final_avg_steps = np.mean(performance_data['steps'][-100:])  # Last 100 episodes
                
                convergence_episodes.append(convergence_ep)
                final_avg_steps_list.append(final_avg_steps)
                
                print(f"  Run {run+1}: Converged at episode {convergence_ep}, Final avg steps: {final_avg_steps:.1f}")
            
            # Store results
            result = {
                'parameters': params,
                'convergence_episodes': convergence_episodes,
                'mean_convergence': np.mean(convergence_episodes),
                'std_convergence': np.std(convergence_episodes),
                'final_avg_steps': final_avg_steps_list,
                'mean_final_steps': np.mean(final_avg_steps_list),
                'stability_threshold': stability_threshold
            }
            
            self.results.append(result)
            
            print(f"  📈 Average convergence: {result['mean_convergence']:.1f} ± {result['std_convergence']:.1f} episodes")
        
        return self.results
    
    def _find_convergence_episode(self, performance_data, stability_threshold=0.5, window=200):
        """
        Find convergence when learning becomes stable (steps are stationary)
        
        Args:
            performance_data: Training data
            stability_threshold: Maximum std deviation for convergence
            window: Window size for checking stability
            
        Returns:
            Episode number when learning converged, or len(steps) if didn't converge
        """
        steps = performance_data['steps']
        
        if len(steps) < window * 2:
            return len(steps)  # Not enough data
        
        # Look for stability: when std deviation stays low for extended period
        min_stability_period = window // 2  # Must be stable for half the window
        
        for i in range(window, len(steps) - min_stability_period):
            # Check if the next 'min_stability_period' episodes are stable
            stable_episodes = 0
            
            for j in range(i, min(i + min_stability_period, len(steps) - window)):
                current_window = steps[j:j+window]
                rolling_std = np.std(current_window)
                
                if rolling_std <= stability_threshold:
                    stable_episodes += 1
                else:
                    break
            
            # If we found enough consecutive stable episodes
            if stable_episodes >= min_stability_period:
                return i
        
        return len(steps)  # Didn't converge
    
    def plot_convergence_comparison(self, top_n=5, save_dir="plots"):
        """Plot convergence comparison for top performing parameter sets"""
        if not self.results:
            print("No results to plot!")
            return
        
        # Sort by convergence speed (lower is better)
        sorted_results = sorted(self.results, key=lambda x: x['mean_convergence'])
        top_results = sorted_results[:top_n]
        
        # Create convergence comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Convergence episodes
        param_labels = []
        convergence_means = []
        convergence_stds = []
        
        for result in top_results:
            # Create short parameter label
            params = result['parameters']
            label = ', '.join([f"{k}={v}" for k, v in params.items()])
            param_labels.append(label)
            convergence_means.append(result['mean_convergence'])
            convergence_stds.append(result['std_convergence'])
        
        x_pos = np.arange(len(param_labels))
        ax1.bar(x_pos, convergence_means, yerr=convergence_stds, capsize=5, alpha=0.7)
        ax1.set_xlabel('Parameter Combinations')
        ax1.set_ylabel('Episodes to Convergence')
        ax1.set_title('Convergence Speed Comparison')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(param_labels, rotation=45, ha='right')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Final average steps
        final_means = [r['mean_final_steps'] for r in top_results]
        ax2.bar(x_pos, final_means, alpha=0.7)
        ax2.set_xlabel('Parameter Combinations')
        ax2.set_ylabel('Final Avg Steps')
        ax2.set_title('Final Performance Comparison')
        ax2.invert_yaxis()  # Lower steps = better
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(param_labels, rotation=45, ha='right')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        os.makedirs(save_dir, exist_ok=True)
        plot_path = os.path.join(save_dir, 'parameter_convergence_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Convergence comparison saved to: {plot_path}")
        plt.close()
    
    def get_best_parameters(self, metric='convergence'):
        """Get the best parameter combination based on specified metric"""
        if not self.results:
            return None
        
        if metric == 'convergence':
            best = min(self.results, key=lambda x: x['mean_convergence'])
            print(f"\n🏆 FASTEST CONVERGENCE:")
            print(f"Parameters: {best['parameters']}")
            print(f"Convergence: {best['mean_convergence']:.1f} ± {best['std_convergence']:.1f} episodes")
            print(f"Final avg steps: {best['mean_final_steps']:.1f}")
            
        elif metric == 'performance':
            best = min(self.results, key=lambda x: x['mean_final_steps'])  # Lower steps = better
            print(f"\n🏆 BEST FINAL PERFORMANCE:")
            print(f"Parameters: {best['parameters']}")
            print(f"Final avg steps: {best['mean_final_steps']:.1f}")
            print(f"Convergence: {best['mean_convergence']:.1f} ± {best['std_convergence']:.1f} episodes")
        
        return best


def run_parameter_sweep_example():
    """Example parameter sweep for WindyKingsGridworld"""
    
    # Define parameter grid - reduced combinations for faster testing
    param_grid = {
        'alpha': [0.1, 0.25, 0.5],
        'epsilon': [0.1, 0.2],
        'epsilon_decay_rate': [0.99, 0.95, 0.8]
    }
    
    # Run sweep
    sweep = ParameterSweep(
        env_class=WindyKingsGridworld,
        env_kwargs={'num_wind_states': 1}
    )
    
    results = sweep.run_experiment(
        param_grid=param_grid,
        num_runs=100,
        stability_threshold=1.5,  # Max std deviation for stable learning
        max_episodes=10000
    )
    
    # Analyze results
    sweep.plot_convergence_comparison(top_n=25)
    best_convergence = sweep.get_best_parameters('convergence')
    best_performance = sweep.get_best_parameters('performance')
    
    return sweep, results


if __name__ == "__main__":
    sweep, results = run_parameter_sweep_example()
