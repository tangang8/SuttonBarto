import numpy as np
import matplotlib.pyplot as plt
from windykingsgw import WindyKingsGridworld
from windygw import WindyGridworldSARSAAgent

def compare_parameters(param_sets, num_runs=3, max_episodes=10000):
    """
    Quick comparison of parameter sets for convergence speed
    
    Args:
        param_sets: List of parameter dictionaries to compare
        num_runs: Number of runs per parameter set
        max_episodes: Maximum episodes per run
    """
    results = []
    
    for i, params in enumerate(param_sets):
        print(f"\n🧪 Testing parameter set {i+1}: {params}")
        
        convergence_times = []
        
        for run in range(num_runs):
            env = WindyKingsGridworld(num_wind_states=3)
            agent = WindyGridworldSARSAAgent(env=env, num_episodes=max_episodes, **params)
            
            performance_data = agent.sarsa(track_performance=True)
            
            # Find convergence (95% success rate over 100 episodes)
            success = performance_data['success']
            convergence_episode = max_episodes
            
            for ep in range(100, len(success)):
                recent_success = np.mean(success[ep-100:ep])
                if recent_success >= 0.95:
                    convergence_episode = ep
                    break
            
            convergence_times.append(convergence_episode)
            print(f"  Run {run+1}: Converged at episode {convergence_episode}")
        
        avg_convergence = np.mean(convergence_times)
        std_convergence = np.std(convergence_times)
        
        results.append({
            'params': params,
            'convergence_times': convergence_times,
            'avg_convergence': avg_convergence,
            'std_convergence': std_convergence
        })
        
        print(f"  📊 Average: {avg_convergence:.1f} ± {std_convergence:.1f} episodes")
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    
    param_labels = []
    avg_times = []
    std_times = []
    
    for i, result in enumerate(results):
        # Create label from key parameters
        params = result['params']
        label = f"α={params.get('alpha', 0.1)}, ε={params.get('epsilon', 0.1)}\ndecay={params.get('epsilon_decay_rate', 0.995)}"
        param_labels.append(label)
        avg_times.append(result['avg_convergence'])
        std_times.append(result['std_convergence'])
    
    x_pos = np.arange(len(param_labels))
    bars = ax.bar(x_pos, avg_times, yerr=std_times, capsize=5, alpha=0.7)
    
    # Color bars based on performance (green=faster, red=slower)
    min_time = min(avg_times)
    max_time = max(avg_times)
    for i, bar in enumerate(bars):
        # Normalize to 0-1, then map to red-green
        norm_time = (avg_times[i] - min_time) / (max_time - min_time) if max_time > min_time else 0
        color = plt.cm.RdYlGn(1 - norm_time)  # Invert so green=fast
        bar.set_color(color)
    
    ax.set_xlabel('Parameter Combinations')
    ax.set_ylabel('Episodes to 95% Success Rate')
    ax.set_title('Parameter Comparison: Convergence Speed')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(param_labels)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/parameter_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Comparison plot saved to plots/parameter_comparison.png")
    plt.show()
    
    # Print summary
    best_idx = np.argmin(avg_times)
    print(f"\n🏆 FASTEST CONVERGENCE:")
    print(f"Parameters: {results[best_idx]['params']}")
    print(f"Average convergence: {results[best_idx]['avg_convergence']:.1f} episodes")
    
    return results


def main():
    """Compare different parameter combinations"""
    
    # Define parameter sets to compare
    param_sets = [
        # Baseline
        {'alpha': 0.1, 'epsilon': 0.1, 'epsilon_decay_rate': 0.995, 'decay_method': 'exponential'},
        
        # Higher learning rate
        {'alpha': 0.2, 'epsilon': 0.1, 'epsilon_decay_rate': 0.995, 'decay_method': 'exponential'},
        
        # Faster epsilon decay
        {'alpha': 0.1, 'epsilon': 0.1, 'epsilon_decay_rate': 0.99, 'decay_method': 'exponential'},
        
        # Linear decay
        {'alpha': 0.1, 'epsilon': 0.1, 'epsilon_decay_rate': 0.995, 'decay_method': 'linear'},
        
        # Higher exploration
        {'alpha': 0.1, 'epsilon': 0.15, 'epsilon_decay_rate': 0.99, 'decay_method': 'exponential'},
        
        # Aggressive learning
        {'alpha': 0.3, 'epsilon': 0.1, 'epsilon_decay_rate': 0.98, 'decay_method': 'linear'},
    ]
    
    results = compare_parameters(param_sets, num_runs=3, max_episodes=8000)
    return results


if __name__ == "__main__":
    results = main()
