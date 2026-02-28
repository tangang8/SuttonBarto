import numpy as np
import matplotlib.pyplot as plt
from windykingsgw import WindyKingsGridworld
from windygw import WindyGridworldSARSAAgent

def analyze_convergence_metrics(performance_data, steps_threshold=20, window=100):
    """
    Analyze convergence metrics from training data
    
    Args:
        performance_data: Data from agent.sarsa(track_performance=True)
        steps_threshold: Average steps threshold for convergence (lower = better)
        window: Window size for rolling average
        
    Returns:
        dict: Convergence metrics
    """
    episodes = performance_data['episodes']
    steps = performance_data['steps']
    
    # Calculate rolling average steps
    rolling_steps = []
    for i in range(len(steps)):
        start_idx = max(0, i - window + 1)
        rolling_steps.append(np.mean(steps[start_idx:i+1]))
    
    # Find convergence episode (when average steps drops below threshold)
    convergence_episode = None
    for i in range(window, len(rolling_steps)):
        if rolling_steps[i] <= steps_threshold:
            convergence_episode = episodes[i]
            break
    
    # Calculate other metrics
    final_avg_steps = np.mean(steps[-100:]) if len(steps) >= 100 else np.mean(steps)
    min_avg_steps = min(rolling_steps)
    
    # Learning efficiency (total steps to convergence)
    if convergence_episode:
        convergence_idx = episodes.index(convergence_episode)
        total_steps_to_convergence = np.sum(steps[:convergence_idx+1])
    else:
        total_steps_to_convergence = np.sum(steps)
    
    # Stability (std of final 20% of episodes)
    final_20_percent = int(0.8 * len(steps))
    steps_stability = np.std(steps[final_20_percent:])
    
    metrics = {
        'convergence_episode': convergence_episode,
        'final_avg_steps': final_avg_steps,
        'min_avg_steps': min_avg_steps,
        'total_steps_to_convergence': total_steps_to_convergence,
        'steps_stability': steps_stability,
        'steps_threshold': steps_threshold,
        'rolling_steps': rolling_steps
    }
    
    return metrics

def plot_convergence_analysis(performance_data, metrics, save_path="plots/convergence_analysis.png"):
    """Plot detailed convergence analysis"""
    
    episodes = performance_data['episodes']
    steps = performance_data['steps']
    rolling_steps = metrics['rolling_steps']
    
    # Create analysis plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Learning Convergence Analysis', fontsize=16)
    
    # Plot 1: Episode length with convergence threshold
    ax1.plot(episodes, steps, 'lightcoral', alpha=0.3, label='Raw')
    ax1.plot(episodes, rolling_steps, 'red', linewidth=2, label='100-episode avg')
    ax1.axhline(y=metrics['steps_threshold'], color='green', linestyle='--', 
                label=f'Convergence threshold ({metrics["steps_threshold"]} steps)')
    
    if metrics['convergence_episode']:
        ax1.axvline(x=metrics['convergence_episode'], color='green', linestyle='--', 
                   label=f'Convergence (ep {metrics["convergence_episode"]})')
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Steps per Episode')
    ax1.set_title('Learning Efficiency Convergence')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Cumulative learning effort
    cumulative_steps = np.cumsum(steps)
    ax2.plot(episodes, cumulative_steps, 'purple', linewidth=2)
    if metrics['convergence_episode']:
        conv_idx = episodes.index(metrics['convergence_episode'])
        ax2.axvline(x=metrics['convergence_episode'], color='green', linestyle='--')
        ax2.plot(metrics['convergence_episode'], cumulative_steps[conv_idx], 
                'go', markersize=8, label=f'Total steps: {metrics["total_steps_to_convergence"]:,}')
        ax2.legend()
    
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Cumulative Steps')
    ax2.set_title('Total Learning Effort')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Learning progress histogram
    ax3.hist(steps, bins=50, alpha=0.7, color='orange', edgecolor='black')
    ax3.axvline(x=metrics['final_avg_steps'], color='red', linestyle='--', 
               label=f'Final avg: {metrics["final_avg_steps"]:.1f}')
    ax3.axvline(x=metrics['min_avg_steps'], color='green', linestyle='--', 
               label=f'Best avg: {metrics["min_avg_steps"]:.1f}')
    ax3.set_xlabel('Steps per Episode')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Episode Length Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Stability analysis (final 20% of training)
    final_20_percent = int(0.8 * len(episodes))
    final_episodes = episodes[final_20_percent:]
    final_steps = steps[final_20_percent:]
    final_rolling_steps = rolling_steps[final_20_percent:]
    
    ax4.plot(final_episodes, final_steps, 'lightcoral', alpha=0.5, label='Raw steps')
    ax4.plot(final_episodes, final_rolling_steps, 'red', linewidth=2, label='Rolling avg')
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Steps per Episode')
    ax4.set_title(f'Stability (Final 20% - σ={metrics["steps_stability"]:.2f})')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📊 Convergence analysis saved to: {save_path}")
    plt.show()

def print_convergence_summary(metrics):
    """Print a summary of convergence metrics"""
    print("\n" + "="*50)
    print("🎯 CONVERGENCE ANALYSIS SUMMARY")
    print("="*50)
    
    if metrics['convergence_episode']:
        print(f"✅ Converged at episode: {metrics['convergence_episode']}")
        print(f"📊 Total steps to convergence: {metrics['total_steps_to_convergence']:,}")
    else:
        print(f"❌ Did not converge to {metrics['steps_threshold']} avg steps")
    
    print(f"⚡ Final avg steps per episode: {metrics['final_avg_steps']:.1f}")
    print(f"🏆 Best avg steps achieved: {metrics['min_avg_steps']:.1f}")
    print(f"📈 Steps stability (σ): {metrics['steps_stability']:.2f}")
    
    # Performance rating based on final performance
    final_steps = metrics['final_avg_steps']
    if final_steps <= 15:
        rating = "🚀 EXCELLENT"
    elif final_steps <= 20:
        rating = "✅ GOOD"
    elif final_steps <= 30:
        rating = "⚠️  ACCEPTABLE"
    else:
        rating = "❌ POOR"
    
    print(f"💯 Performance rating: {rating}")
    
    # Convergence speed rating
    if metrics['convergence_episode']:
        if metrics['convergence_episode'] < 2000:
            speed_rating = "🚀 FAST"
        elif metrics['convergence_episode'] < 5000:
            speed_rating = "✅ MODERATE"
        elif metrics['convergence_episode'] < 10000:
            speed_rating = "⚠️  SLOW"
        else:
            speed_rating = "❌ VERY SLOW"
        print(f"🏃 Convergence speed: {speed_rating}")
    
    print("="*50)

def quick_single_run_analysis():
    """Quick analysis of a single training run"""
    print("🚀 Running single training session for analysis...")
    
    env = WindyKingsGridworld(num_wind_states=3)
    agent = WindyGridworldSARSAAgent(
        env=env, 
        num_episodes=10000, 
        epsilon_decay_rate=0.99,
        alpha=0.1,
        epsilon=0.1
    )
    
    performance_data = agent.sarsa(track_performance=True)
    
    # Analyze convergence
    metrics = analyze_convergence_metrics(performance_data, steps_threshold=20)
    
    # Print summary
    print_convergence_summary(metrics)
    
    # Plot analysis
    plot_convergence_analysis(performance_data, metrics)
    
    return performance_data, metrics

if __name__ == "__main__":
    performance_data, metrics = quick_single_run_analysis()
