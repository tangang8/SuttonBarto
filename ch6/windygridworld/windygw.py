from typing import Optional, Tuple, List
import numpy as np 
import matplotlib.pyplot as plt
import os 

class WindyGridworld: 
    def __init__(
        self,
        nrows: Optional[int] = 7,
        ncols: Optional[int] = 10,
        initial_state: Optional[Tuple[int, int]] = (3, 0),
        terminal_state: Optional[Tuple[int, int]] = (3, 7),
        wind: List[int] = [0, 0, 0, -1, -1, -1, -2, -2, -1, 0],
        num_wind_states: int = 1) -> None:
    
        self.initial_state = initial_state
        self.terminal_state = terminal_state
        self.intermediate_reward = -1
        self.wind = wind 
        self.num_wind_states = num_wind_states 

        assert self.num_wind_states % 2 == 1, "num_wind_states must be odd for symmetric wind variation"

        # (0,0) is top left corner of grid 
        self.observation_space = [(r, c) for c in range(ncols) for r in range(nrows)]
        self.action_space = list(range(4)) # clockwise 
        self.actions_to_increment = {
            0: (-1, 0), 
            1: (0, 1), 
            2: (1, 0), 
            3: (0, -1), 
        }

        self.current_state = self.initial_state
        self.t = 0
        
    def _get_wind(self, y):
        """Get wind value for column y, with optional stochasticity"""
        base_wind = self.wind[y]
        
        if self.num_wind_states == 1:
            # Deterministic wind
            return base_wind
        else:
            # Stochastic wind: base_wind ± (num_wind_states // 2)
            wind_variation = self.num_wind_states // 2
            possible_winds = np.arange(base_wind - wind_variation, 
                                     base_wind + wind_variation + 1)
            return np.random.choice(possible_winds)

    
    def step(self, action):
        x, y = self.current_state 
        xchange, ychange = self.actions_to_increment[action]
        newx = x + xchange
        newy = y + ychange

        if (newx, newy) not in self.observation_space:
            newx, newy = self.current_state

        xwind = newx + self._get_wind(y)  # Use original y position for wind

        self.current_state = (xwind, newy) if (xwind, newy) in self.observation_space else (newx, newy)

        terminated = True if self.current_state == self.terminal_state else False 
        self.t += 1 
        return self.current_state, self.intermediate_reward, terminated, {} 


    def reset(self): 
        self.current_state = self.initial_state
        self.t = 0 
        return self.current_state, {}
    
    def render(self, mode='human'):
        """
        Render the windy gridworld environment
        
        Legend:
        S = Start position
        G = Goal position  
        A = Agent current position
        . = Empty cell
        Numbers below grid = Wind strength (negative = upward wind)
        """
        nrows = max(r for r, c in self.observation_space) + 1
        ncols = max(c for r, c in self.observation_space) + 1
        
        # Create grid representation
        grid = [['.' for _ in range(ncols)] for _ in range(nrows)]
        
        # Mark start position
        start_r, start_c = self.initial_state
        grid[start_r][start_c] = 'S'
        
        # Mark goal position
        goal_r, goal_c = self.terminal_state
        grid[goal_r][goal_c] = 'G'
        
        # Mark agent current position (overwrites S if at start, G if at goal)
        agent_r, agent_c = self.current_state
        if self.current_state == self.initial_state:
            grid[agent_r][agent_c] = 'S'  # Agent at start
        elif self.current_state == self.terminal_state:
            grid[agent_r][agent_c] = 'G'  # Agent at goal
        else:
            grid[agent_r][agent_c] = 'A'  # Agent elsewhere
        
        # Print column numbers header
        print("   " + " ".join(f"{c:2d}" for c in range(ncols)))
        print("   " + "---" * ncols)
        
        # Print grid with row numbers
        for r in range(nrows):
            row_str = f"{r:2d}|"
            for c in range(ncols):
                row_str += f" {grid[r][c]} "
            print(row_str)
        
        # Print wind indicators
        print("   " + "---" * ncols)
        wind_str = "W: "
        for c in range(min(ncols, len(self.wind))):
            wind_val = self.wind[c]
            if wind_val == 0:
                wind_str += " . "
            else:
                wind_str += f"{wind_val:2d} "
        print(wind_str)
        
        # Print additional info
        print(f"\nAgent: {self.current_state}, Goal: {self.terminal_state}, Steps: {self.t}")
        print(f"Wind: {self.wind}")
        print("Legend: S=Start, G=Goal, A=Agent, .=Empty, W=Wind (negative=upward)")
        print()
    
    def render_trajectory(self, trajectory, actions=None):
        """
        Render the complete trajectory showing the path taken by the agent
        
        Legend:
        S = Start position
        G = Goal position  
        A = Agent final position
        1,2,3... = Step numbers in trajectory
        . = Empty cell
        """
        nrows = max(r for r, c in self.observation_space) + 1
        ncols = max(c for r, c in self.observation_space) + 1
        
        # Create grid representation
        grid = [['.' for _ in range(ncols)] for _ in range(nrows)]
        
        # Mark trajectory with step numbers
        for step, (r, c) in enumerate(trajectory):
            if step == 0:
                grid[r][c] = 'S'  # Start
            elif step == len(trajectory) - 1:
                if (r, c) == self.terminal_state:
                    grid[r][c] = 'G'  # Goal reached
                else:
                    grid[r][c] = 'A'  # Agent final position
            else:
                # Use step number, but handle overflow for long episodes
                if step <= 9:
                    grid[r][c] = str(step)
                else:
                    grid[r][c] = '*'  # Too many steps to number
        
        # Print column numbers header
        print("   " + " ".join(f"{c:2d}" for c in range(ncols)))
        print("   " + "---" * ncols)
        
        # Print grid with row numbers
        for r in range(nrows):
            row_str = f"{r:2d}|"
            for c in range(ncols):
                row_str += f" {grid[r][c]} "
            print(row_str)
        
        # Print wind indicators
        print("   " + "---" * ncols)
        wind_str = "W: "
        for c in range(min(ncols, len(self.wind))):
            wind_val = self.wind[c]
            if wind_val == 0:
                wind_str += " . "
            else:
                wind_str += f"{wind_val:2d} "
        print(wind_str)
        
        # Print trajectory info
        print(f"\nTrajectory: {len(trajectory)} steps")
        
        # Print path with actions if provided
        if actions:
            path_parts = [str(trajectory[0])]
            for i, action in enumerate(actions):
                increment = self.actions_to_increment[action]
                path_parts.append(f"--{increment}-->{trajectory[i+1]}")
            print(f"Path: {' '.join(path_parts)}")
        else:
            print(f"Path: {' -> '.join(str(pos) for pos in trajectory)}")
        
        print(f"Start: {trajectory[0]}, End: {trajectory[-1]}")
        print("Legend: S=Start, G=Goal, 1-9=Step numbers, *=Step>9, .=Empty")
        print() 
    
class WindyGridworldSARSAAgent: 
    def __init__(
        self,
        env: WindyGridworld,  
        epsilon: float = 0.1, 
        alpha: float = 0.1,
        optimistic_init: float = 0, 
        num_episodes = 1000,
        epsilon_decay_rate: float = 0.995,
        min_epsilon: float = 0.01,
        decay_method: str = 'exponential',
    ) -> None: 
        
        self.env = env 
        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.alpha = alpha
        self.num_episodes = num_episodes
        self.current_episode = 0
        
        # Epsilon decay parameters
        self.epsilon_decay_rate = epsilon_decay_rate
        self.min_epsilon = min_epsilon
        self.decay_method = decay_method 

        self.q = {} 
        for s in self.env.observation_space:
            self.q[s] = {}  
            for a in self.env.action_space:
                if s == self.env.terminal_state: 
                    self.q[s][a] = 0 
                else: 
                    self.q[s][a] = optimistic_init

        self.pi = {}

    def get_action(self, s):
        if np.random.random() < self.epsilon: 
            action = np.random.choice(self.env.action_space)
        else: 
            action = max(self.q[s], key=self.q[s].get)
        return action
    
    def update(self, state, action, reward, terminated, next_state, next_action):
        self.q[state][action] += self.alpha * (reward + (not terminated) * self.q[next_state][next_action] - self.q[state][action])
    
    def decay_epsilon(self):
        """
        Decay epsilon based on the specified method
        """
        if self.decay_method == 'exponential':
            self.epsilon = max(self.min_epsilon, 
                             self.initial_epsilon * (self.epsilon_decay_rate ** self.current_episode))
        
        elif self.decay_method == 'linear':
            decay_episodes = self.num_episodes * 0.8  # Decay over 80% of episodes
            if self.current_episode < decay_episodes:
                progress = self.current_episode / decay_episodes
                self.epsilon = self.initial_epsilon - (self.initial_epsilon - self.min_epsilon) * progress
            else:
                self.epsilon = self.min_epsilon
        
        elif self.decay_method == 'step':
            # Halve epsilon every 10% of episodes
            step_size = max(1, self.num_episodes // 10)
            if self.current_episode % step_size == 0 and self.current_episode > 0:
                self.epsilon = max(self.min_epsilon, self.epsilon * 0.5)
        
        elif self.decay_method == 'inverse':
            self.epsilon = self.initial_epsilon / (1 + self.epsilon_decay_rate * self.current_episode)
            self.epsilon = max(self.min_epsilon, self.epsilon)
        
        elif self.decay_method == 'none':
            pass  # No decay
        
        else:
            raise ValueError(f"Unknown decay method: {self.decay_method}")
    
    def sarsa(self, track_performance=False):
        """Train with SARSA, optionally tracking detailed performance"""
        performance_data = {'episodes': [], 'success': [], 'steps': [], 'epsilon': []} if track_performance else None
        
        while self.current_episode < self.num_episodes: 
            state, info = self.env.reset() 
            action = self.get_action(s=state)
            terminated = False 
            
            while not terminated: 
                next_state, reward, terminated, info = self.env.step(action=action)
                next_action = self.get_action(s=next_state)
                self.update(state=state, action=action, reward=reward, terminated=terminated, 
                            next_state=next_state, next_action=next_action)
                state = next_state
                action = next_action
            
            # Track performance if requested
            if track_performance:
                performance_data['episodes'].append(self.current_episode)
                performance_data['success'].append(1 if terminated else 0)
                performance_data['steps'].append(self.env.t)
                performance_data['epsilon'].append(self.epsilon)
            
            self.current_episode += 1
            self.decay_epsilon()
            
            # Progress updates
            if self.current_episode % 500 == 0:
                if track_performance and len(performance_data['success']) >= 100:
                    recent_success = np.mean(performance_data['success'][-100:])
                    print(f"Episode {self.current_episode}: Success rate {recent_success:.1%}, ε={self.epsilon:.3f}")
                else:
                    print(f"Episode {self.current_episode}: ε={self.epsilon:.3f}")
        
        return performance_data
    
    def get_optimal_policy(self): 
        """Extract greedy policy from Q-values"""
        self.pi = {s: max(self.q[s], key=self.q[s].get) 
                   for s in self.env.observation_space if s != self.env.terminal_state}
        return self.pi 
    
    def demonstrate_final_policy(self):
        """Show the final learned policy in action"""
        print(f"\n{'='*50}")
        print("🎯 FINAL LEARNED POLICY")
        print(f"{'='*50}")
        
        original_epsilon = self.epsilon
        self.epsilon = 0  # Use purely greedy policy
        
        state, info = self.env.reset()
        trajectory = [state]
        actions = []
        steps = 0
        
        print(f"Starting from: {state}")
        print(f"Goal: {self.env.terminal_state}")
        
        while steps < 200:
            action = self.get_action(state)
            actions.append(action)
            state, reward, terminated, info = self.env.step(action)
            trajectory.append(state)
            steps += 1
            
            if terminated:
                print(f"🎉 Goal reached in {steps} steps!")
                break
        else:
            print(f"⚠️ Stopped after {steps} steps (goal not reached)")
        
        self.epsilon = original_epsilon
        
        # Show the trajectory with actions
        print(f"\nTrajectory ({len(trajectory)} states):")
        self.env.render_trajectory(trajectory, actions)
        
        return trajectory, actions
    
    def plot_training(self, performance_data, save_dir="plots"):
        """Simple training progress plots"""
        if not performance_data:
            print("No performance data to plot!")
            return
            
        # Create plots directory
        os.makedirs(save_dir, exist_ok=True)
        
        episodes = performance_data['episodes']
        steps = performance_data['steps']
        epsilon = performance_data['epsilon']
        
        # Calculate cumulative steps
        cumulative_steps = np.cumsum(steps)
        
        # Moving average for smoothing
        window = 50
        steps_smooth = [np.mean(steps[max(0, i-window):i+1]) for i in range(len(steps))]
        
        # Create plots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('SARSA Training Progress', fontsize=14)
        
        # Cumulative steps
        ax1.plot(episodes, cumulative_steps, 'purple', linewidth=2)
        ax1.set_title('Total Episode Steps')
        ax1.set_ylabel('Cumulative Steps')
        ax1.grid(True, alpha=0.3)
        
        # Episode length
        ax2.plot(episodes, steps, 'lightcoral', alpha=0.3, label='Raw')
        ax2.plot(episodes, steps_smooth, 'red', linewidth=2, label=f'{window}-episode avg')
        ax2.set_title('Episode Length')
        ax2.set_ylabel('Steps')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Epsilon decay
        ax3.plot(episodes, epsilon, 'green', linewidth=2)
        ax3.set_title('Epsilon Decay')
        ax3.set_ylabel('Epsilon')
        ax3.set_xlabel('Episode')
        ax3.grid(True, alpha=0.3)
        
        # Learning efficiency (steps per episode over time)
        ax4.plot(episodes, steps_smooth, 'blue', linewidth=2, label='Avg Steps')
        ax4.set_title('Learning Efficiency')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Average Steps per Episode')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.invert_yaxis()  # Lower steps = better
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_dir, 'training_progress.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Training progress saved to: {plot_path}")
        plt.close()
    
def main(): 
    env = WindyGridworld()
    agent = WindyGridworldSARSAAgent(env=env, num_episodes=2000, epsilon_decay_rate=0.995)

    print("🚀 Training SARSA agent...")
    performance_data = agent.sarsa(track_performance=True)
    
    print("\n📊 Plotting training progress...")
    agent.plot_training(performance_data)
    
    print("\n🎯 Demonstrating final learned policy...")
    agent.demonstrate_final_policy()


if __name__ == "__main__":
    main()
