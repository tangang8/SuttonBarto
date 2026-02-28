import numpy as np
import random
from collections import defaultdict

class GridWorld:

    def __init__(
            self, 
            height: int = 5,
            width: int = 5,

        ):
            self.height = height
            self.width = width
            self.end_pos = [(0, 0), (height-1, width-1)]
            self.valid_positions = []
        
            for row in range(height):
                for col in range(width):
                    pos = (row, col)

                    if pos not in self.end_pos:
                        self.valid_positions.append(pos)

            if not self.valid_positions:
                raise ValueError("No valid starting positions available!")
            
            self.observation_space = self.valid_positions + self.end_pos 

            self.current_pos = random.choice(self.valid_positions)

            self.actions = {
                0: (0, 1),  # right
                1: (0, -1), # left
                2: (1, 0),  # down 
                3: (-1, 0)  # up 
            }
            self.action_space_size = len(self.actions.keys())
            self.state_space_size = height * width 

            self.max_episode_steps = height * width * 2  # Prevent infinite episodes
            self.current_step = 0
            self.done = False

            
            self.reward = 0 

            self.goal_reward = 0     # Large positive reward for reaching goal
            self.step_penalty = -1.0      # Small penalty for each step (encourages efficiency)

            self.p = defaultdict(dict) 
            for pos in self.valid_positions: 
                self.p[pos] = {}
                for a in self.actions: 
                    new_pos = (pos[0] + self.actions[a][0], pos[1] + self.actions[a][1])
                    if new_pos not in self.observation_space: 
                        new_pos = pos 
                    is_terminal = 1 if new_pos in self.end_pos else 0 
                    self.p[pos][a] = [1, new_pos, self.step_penalty, is_terminal] 


    def reset(self):
        self.current_pos = random.choice(self.valid_positions)
        self.current_step = 0
        self.reward = 0  
        self.done = False 

        return self.current_pos

    def step(self, action: int):
        row_action, col_action = self.actions[action]
        new_pos = (self.current_pos[0] + row_action, self.current_pos[1] + col_action)
        reward = self.step_penalty 

        if new_pos in self.end_pos: 
            reward += self.goal_reward
            self.done = True 

        else: 
            if new_pos in self.valid_positions: 
                self.current_pos = new_pos 
            self.current_step += 1

            if self.current_step > self.max_episode_steps: 
                self.done = True 

        info = {
            'step': self.current_step,
            'max_steps': self.max_episode_steps
        }
        return self.current_pos, reward, self.done, info 
    
    def render(self, mode: str = 'human'):
        """
        Render the current state of the environment.
        
        Args:
            mode: Rendering mode ('human' for console output)
        """
        if mode == 'human':
            print("\n" + "="*20)
            for row in range(self.height):
                row_str = ""
                for col in range(self.width):
                    pos = (row, col)
                    if pos == self.current_pos:
                        row_str += "A "  # Agent
                    elif pos in self.end_pos:
                        row_str += "G "  # Goal
                    else:
                        row_str += ". "  # Empty
                print(row_str)
            print("="*20)
            print(f"Position: {self.current_pos}, Step: {self.current_step}")
        
        elif mode == 'array':
            # Return grid as numpy array for programmatic use
            grid = np.zeros((self.height, self.width), dtype=int)
            for pos in self.end_pos: 
                grid[pos] = 2   # Goal
            grid[self.current_pos] = 1  # Agent
            return grid
        
class GridWorldPolicyIterationAgent:

    def __init__(
        self, 
        env = GridWorld, 
        theta = 0.1, 
        gamma = 0.9

    ):
        self.env = env
        
        # Use dictionaries indexed by state tuples
        self.v = {state: 0.0 for state in self.env.observation_space}
        self.pi = {state: np.full(self.env.action_space_size, 1/self.env.action_space_size) 
                   for state in self.env.valid_positions}
        
        self.theta = theta
        self.gamma = gamma
        self.optimal = False

    def evaluate_policy(self):
        count = 0
        while True:
            delta = 0
            for s in self.env.valid_positions:
                old_v = self.v[s]
                
                # Correct policy evaluation: sum over ALL actions weighted by policy probabilities
                new_v = 0.0
                for action in range(self.env.action_space_size):
                    action_prob = self.pi[s][action]
                    if action_prob > 0:  # Only consider actions with non-zero probability
                        prob, next_s, reward, is_terminal = self.env.p[s][action]
                        new_v += action_prob * prob * (reward + self.gamma * self.v[next_s])
                
                self.v[s] = new_v
                delta = max(delta, np.abs(old_v - self.v[s]))
            
            print(f"Eval: {count}")
            self.print_value_function()  # Custom print method
            count += 1
            if delta < self.theta:
                break

    def improve_policy(self):
        policy_stable = True
        
        for s in self.env.valid_positions:
            q_sa = np.zeros(self.env.action_space_size)
            old_a = np.argmax(self.pi[s])
            
            for a in range(self.env.action_space_size):
                prob, next_s, reward, is_terminal = self.env.p[s][a]
                q_sa[a] = prob * (reward + self.gamma * self.v[next_s])
            
            new_a = np.argwhere(q_sa == q_sa.max()).flatten()
            
            new_pi_s = np.zeros(self.env.action_space_size)
            new_pi_s[new_a] = 1.0 / len(new_a)
            self.pi[s] = new_pi_s
            
            if old_a not in new_a:
                policy_stable = False
                
        if policy_stable:
            self.optimal = True

    def print_value_function(self):
        """Helper method to print value function in grid format"""
        print("Value Function:")
        for row in range(self.env.height):
            row_str = ""
            for col in range(self.env.width):
                state = (row, col)
                value = self.v.get(state, 0.0)
                row_str += f"{value:6.2f} "
            print(row_str)

    def iterate_policy(self): 
        while not self.optimal: 
            self.evaluate_policy()
            self.improve_policy() 
            self.render_policy(mode='arrows')
        


    def show_optimal_policy(self):
        """Show all optimal actions for each state (for ties)."""
        grid = np.empty((self.env.height, self.env.width), dtype=object)
        
        for row in range(self.env.height): 
            for col in range(self.env.width): 
                if (row, col) in self.env.end_pos:
                    grid[row, col] = []  # Empty list for terminal states
                else:
                    # Get all actions with maximum probability
                    max_prob = self.pi[(row, col)].max()  # Fixed: use tuple indexing
                    optimal_actions = np.where(self.pi[(row, col)] == max_prob)[0]
                    grid[row, col] = optimal_actions.tolist()
        return grid
    
    def _show_policy_probabilities(self):
        """Show the full probability distribution for each state."""
        return self.pi.copy()
    
    def show_policy_arrows(self):
        """Show policy as directional arrows for visualization (shows all optimal actions)."""
        action_symbols = {0: '→', 1: '←', 2: '↓', 3: '↑'}  # right, left, down, up
        grid = np.full((self.env.height, self.env.width), 'T', dtype=object)  # 'T' for terminal
        
        for row in range(self.env.height): 
            for col in range(self.env.width): 
                if (row, col) in self.env.end_pos:
                    grid[row, col] = 'G'  # Goal marker
                else:
                    # Get all optimal actions and show all of them
                    max_prob = self.pi[(row, col)].max()  # Fixed: use tuple indexing
                    optimal_actions = np.where(self.pi[(row, col)] == max_prob)[0]
                    
                    # Create string with all optimal action arrows
                    arrows = ''.join([action_symbols[action] for action in optimal_actions])
                    grid[row, col] = arrows
        return grid
    
    def render_policy(self, mode='both'):
        """
        Render the optimal policy in a readable format.
        
        Args:
            mode: 'actions', 'arrows', or 'both' (default)
        """
        if mode in ['actions', 'both']:
            print("Action Numbers (All Optimal Actions):")
            policy_grid = self.show_optimal_policy()
            for i, row in enumerate(policy_grid):
                row_str = ""
                for j, cell in enumerate(row):
                    if isinstance(cell, list) and len(cell) > 0:
                        actions_str = str(cell)
                    else:
                        actions_str = "[]"  # Terminal state or no actions
                    row_str += f"{actions_str:>8} "
                print(f"Row {i}: {row_str}")
            
        if mode in ['arrows', 'both']:
            if mode == 'both':
                print()  # Add space between sections
            print("Arrow Visualization (All Optimal Actions):")
            arrow_grid = self.show_policy_arrows()
            for i, row in enumerate(arrow_grid):
                row_str = ""
                for j, cell in enumerate(row):
                    row_str += f"{str(cell):>6} "
                print(f"Row {i}: {row_str}")
            
        print("\nLegend: 0=→, 1=←, 2=↓, 3=↑, G=Goal, []=Terminal")         


def main():
    """
    Demonstration of the GridWorld environment.
    """
    print("GridWorld RL Environment Demo")
    print("============================")
    
    # Create environment with obstacles

    env = GridWorld(height=4, width=4)
    print(env.p)
    
    print("Environment created!")

    agent = GridWorldPolicyIterationAgent(env=env)
    agent.iterate_policy()

    print("Value Function:")
    print(agent.v)
    
    print("\nOptimal Policy:")
    agent.render_policy() 
    



    
    # episode_reward = 0
    # step = 0
    
    # while not env.done and step < 10:  # Limit demo to 10 steps
    #     action = env.sample_action()
    #     action_name = env.get_action_meanings()[action]
        
    #     next_state, reward, done, info = env.step(action)
    #     episode_reward += reward
        
    #     print(f"\nStep {step + 1}: Action = {action_name}")
    #     print(f"Reward: {reward:.1f}, Total Reward: {episode_reward:.1f}")
    #     env.render()
        
    #     if done:
    #         if env.current_pos == env.goal_pos:
    #             print("🎉 Goal reached!")
    #         else:
    #             print("Episode ended.")
    #         break
        
    #     step += 1
    
    # print(f"\nFinal episode reward: {episode_reward:.1f}")


if __name__ == "__main__":
    main()