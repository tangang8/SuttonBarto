import numpy as np
from typing import Tuple, Optional
from tqdm import tqdm 

class Maze:
    """
    A 6x9 maze environment following OpenAI Gym style.
    
    Grid layout:
    - 6 rows × 9 columns
    - Start: bottom row (row 5), 4th column (col 3) 
    - Goal: top row (row 0), last column (col 8)
    - Obstacle: third row from bottom (row 3) is impassable except first column (col 0)
    """
    
    # Cell types
    EMPTY = 0
    WALL = 1
    START = 2
    GOAL = 3
    AGENT = 4
    
    # Actions
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    
    def __init__(self) -> None:
        self.rows = 6
        self.cols = 9
        
        # Initialize grid
        self.grid = np.zeros((self.rows, self.cols), dtype=int)
        
        # Set up the maze layout
        self._setup_maze()
        
        # Agent position
        self.agent_pos = None
        self.start_pos = (5, 3)  # Bottom row, 4th column (0-indexed)
        self.goal_pos = (0, 8)   # Top row, last column
        
        # Action space
        self.action_space = [self.UP, self.DOWN, self.LEFT, self.RIGHT]
        self.n_actions = len(self.action_space)
        self.observation_space = [(r,c) for r in range(self.rows) for c in range(self.cols) if (self.grid[r,c] != self.WALL)]
        
    def _setup_maze(self) -> None:
        """Set up the maze layout with walls and special cells."""
        # Mark impassable row (third from bottom = row 3)
        # All cells in row 3 are walls except first column (col 0)
        self.grid[3, 1:] = self.WALL
        
        # Mark start and goal positions
        self.grid[5, 3] = self.START  # Start position
        self.grid[0, 8] = self.GOAL   # Goal position
        
    def reset(self) -> Tuple[int, int]:
        """Reset the environment to the initial state."""
        self.agent_pos = self.start_pos
        return self.agent_pos
    
    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, dict]:
        """
        Take an action in the environment.
        
        Returns:
            observation: New agent position
            reward: Reward for the action
            done: Whether episode is finished
            info: Additional information
        """
        if self.agent_pos is None:
            raise ValueError("Environment must be reset before calling step()")
            
        # Calculate new position
        new_pos = self._get_new_position(action)
        
        # Check if move is valid
        if self._is_valid_position(new_pos):
            self.agent_pos = new_pos
            
        # Calculate reward and check if done
        reward = self._get_reward()
        done = self._is_terminal()
        return self.agent_pos, reward, done, {}
    
    def _get_new_position(self, action: int) -> Tuple[int, int]:
        """Calculate new position based on action."""
        row, col = self.agent_pos
        
        if action == self.UP:
            return (row - 1, col)
        elif action == self.DOWN:
            return (row + 1, col)
        elif action == self.LEFT:
            return (row, col - 1)
        elif action == self.RIGHT:
            return (row, col + 1)
        else:
            raise ValueError(f"Invalid action: {action}")
    
    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """Check if position is valid (within bounds and not a wall)."""
        row, col = pos
        
        # Check bounds
        if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
            return False
            
        # Check if it's a wall
        if self.grid[row, col] == self.WALL:
            return False
            
        return True
    
    def _get_reward(self) -> float:
        """Get reward for current position."""
        if self.agent_pos == self.goal_pos:
            return 1.0  # Positive reward for reaching goal
        else:
            return 0  
    
    def _is_terminal(self) -> bool:
        """Check if current state is terminal."""
        return self.agent_pos == self.goal_pos
    
    def render(self, mode: str = "human") -> Optional[str]:
        """Render the current state of the maze."""
        display_grid = self.grid.copy()
        
        # Place agent on display grid
        if self.agent_pos is not None:
            display_grid[self.agent_pos] = self.AGENT
            
        symbols = {
            self.EMPTY: '.',
            self.WALL: '#',
            self.START: 'S',
            self.GOAL: 'G',
            self.AGENT: 'A'
        }
        
        result = []
        for row in display_grid:
            row_str = ' '.join(symbols[cell] for cell in row)
            result.append(row_str)
            
        maze_str = '\n'.join(result)
        
        if mode == "human":
            print(maze_str)
        else:
            return maze_str
    
    def get_state_space_size(self) -> int:
        """Get the total number of valid states."""
        return np.sum(self.grid != self.WALL)

class MazeDynaQAgent: 
    def __init__(
        self, 
        env: Maze, 
        epsilon: float = 0.05, 
        alpha: float = 0.1, 
        gamma: float = 0.95, 
        planning_steps: int = 50, 
        num_episodes: int = 10000, 
        optimistic: float = 0, 

    ) -> None: 

        self.env = env 
        self.epsilon = epsilon
        self.alpha = alpha 
        self.gamma = gamma
        self.planning_steps = planning_steps
        self.num_episodes = num_episodes

        self.q = {}
        self.model = {}
        for s in self.env.observation_space:
            self.q[s] = {a: optimistic for a in self.env.action_space}
            self.model[s] = {a: None for a in self.env.action_space}

        self.observed_states = []
        self.seen = set() 
        self.pi = {} 
        
    def get_action(self, s): 
        if np.random.random() < self.epsilon: 
            action = np.random.choice(self.env.action_space)
        else: 
            action = max(self.q[s], key=self.q[s].get)
        return action 

    def plan(self):
        if len(self.observed_states) == 0:
            return  # No experience to plan with yet
            
        for k in range(self.planning_steps): 
            s, a = self.observed_states[np.random.choice(len(self.observed_states))]
            reward, next_state = self.model[s][a]
            # Check if this was a terminal transition
            if next_state == self.env.goal_pos:
                target = reward
            else:
                target = reward + self.gamma * max(self.q[next_state].values())
            self.q[s][a] += self.alpha * (target - self.q[s][a])

    def update(self, state, action, reward, terminated, next_state):
        if terminated:
            td = reward - self.q[state][action]
        else:
            td = reward + self.gamma * max(self.q[next_state].values()) - self.q[state][action]
        self.q[state][action] += self.alpha * td 


    def run_episode(self): 
        state = self.env.reset() 
        terminated = False 
        
        while not terminated: 
            action = self.get_action(state)
            next_state, reward, terminated, info = self.env.step(action)
            self.update(state, action, reward, terminated, next_state)
            self.model[state][action] = [reward, next_state]
            if (state, action) not in self.seen: 
                self.observed_states.append((state, action))
                self.seen.add((state, action))
            
            self.plan()
            state = next_state
    
    def compute_optimal_policy(self): 
        for s in self.env.observation_space:
            optimal_action = max(self.q[s], key=self.q[s].get)
            self.pi[s] = {a: 1 if a == optimal_action else 0 for a in self.env.action_space}

    def run_dynaq(self): 
        for episode in tqdm(range(self.num_episodes), desc="Training Episodes"):
            self.run_episode()

            # if (episode + 1) % (self.num_episodes / 10) == 0:
            #     tqdm.write(f"Episode {episode + 1}: ε = {self.epsilon:.4f}, α = {self.alpha:.4f}, ε_target = {self.epsilon_target:.4f}, σ = {self.sigma:.4f}")

        self.compute_optimal_policy() 
        self.render_policy() 

    def render_policy(self):
        """
        Render the optimal policy in a readable format.
        
        Args:
            mode: 'actions', 'arrows', or 'both' (default)
        """

        display_grid = self.env.grid.copy()
        
        arrows = {
            self.env.UP: '↑',
            self.env.DOWN: '↓',
            self.env.LEFT: '←',
            self.env.RIGHT: '→',
        }

        symbols = {
            self.env.WALL: '#',
            self.env.GOAL: 'G',
        }

        print(display_grid)
        result = []
        for r in range(self.env.rows): 
            row = [] 
            for c in range(self.env.cols): 
                s = (r, c)
                if s in self.env.observation_space: 
                    optimal_action = max(self.q[s], key=self.q[s].get)
                    row.append(arrows[optimal_action])
                else: 
                    row.append(symbols[display_grid[r, c]])
                    
            row_str = ' '.join(row)
            result.append(row_str)
            
        maze_str = '\n'.join(result)
        print(maze_str)
    
        # if mode in ['actions', 'both']:
        #     print("Action Numbers (All Optimal Actions):")
        #     for r in self.env.rows: 
        #         for c in self.env.cols: 
        #             if (r
        #     for i, row in enumerate(policy_grid):
        #         row_str = ""
        #         for j, cell in enumerate(row):
        #             if isinstance(cell, list) and len(cell) > 0:
        #                 actions_str = str(cell)
        #             else:
        #                 actions_str = "[]"  # Terminal state or no actions
        #             row_str += f"{actions_str:>8} "
        #         print(f"Row {i}: {row_str}")
            
        # if mode in ['arrows', 'both']:
        #     if mode == 'both':
        #         print()  # Add space between sections
        #     print("Arrow Visualization (All Optimal Actions):")
        #     arrow_grid = self.show_policy_arrows()
        #     for i, row in enumerate(arrow_grid):
        #         row_str = ""
        #         for j, cell in enumerate(row):
        #             row_str += f"{str(cell):>6} "
        #         print(f"Row {i}: {row_str}")
            
        # print("\nLegend: 0=→, 1=←, 2=↓, 3=↑, G=Goal, []=Terminal")         


# Example usage
if __name__ == "__main__":
    # Create and test the maze
    env = Maze()
    
    print("Initial maze layout:")
    # env.render()
    
    # print(f"\nMaze dimensions: {maze.rows}x{maze.cols}")
    # print(f"Start position: {maze.start_pos}")
    # print(f"Goal position: {maze.goal_pos}")
    # print(f"State space size: {maze.get_state_space_size()}")
    
    agent = MazeDynaQAgent(env=env, num_episodes=1000, planning_steps=50)
    agent.run_dynaq() 