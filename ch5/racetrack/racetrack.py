import numpy as np
import pygame
from tqdm import tqdm 

STARTING = 0.8
FINISHING = 0.4

class RaceTrack: 

    def __init__(
        self, 
        map_str: str = 'a',    
        max_velocity: int = 5,
        max_episode_length: int = 50, 
        noise_probability: float = 0, 

    ) -> None: 
        
        assert map_str == 'a' or map_str == 'b', "map_str must be 'a' or 'b'"
        self.map = np.load(f'maps/track_{map_str}.npy')
        self.max_velocity = max_velocity
        self.max_episode_length = max_episode_length
        self.noise_probability = noise_probability

        self.intermediate_reward = -1
        self.penalty = -5 
        self.terminal_reward = 0 
    
        self.starting_positions = list(zip(*np.where(self.map == STARTING)))
        self.terminal_positions = set(zip(*np.where(self.map == FINISHING)))
        self.out_of_bounds = set(zip(*np.where(self.map == 0)))
        
        # Define actions: 9 acceleration combinations (-1, 0, +1 for each axis)
        self.accelerations = [(a_x, a_y) 
                       for a_x in [-1, 0, 1] 
                       for a_y in [-1, 0, 1]]
        

        self.nS = (*self.map.shape, self.max_velocity, self.max_velocity)
        self.nA = len(self.accelerations)

        self.actions_to_accelerations = {i: self.accelerations[i] for i in range(self.nA)}

        self.state_space = list(zip(*np.where(self.map != 0)))
        
        # Create velocity space: all combinations of (x_vel, y_vel)
        # x_vel: -max_velocity+1 to 0 (upward movement, based on your step function)
        # y_vel: 0 to max_velocity-1 (rightward movement, based on your step function)
        self.velocity_space = [(x_vel, y_vel) 
                              for x_vel in range(-self.max_velocity+1, 1)
                              for y_vel in range(0, self.max_velocity)]
        
        # Create observation space: all combinations of (x, y, x_vel, y_vel)
        self.observation_space = [(x, y, x_vel, y_vel)
                                 for (x, y) in self.state_space
                                 for (x_vel, y_vel) in self.velocity_space]
        
        # Create action space
        self.action_space = list(range(self.nA))
        
        # Precompute valid actions for each velocity state
        self.valid_actions = self._build_valid_actions_lookup()
        # # Gym-style interface
        # self.action_space = self._create_action_space()
        # self.observation_space = self._create_observation_space()
        
        # Initialize state
        self.state = None
        self.velocity = None 

        self.reset()

        # Initialize parameters for pygame
        self.size = 25
        self.window_size = self.map.shape
        # Pygame's coordinate if the transpose of that of numpy
        self.window_size = (self.window_size[1] * self.size, self.window_size[0] * self.size)
        self.window = None # window for pygame rendering
        self.clock = None # clock for pygame ticks
        self.truncated = False

        self.metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 20}

    def _build_valid_actions_lookup(self):
        """
        Precompute valid actions for each velocity state.
        Returns a dictionary: {(x_vel, y_vel): [valid_action_indices]}
        """
        valid_actions = {}
        
        for x_vel, y_vel in self.velocity_space:
            valid_for_this_velocity = []
            
            for action_idx, (x_accel, y_accel) in self.actions_to_accelerations.items():
                # Calculate new velocity after applying acceleration
                new_x_vel = x_vel + x_accel
                new_y_vel = y_vel + y_accel
                
                # Check if action results in valid velocity (direct bounds checking)
                if not (new_x_vel <= -self.max_velocity or new_x_vel > 0 or 
                        new_y_vel < 0 or new_y_vel >= self.max_velocity or 
                        (new_x_vel == 0 and new_y_vel == 0)):
                    valid_for_this_velocity.append(action_idx)
            
            valid_actions[(x_vel, y_vel)] = valid_for_this_velocity
        
        return valid_actions
    
    def get_valid_actions(self, state=None):
        """
        Get valid actions for the current state or a given state.
        
        Args:
            state: Optional tuple (x, y, x_vel, y_vel). If None, uses current state.
            
        Returns:
            List of valid action indices
            
        Raises:
            ValueError: If the velocity state is not in the valid velocity space
        """
        if state is None:
            x_vel, y_vel = self.velocity
        else:
            x, y, x_vel, y_vel = state
            
        if (x_vel, y_vel) not in self.valid_actions:
            raise ValueError(f"Invalid velocity state: {(x_vel, y_vel)}. Must be in velocity space.")
            
        return self.valid_actions[(x_vel, y_vel)]

    def _check_pos_out_of_bounds(self, pos): 
        x, y = pos 

        if pos in self.out_of_bounds: 
            return True 
        elif x < 0 or x >= self.nS[0] or y < 0 or y >= self.nS[1]: 
            return True 
        else: 
            return False 

    def _check_path_out_of_bounds(self, next_pos): 
        new_x, new_y = next_pos
        x, y = self.state
        
        for row in range(x-1, new_x-1, -1): 
            if self._check_pos_out_of_bounds(pos=(row, y)):
                return True 
        for col in range(y+1, new_y+1, 1): 
            if self._check_pos_out_of_bounds(pos=(new_x, col)):
                return True 
            
        return False

    def _check_terminal(self, next_pos): 
        new_x, new_y = next_pos
        x, y = self.state

        for row in range(x-1, new_x-1, -1): 
            if self._check_pos_out_of_bounds(pos=(row, y)):
                return False
            elif (row, y) in self.terminal_positions: 
                return True 
        for col in range(y+1, new_y+1, 1): 
            if self._check_pos_out_of_bounds(pos=(new_x, col)):
                return False 
            elif (new_x, col) in self.terminal_positions: 
                return True 
            
        return False
    
    def _get_obs(self): 
        return (*self.state, *self.velocity)
    
    def _get_info(self): 
        return {} 
    
    def _get_random_start(self):
        """Get a random starting position"""
        idx = np.random.randint(len(self.starting_positions))
        return self.starting_positions[idx]
    
    def _reset_position_only(self):
        """Reset position and velocity but keep episode timer"""
        x, y = self._get_random_start()
        self.state = (x, y)
        self.velocity = (0, 0)
        return self._get_obs(), self._get_info()
    
    def reset(self, seed=None):
        """Reset environment to initial state"""
        if seed is not None:
            np.random.seed(seed)
        # Randomly select one starting position
        self.t = 0 
        x, y = self._get_random_start()

        self.state = (x, y)
        self.velocity = (0, 0)
        
        return self._get_obs(), self._get_info()   # observation, info
    
    def step(self, action):
        """Take action and return (observation, reward, terminated, truncated, info)"""
        if not isinstance(action, (int, np.integer)) or action < 0 or action >= self.nA:
            raise ValueError(f"Invalid action: {action}. Must be integer 0-{self.nA-1}")
        
        # Convert action index to acceleration tuple
        x_accel, y_accel = self.actions_to_accelerations[action]
        
        # Get current state
        x, y = self.state 
        x_vel, y_vel = self.velocity
        
        # Update velocity 
        new_x_vel = np.clip(x_vel + x_accel, -self.max_velocity + 1, 0)
        new_y_vel = np.clip(y_vel + y_accel, 0, self.max_velocity - 1)

        # Update position
        new_x = x + new_x_vel
        new_y = y + new_y_vel

        next_pos = (new_x, new_y)
        next_speed = (new_x_vel, new_y_vel)

        # Always increment time step
        self.t += 1
        
        # Check truncation first (applies to all cases)
        truncated = self.t >= self.max_episode_length
        
        if self._check_terminal(next_pos=next_pos): 
            self.state = next_pos  # Update position before reset
            self.velocity = next_speed
            return self._get_obs(), self.terminal_reward, True, truncated, self._get_info()
        elif self._check_path_out_of_bounds(next_pos=next_pos): 
            obs, info = self._reset_position_only() 
            return obs, self.penalty, False, truncated, info 
        else: 
            self.state = next_pos 
            self.velocity = next_speed
            return self._get_obs(), self.intermediate_reward, False, truncated, self._get_info()
    
    def generate_example_episode(self, render_mode='human', delay=0.1): 
        """Generate and render a sample episode"""
        import time
        
        obs, info = self.reset() 
        print(f"Starting episode at position: {self.state}")
        
        if render_mode:
            self.render(render_mode)
            time.sleep(delay)

        while self.t <= self.max_episode_length: 
            action = np.random.randint(self.nA)
            acceleration = self.actions_to_accelerations[action]
            
            obs, reward, terminated, truncated, info = self.step(action=action)
            
            status = ""
            if terminated:
                status = " [GOAL REACHED!]"
            elif reward == self.intermediate_reward and self.velocity == (0, 0):
                status = " [HIT WALL - RESET]"
            
            print(f"Step {self.t}: Action={action} {acceleration}, Position={self.state}, Velocity={self.velocity}, Reward={reward}{status}")
            
            if render_mode:
                self.render(render_mode)
                time.sleep(delay)

            if terminated: 
                print("Episode terminated (reached goal or hit wall)!")
                break
            elif truncated:
                print("Episode truncated (max steps reached)!")
                break
                
        print(f"Episode finished after {self.t} steps")
        return self.t


    # visualize race map
    def render(self, mode):

        if self.window is None:
            pygame.init()
            pygame.display.set_caption('Race Track')
            if mode == 'human':
                self.window = pygame.display.set_mode(self.window_size)

        if self.clock is None:
            self.clock = pygame.time.Clock()

        rows, cols = self.map.shape
        self.window.fill((255, 255, 255))
        
        # Draw the map
        for row in range(rows):
            for col in range(cols):
                cell_val = self.map[row, col]
                # Draw finishing cells
                if cell_val == FINISHING:
                    fill = (235, 52, 52)
                    pygame.draw.rect(self.window, fill, (col * self.size, row * self.size, self.size, self.size), 0)
                # Draw starting cells
                elif cell_val == STARTING:
                    fill = (61, 227, 144)            
                    pygame.draw.rect(self.window, fill, (col * self.size, row * self.size, self.size, self.size), 0)

                color =(120, 120, 120)
                # Draw gravels
                if cell_val == 0:
                    color = (255, 255, 255)
                # Draw race track
                elif cell_val == 1:
                    color = (160, 160, 160)
                
                pygame.draw.rect(self.window, color, (col * self.size, row * self.size, self.size, self.size), 1)
        
        # Draw the car
        pygame.draw.rect(self.window, (86, 61, 227), (self.state[1] * self.size, self.state[0] * self.size, self.size, self.size), 0)

        if mode == "human":
            pygame.display.update()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.window = None
                    pygame.quit()
                    self.truncated = True
            self.clock.tick(self.metadata['render_fps'])
    
    def close(self):
        """Clean up pygame resources"""
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None

class RaceTrackMCISAgent: 

    def __init__(
        self, 
        env: RaceTrack,
        epsilon: float = 0.01, 
        gamma: float = 1, 
        num_episodes: int = 10000, 
        optimistic: float = -500, 
        
        
    ):
        self.env = env 
        self.epsilon = epsilon
        self.gamma = gamma
        self.num_episodes = num_episodes

        # Initialize Q-values and counts only for valid state-action pairs
        self.q = {}
        self.c = {}
        for s in self.env.observation_space:
            valid_actions = self.env.get_valid_actions(s)
            self.q[s] = {a: optimistic for a in valid_actions}
            self.c[s] = {a: 0.0 for a in valid_actions}
        
        # Initialize policy to best action for each state (will be random initially since Q=0)
        self.pi = {}
        for s in self.env.observation_space:
            valid_actions = self.env.get_valid_actions(s)
            if not valid_actions:
                raise ValueError(f"No valid actions for state {s}")
            self.pi[s] = valid_actions[0]  # Default to first valid action

    def get_action(self, s): 
        valid_actions = self.env.get_valid_actions(s)
        
        if np.random.random() < self.epsilon: 
            action = np.random.choice(valid_actions)
        else: 
            action = max(self.q[s], key=self.q[s].get)
            
        return action 
    
    def update(self): 
        state, info = self.env.reset() 
        action = self.get_action(state)
        states = [] 
        actions = []
        rewards = [] 
        g = 0 
        w = 1 

        terminated = False
        truncated = False
        
        while not terminated and not truncated: 
            states.append(state)
            actions.append(action)
            state, reward, terminated, truncated, info = self.env.step(action)
            rewards.append(reward)

            if not terminated and not truncated: 
                action = self.get_action(state)

        for i in range(len(states) - 1, -1, -1):
            g = rewards[i] + self.gamma * g
            s = states[i]
            a = actions[i]

            self.c[s][a] += w 
            self.q[s][a] += (g - self.q[s][a]) * w / self.c[s][a]
            self.pi[s] = max(self.q[s], key=self.q[s].get)

            if a != self.pi[s]: 
                break 
            w *= 1 / (1 - self.epsilon + self.epsilon / len(self.env.get_valid_actions(s)))
    
    def run_policy(self): 
        for episode in tqdm(range(self.num_episodes), desc="Training Episodes"):
            self.update()
    
    def generate_episode_with_policy(self, render_mode='human', delay=0.5):
        """Generate and render an episode following the learned policy π"""
        import time
        
        obs, info = self.env.reset()
        print(f"Starting episode at position: {self.env.state}")
        
        if render_mode:
            self.env.render(render_mode)
            time.sleep(delay)
        
        total_reward = 0
        step_count = 0
        
        terminated = False
        truncated = False
        
        while not terminated and not truncated and step_count < self.env.max_episode_length:
            # Use learned policy (greedy with respect to Q-values)
            action = self.pi[obs]
            acceleration = self.env.actions_to_accelerations[action]
            
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            step_count += 1
            
            status = ""
            if terminated:
                status = " [GOAL REACHED!]"
            elif reward == self.env.intermediate_reward and self.env.velocity == (0, 0):
                status = " [HIT WALL - RESET]"
            
            print(f"Step {step_count}: Action={action} {acceleration}, Position={self.env.state}, Velocity={self.env.velocity}, Reward={reward}{status}")
            
            if render_mode:
                self.env.render(render_mode)
                time.sleep(delay)
        
        if terminated:
            print(f"Episode completed successfully in {step_count} steps! Total reward: {total_reward}")
        elif truncated:
            print(f"Episode truncated after {step_count} steps. Total reward: {total_reward}")
        else:
            print(f"Episode ended after {step_count} steps. Total reward: {total_reward}")
        
        return step_count, total_reward
    

def main(): 
    env = RaceTrack(map_str='a')
    # Test agent creation
    agent = RaceTrackMCISAgent(env, num_episodes=1000000)

    # print(len(env.observation_space))
    agent.run_policy()

    # Play a sample game with rendering
    print("Playing a sample game...")
    agent.generate_episode_with_policy()
    
    # Close the environment when done
    env.close()         


if __name__ == "__main__":
    main() 