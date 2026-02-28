import sys
import os
import numpy as np
from typing import Optional 
import math 
# import pygame
from tqdm import tqdm 

# Add the ch5 racetrack directory to path AND change working directory
ch5_racetrack_path = os.path.join(os.path.dirname(__file__), '..', '..', 'ch5', 'racetrack')
sys.path.append(ch5_racetrack_path)

# Change to the ch5/racetrack directory so the original class can find its maps
original_cwd = os.getcwd()
os.chdir(ch5_racetrack_path)

# Import the original classes
from racetrack import RaceTrack

# Change back to original directory
os.chdir(original_cwd)


class RaceTrackQSigmaAgent: 
    def __init__(
        self, 
        env: RaceTrack, 
        epsilon: float = 0.1, 
        alpha: float = 0.15, 
        gamma: float = 1.0, 
        sigma: float = 0.7, 
        n: int = 3, 
        optimistic: float = -500, 
        num_episodes: int = 10000,
        epsilon_min: float = 0.01,
        sigma_min: float = 0.1,
        epsilon_target: float = 0.05,
        epsilon_target_min: float = 0,
        epsilon_knots: list = [(0.0, 1.0), (0.2, 1.0), (0.8, 0.0), (1.0, 0.0)],
        sigma_knots: list = [(0.0, 1.0), (0.05, 1.0), (0.6, 0.0), (1.0, 0.0)],
    ) -> None: 

        self.env = env 
        self.epsilon = epsilon
        self.epsilon_initial = epsilon
        self.epsilon_min = epsilon_min
        self.alpha = alpha  # Fixed alpha, no decay
        self.gamma = gamma
        self.sigma = sigma
        self.sigma_initial = sigma
        self.sigma_min = sigma_min
        self.epsilon_target = epsilon_target
        self.epsilon_target_initial = epsilon_target
        self.epsilon_target_min = epsilon_target_min
        self.n = n 
        self.num_episodes = num_episodes
        
        # Set up knots for piecewise linear decay
        # Knots use interpolation factors: 1.0 = initial_val, 0.0 = min_val
        self.epsilon_knots = epsilon_knots
        self.sigma_knots = sigma_knots 

        self.validActions = {}
        self.nAfromS = {}
        for s in self.env.observation_space: 
            valid_actions = self.env.get_valid_actions(s)
            self.validActions[s] = valid_actions 
            self.nAfromS[s] = len(valid_actions)

        # Initialize Q-values and counts only for valid state-action pairs
        self.q = {}
        for s in self.env.observation_space:
            # valid_actions = self.env.get_valid_actions(s)
            self.q[s] = {a: optimistic for a in self.validActions[s]}
        
        # Initialize policy as epsilon-soft probabilities: pi(a|s) for each state-action pair
        self.pi = {}
        for s in self.env.observation_space:
            if not self.validActions[s]: 
                raise ValueError(f"No valid actions for state {s}")
            
            # Initialize with uniform epsilon-soft policy
            nA = self.nAfromS[s]
            uniform_prob = self.epsilon_target / nA
            greedy_prob = 1 - self.epsilon_target + uniform_prob
            
            # Choose a random action as initial "greedy" action
            chosen_action = self.validActions[s][0]
            
            # Initialize epsilon-soft probabilities
            self.pi[s] = {}
            for a in self.validActions[s]:
                if a == chosen_action:
                    self.pi[s][a] = greedy_prob
                else:
                    self.pi[s][a] = uniform_prob
    
    def get_action(self, s): 
        valid_actions = self.validActions[s]
        
        if np.random.random() < self.epsilon: 
            action = np.random.choice(valid_actions)
        else: 
            action = max(self.q[s], key=self.q[s].get)
            
        return action 

    def piecewise_linear(self, episode, knots, initial_val, min_val):
        """
        Piecewise linear interpolation given knots.
        
        Args:
            episode: Current episode number
            knots: List of tuples [(progress_pct, interpolation_factor), ...]
                   progress_pct is between 0.0 and 1.0 (% of num_episodes)
                   interpolation_factor: 1.0 = initial_val, 0.0 = min_val
                   Must be sorted by progress_pct
            initial_val: Value when interpolation_factor = 1.0
            min_val: Value when interpolation_factor = 0.0
        
        Returns:
            Interpolated value at the given episode
        """
        # Convert episode to progress percentage
        progress = episode / (self.num_episodes - 1) if self.num_episodes > 1 else 0.0
        
        # Handle edge cases
        if progress <= knots[0][0]:
            interp_factor = knots[0][1]
        elif progress >= knots[-1][0]:
            interp_factor = knots[-1][1]
        else:
            # Find the two knots to interpolate between
            for i in range(len(knots) - 1):
                pct1, factor1 = knots[i]
                pct2, factor2 = knots[i + 1]
                
                if pct1 <= progress <= pct2:
                    # Linear interpolation between knots[i] and knots[i+1]
                    if pct2 == pct1:  # Avoid division by zero
                        interp_factor = factor1
                    else:
                        local_progress = (progress - pct1) / (pct2 - pct1)
                        interp_factor = factor1 * (1 - local_progress) + factor2 * local_progress
                    break
            else:
                # Should never reach here if knots are properly sorted
                interp_factor = knots[-1][1]
        
        # Convert interpolation factor to actual value
        return min_val + interp_factor * (initial_val - min_val)

    
    def decay_epsilon(self, episode):
        """Apply piecewise linear epsilon decay"""
        self.epsilon = self.piecewise_linear(episode, self.epsilon_knots, self.epsilon_initial, self.epsilon_min)
    
    def decay_sigma(self, episode):
        """Apply piecewise linear sigma decay"""
        self.sigma = self.piecewise_linear(episode, self.sigma_knots, self.sigma_initial, self.sigma_min)
    
    def decay_epsilon_target(self, episode):
        """Apply cosine annealing for epsilon_target decay"""
        if episode < self.num_episodes:
            # Cosine annealing: smooth decay from initial to min
            progress = episode / (self.num_episodes - 1)  # 0 to 1
            cosine_factor = 0.5 * (1 + np.cos(np.pi * progress))  # 1 to 0 smoothly
            self.epsilon_target = self.epsilon_target_min + (self.epsilon_target_initial - self.epsilon_target_min) * cosine_factor
        else:
            self.epsilon_target = self.epsilon_target_min 

    def recompute_pi(self, s): 
        """Update target policy to be epsilon-soft with respect to Q-values"""
        optimal = max(self.q[s], key=self.q[s].get)
        nA = self.nAfromS[s]
        
        # Epsilon-soft policy probabilities
        uniform_prob = self.epsilon_target / nA
        greedy_prob = 1 - self.epsilon_target + uniform_prob
        
        for a in self.validActions[s]: 
            if a == optimal:
                self.pi[s][a] = greedy_prob
            else:
                self.pi[s][a] = uniform_prob 

    def update(self): 
        state, info = self.env.reset() 
        action = self.get_action(state)

        states = [None] * (self.n + 1)
        actions = [None] * (self.n + 1)
        rewards = [None] * (self.n + 1)
        sigmas = [None] * (self.n + 1)
        rhos = [None] * (self.n + 1)

        t = 0 
        states[t] = state
        actions[t] = action

        T = float('inf')
        tau = -float('inf')
        
        while True: 
            idx = t % (self.n + 1)
            if t < T: 
                next_state, reward, terminated, truncated, info = self.env.step(action=actions[idx])
                states[ (t+1) % (self.n + 1 ) ] = next_state
                rewards[ (t+1) % (self.n + 1 ) ] = reward
                if terminated or truncated: 
                    T = t+1 
                else: 
                    next_action = self.get_action(next_state)
                    actions[ (t+1) % (self.n + 1 ) ] = next_action
                    sigmas[ (t+1) % (self.n + 1 ) ] = self.sigma

                    # Calculate importance sampling ratio: target policy / behavior policy
                    target_prob = self.pi[next_state][next_action]  # pi(a|s)
                    if target_prob > 0: 
                        # ε-greedy behavior policy probability
                        nA = self.nAfromS[next_state]
                        greedy_action = max(self.q[next_state], key=self.q[next_state].get)
                        
                        if next_action == greedy_action:
                            behavior_prob = self.epsilon / nA + (1 - self.epsilon)
                        else:
                            behavior_prob = self.epsilon / nA
                            
                        rho = target_prob / behavior_prob if behavior_prob > 0 else 0 
                    else: 
                        rho = 0 
                    rhos[ (t+1) % (self.n + 1 ) ] = rho 
            tau = t - self.n + 1

            if tau >= 0: 
                if t+1 < T: 
                    G = self.q[states[ (t+1) % (self.n + 1 ) ]][actions[ (t+1) % (self.n + 1 ) ]]
                    
                # Backup from time t down to tau+1
                for k in range(min(t+1, T), tau, -1): 
                    k_idx = k % (self.n + 1)

                    if k == T: 
                        G = rewards[ k_idx ]  # Terminal reward
                    else: 
                        s = states[ k_idx ]
                        a = actions[ k_idx ]
                        
                        # Calculate V-bar (expected value under target policy)
                        vbar = 0 
                        for a_ in self.validActions[s]:
                            vbar += self.pi[s][a_] * self.q[s][a_]

                        sigma = sigmas[ k_idx ] 
                        rho = rhos[ k_idx ]   
                        blend = sigma * rho + (1 - sigma) * self.pi[s][a]
                        reward = rewards[k_idx]
                        G = reward + self.gamma * (blend * (G - self.q[s][a]) + vbar)
                stau = states[ tau % (self.n + 1) ]
                atau = actions[ tau % (self.n + 1) ]
                self.q[stau][atau] += self.alpha * (G - self.q[stau][atau])
                
                # Update policy after Q-value update
                self.recompute_pi(stau)
            if tau == (T-1): 
                break 
            t += 1 

    def run_policy(self): 
        for episode in tqdm(range(self.num_episodes), desc="Training Episodes"):
            self.update()
            self.decay_epsilon(episode)
            self.decay_sigma(episode)
            self.decay_epsilon_target(episode)
            
            # Optional: Log progress every 1000 episodes
            if (episode + 1) % 1000 == 0:
                tqdm.write(f"Episode {episode + 1}: ε = {self.epsilon:.4f}, α = {self.alpha:.4f}, ε_target = {self.epsilon_target:.4f}, σ = {self.sigma:.4f}")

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
            # Sample action from the policy probability distribution
            valid_actions = self.validActions[obs]
            probs = [self.pi[obs][a] for a in valid_actions]
            action = np.random.choice(valid_actions, p=probs)
            acceleration = self.env.actions_to_accelerations[action]
            
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            step_count += 1
            
            status = ""
            if terminated:
                status = " [GOAL REACHED!]"
            elif reward == self.env.penalty and self.env.velocity == (0, 0):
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
    # Temporarily change to ch5/racetrack directory for RaceTrack to work
    os.chdir(ch5_racetrack_path)
    
    # Now you can use RaceTrack directly as intended!
    env = RaceTrack(map_str='a', max_velocity=5, max_episode_length=500)
    
    # Example piecewise linear schedules (using interpolation factors)
    # interpolation_factor: 1.0 = initial_value, 0.0 = min_value
    # epsilon_schedule = [(0.0, 1.0), (0.25, 0.5), (0.75, 0.1), (1.0, 0.0)]  # Custom schedule
    # sigma_schedule = [(0.0, 1.0), (0.1, 0.8), (0.7, 0.2), (1.0, 0.0)]      # Custom sigma decay
    
    agent = RaceTrackQSigmaAgent(
        env=env, 
        n=5, 
        num_episodes=100000,
        # epsilon_knots=epsilon_schedule,
        # sigma_knots=sigma_schedule
    )

    agent.run_policy() 
    print("Playing a sample game...")
    agent.generate_episode_with_policy()
    
    # Close the environment when done
    env.close()   
    
    # Change back
    os.chdir(original_cwd)

if __name__ == '__main__': 
    main() 