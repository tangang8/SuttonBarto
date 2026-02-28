import numpy as np
from blackjack_infinite_MC_ES import BlackJackInfiniteMCESAgent


class BlackJackInfiniteMCOnPolicyFVAgent(BlackJackInfiniteMCESAgent):
    """
    Monte Carlo On-Policy First-Visit agent for BlackJack.
    
    Inherits from BlackJackInfiniteMCESAgent but uses on-policy learning
    instead of exploring starts. Uses epsilon-greedy policy for exploration.
    """
    
    def __init__(
        self,
        env,
        initial_policy: callable,
        gamma: float = 1.0,
        num_episodes: int = 500000,
        filename: str = "blackjack_onpolicy_fv",
        epsilon: float = 0.1
    ) -> None:
        super().__init__(env, initial_policy, gamma, num_episodes, filename)
        self.epsilon = epsilon
        
    def get_policy_action(self, state):
        """Epsilon-greedy action selection"""
        if np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.choice(self.env.actions)
        else:
            # Exploit: greedy action based on current Q-values
            return max(self.env.actions, key=lambda a: self.q.get((state, a), 0))
    
    def play_episode(self):
        """Play one episode using on-policy learning (no exploring starts)"""
        # Start from a natural game beginning (no exploring starts)
        self.env.reset()  # Natural game start
        
        # Get initial state and action using epsilon-greedy
        state = (self.env.player_sum, self.env.dealer_visible, self.env.player_usable_ace)
        action = self.get_policy_action(state)
        
        is_terminated = 0
        states = []
        actions = []
        rewards = []
        
        while is_terminated == 0:
            states.append(state)
            actions.append(action)
            state, reward, is_terminated, info = self.env.step(action=action)
            rewards.append(reward)
            
            if is_terminated == 0:
                action = self.get_policy_action(state)
        
        # First-visit Monte Carlo updates
        g = 0
        sa_seen = set()
        for i in range(len(states) - 1, -1, -1):
            g = rewards[i] + self.gamma * g
            state = states[i]
            action = actions[i]
            
            if (state, action) not in sa_seen:
                sa_seen.add((state, action))
                self.return_counts[(state, action)] += 1
                self.q[(state, action)] += (g - self.q[(state, action)]) / self.return_counts[(state, action)]
                
                # Update policy to be greedy with respect to Q
                self.pi[state] = max(self.env.actions, key=lambda a: self.q.get((state, a), 0))

