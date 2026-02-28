
import numpy as np 
from collections import defaultdict

class Gambler(): 
    def __init__(
        self, 
        ph,
        max_capital = 100, 
    ): 
        
        if not 0 <= ph <= 1:
            raise ValueError("Probability ph must be between 0 and 1")
        if max_capital <= 0:
            raise ValueError("Max capital must be positive")
            
        self.ph = ph 
        self.max_capital = max_capital

        self.state_space = list(range(self.max_capital+1))
        self.terminal_states = [0, self.max_capital]
        self.nonterminal_states = [s for s in self.state_space if s not in self.terminal_states]

        self.actions = self.state_space[1:-1]

        self.p = self._initialize_dynamics()
        self.current_s = None 
    
    def get_valid_actions_from_state(self, s): 
        max_bet = min(s, self.max_capital - s) 
        return list(range(1,max_bet+1))

    def _initialize_dynamics(self): 
        dynamics = defaultdict(dict)
        
        print("Computing environment dynamics...")

        for s in self.nonterminal_states: 
            valid_actions = self.get_valid_actions_from_state(s=s)
            for a in valid_actions: 
                dynamics[s][a] = self._compute_single_dynamics(s=s, a=a)
        return dynamics 

    def _compute_single_dynamics(self, s, a): 
        if a not in self.get_valid_actions_from_state(s): 
            return []
        
        # Win scenario (heads)
        next_state_win = s + a
        reward_win = 1 if next_state_win == self.max_capital else 0
        # reward_win = 0 
        heads_dynamics = [self.ph, next_state_win, reward_win]
        
        # Lose scenario (tails) 
        next_state_lose = s - a
        reward_lose = 0  # No reward for losing or intermediate states
        tails_dynamics = [1 - self.ph, next_state_lose, reward_lose]

        return [heads_dynamics, tails_dynamics]

    def reset(self): 
        # Return random state from non-terminal states
        self.current_s = np.random.choice(self.nonterminal_states)
        return self.current_s

    def step(self, a):  # FIX: Remove confusing 's' parameter
        if self.current_s is None:
            raise ValueError("Environment not reset. Call reset() first.")
        
        if a not in self.get_valid_actions_from_state(self.current_s):
            raise ValueError(f"Invalid action {a} for state {self.current_s}")
        
        # FIX: Simplified coin toss logic
        if np.random.random() < self.ph:  # Heads - win
            self.current_s += a
            reward = 1 if self.current_s == self.max_capital else 0
        else:  # Tails - lose
            self.current_s -= a
            reward = 0
        
        terminated = self.current_s in self.terminal_states
        return self.current_s, reward, terminated
    

def main():
    print("Creating Gambler environment...")
    env = Gambler(ph=0.5) 

    s = 29
    max_capital = 100
    max_bet = min(s, max_capital - s) 
    print( list(range(max_bet+1)))

    s = 55
    max_bet = min(s, max_capital - s) 
    print( list(range(max_bet+1)))
    


if __name__ == "__main__":
    main()