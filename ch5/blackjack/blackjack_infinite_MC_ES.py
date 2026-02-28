import numpy as np 
import os 
import matplotlib.pyplot as plt 
import random 

class BlackJackInfinite:
    def __init__(self) -> None:

        self.dealer_sum = 0 
        self.dealer_visible = 0
        self.dealer_usable_ace = False
        self.dealer_bust = False 
        self.dealer_natural = False 
        self.player_sum = 0 
        self.player_usable_ace = False 
        self.player_bust = False
        self.player_natural = False 

        self.player_sums = list(range(11, 22))
        self.cards = ['A', 2, 3, 4, 5, 6, 7, 8, 9, 10]
        self.probabilities = np.array([4, 4, 4, 4, 4, 4, 4, 4, 4, 16], dtype=float) / 52

        # Player Sum, Dealer showing card, usable ace 
        self.state_space = [(i, j, k) for i in self.player_sums for j in self.cards for k in [False, True]]
        # stick, hit 
        self.actions = [0, 1] 

    def draw_cards(self, num_cards): 
        draw = np.random.choice(self.cards, size=num_cards, replace=True, p=self.probabilities)
        return draw
    
    def _check_sum(self, draws, usable_ace=False, running_sum=0): 

        for i in range(len(draws)):
            if draws[i] == 'A': 
                if running_sum + 11 < 21: 
                    running_sum += 11 
                    usable_ace = True 
                else: 
                    running_sum += 1
            else: 
                running_sum += int(draws[i])

                if running_sum > 21 and usable_ace == True: 
                    running_sum -= 10
                    usable_ace = False 

        
        is_bust = True if running_sum > 21 else False 

        return running_sum, usable_ace, is_bust 
    

    def new_game(self): 
        player_cards  = self.draw_cards(num_cards=2)
        dealer_cards = self.draw_cards(num_cards=2)

        self.player_sum, self.player_usable_ace, self.player_bust = self._check_sum(draws=player_cards)
        self.dealer_visible = dealer_cards[0]  # First dealer card is visible
        self.dealer_sum, self.dealer_usable_ace, self.dealer_bust = self._check_sum(draws=dealer_cards)

    def dealer_play(self): 
        while self.dealer_sum < 17 and not self.dealer_bust: 
            draw = self.draw_cards(num_cards=1)
            self.dealer_sum, self.dealer_usable_ace, self.dealer_bust = self._check_sum(draws=draw, usable_ace=self.dealer_usable_ace, running_sum=self.dealer_sum)


    def _check_natural(self): 
        if self.player_natural == 1: 
            if self.dealer_natural == 1: 
                return 0, 1
            else: 
                return 1, 1
        else: 
            return 0, 0

    def step(self, action): 
        reward, is_terminated = self._check_natural() 

        if is_terminated: 
            next_state = (self.player_sum, self.dealer_visible, self.player_usable_ace)
            info = [self.dealer_sum, self.dealer_usable_ace]
            return next_state, reward, is_terminated, info 

        if action == 1: 
            draw = self.draw_cards(num_cards=1)
            self.player_sum, self.player_usable_ace, self.player_bust = self._check_sum(draws=draw, usable_ace=self.player_usable_ace, running_sum=self.player_sum)
            next_state = (self.player_sum, self.dealer_visible, self.player_usable_ace)
            info = [self.dealer_sum, self.dealer_usable_ace]
            
            if self.player_bust: 
                return next_state, -1, 1, info
            else: 
                return next_state, 0, 0, info 
        else: 
            self.dealer_play() 
            next_state = (self.player_sum, self.dealer_visible, self.player_usable_ace)
            info = [self.dealer_sum, self.dealer_usable_ace]
            if self.dealer_bust or self.player_sum > self.dealer_sum: 
                return next_state, 1, 1, info
            elif self.player_sum == self.dealer_sum: 
                return next_state, 0, 1, info
            else: 
                return next_state, -1, 1, info 
            

    def reset(self, options=None):
        if options: 
            self.player_sum, self.dealer_visible, self.player_usable_ace = options['s0']
            self.player_natural = True if self.player_sum == 21 else False 
            self.player_bust = False 
            draw = self.draw_cards(num_cards=1)[0]
            self.dealer_sum, self.dealer_usable_ace, self.dealer_bust = self._check_sum([self.dealer_visible, draw])
            self.dealer_natural = True if self.dealer_sum == 21 else False 
        else: 
            self.new_game() 


class BlackJackInfiniteMCESAgent: 
    def __init__(
        self,
        env: BlackJackInfinite, 
        initial_policy: callable,
        gamma: float = 1, 
        num_episodes: int = 500000, 
        filename: str = "blackjackinfinite"
    ) -> None:
        
        self.env = env 
        self.gamma = gamma
        self.num_episodes = num_episodes
        self.episode = 0 

        self.q = {(s, a): 0 for s in self.env.state_space for a in self.env.actions}
        self.return_counts = {(s, a): 0 for s in self.env.state_space for a in self.env.actions}

        self.pi = {s : initial_policy(s) for s in self.env.state_space}
        self.plot_dir = "blackjack_plots"
        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir) 
        self.filename = filename

    def get_min_visitation(self): 
        """Return the minimum visitation count across all state-action pairs."""
        return min(self.return_counts.values())

    def get_policy_action(self, state): 
        action = self.pi[state]
        return action 
    
    def play_episode(self): 
        state = random.choice(self.env.state_space)
        action = np.random.choice(self.env.actions)
        self.env.reset(options={'s0': state})
        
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
                action = self.get_policy_action(state=state) 
        # First-visit Monte Carlo: process forward to find first occurrences
        sa_first_visit = {}  # Maps (state, action) to first occurrence index
        for i, (state, action) in enumerate(zip(states, actions)):
            if (state, action) not in sa_first_visit:
                sa_first_visit[(state, action)] = i
        
        # Calculate returns for first visits only
        g = 0
        for i in range(len(states)-1, -1, -1):
            g = rewards[i] + self.gamma * g
            state = states[i]
            action = actions[i]
            
            # Update only if this is the first visit to this state-action pair
            if sa_first_visit[(state, action)] == i:
                self.return_counts[(state, action)] += 1 
                self.q[(state, action)] += (g - self.q[(state, action)]) / self.return_counts[(state, action)]
                self.pi[state] = max(self.env.actions, key=lambda a: self.q.get((state, a), 0))

    def run_MC_ES(self): 
        while self.episode < self.num_episodes: 
            self.play_episode() 
            self.episode += 1 
            if self.episode % (self.num_episodes / 10) == 0: 
                min_visits = self.get_min_visitation()
                print(f"Least visited state-action pair has been seen {min_visits} times vs average {self.episode / len(self.env.state_space)}")

                self.render_policy()
                self.render_value()

    def render_policy(self):
        """
        Render the optimal policy as 2D heatmaps.
        
        Creates two plots: one for usable ace and one for non-usable ace.
        x-axis: dealer visible card (A, 2-10)
        y-axis: player sum (12-21)
        """
        # Extract state space dimensions
        states = self.env.state_space
        player_sums = sorted(set(s[0] for s in states))
        dealer_cards = sorted(set(s[1] for s in states), key=lambda x: 1 if x == 'A' else x)
        
        # Create grids for both usable ace conditions
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        for usable_ace, ax, title in [(False, ax1, "No Usable Ace"), (True, ax2, "Usable Ace")]:
            # Create policy grid
            policy_grid = np.zeros((len(player_sums), len(dealer_cards)))
            
            for i, player_sum in enumerate(player_sums):
                for j, dealer_card in enumerate(dealer_cards):
                    state = (player_sum, dealer_card, usable_ace)
                    if state in self.env.state_space:
                        # Get optimal action for this state
                        best_action = self.pi[state]
                        policy_grid[i, j] = best_action
                    else:
                        policy_grid[i, j] = np.nan
            
            # Plot heatmap
            im = ax.imshow(policy_grid, cmap='RdYlBu', aspect='auto', origin='lower',
                          extent=[-0.5, len(dealer_cards)-0.5,
                                 player_sums[0]-0.5, player_sums[-1]+0.5])
            
            ax.set_xlabel('Dealer Visible Card')
            ax.set_ylabel('Player Sum')
            ax.set_title(f'Optimal Policy - {title}')
            ax.set_xticks(range(len(dealer_cards)))
            ax.set_xticklabels(dealer_cards)
            ax.set_yticks(player_sums[::2])  # Show every other player sum
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Action (0=Stick, 1=Hit)')
        
        # plt.tight_layout()
        filename = f"{self.plot_dir}/{self.filename}_policy_eps{self.episode}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Policy plot saved to {filename}")

    def render_value(self):
        """
        Render the value function as 3D surface plots.
        
        Creates two plots: one for usable ace and one for non-usable ace.
        x-axis: dealer visible card (A, 2-10)
        y-axis: player sum (12-21)
        z-axis: state value
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        # Extract state space dimensions
        states = self.env.state_space
        player_sums = sorted(set(s[0] for s in states))
        dealer_cards = sorted(set(s[1] for s in states), key=lambda x: 1 if x == 'A' else x)
        
        # Map dealer cards to numeric values for plotting (A maps to 1 for plotting position)
        card_to_plot_pos = {card: 1 if card == 'A' else card for card in dealer_cards}
        dealer_nums = [card_to_plot_pos[card] for card in dealer_cards]
        
        # Create meshgrids for 3D plotting
        X, Y = np.meshgrid(dealer_nums, player_sums)
        
        fig = plt.figure(figsize=(15, 6))
        
        for idx, (usable_ace, title) in enumerate([(False, "No Usable Ace"), (True, "Usable Ace")]):
            ax = fig.add_subplot(1, 2, idx+1, projection='3d')
            
            # Create value grid - need to use Q-values since we don't have V
            value_grid = np.zeros((len(player_sums), len(dealer_cards)))
            
            for i, player_sum in enumerate(player_sums):
                for j, dealer_card in enumerate(dealer_cards):
                    # Use actual dealer_card from state space (could be 'A' or integer)
                    state = (player_sum, dealer_card, usable_ace)
                    if state in self.env.state_space:
                        # Use max Q-value as state value
                        value_grid[i, j] = max(self.q.get((state, a), 0) for a in self.env.actions)
                    else:
                        value_grid[i, j] = np.nan
            
            # Create 3D surface plot
            surf = ax.plot_surface(X, Y, value_grid, cmap='viridis', 
                                  alpha=0.8, edgecolors='none')
            
            ax.set_xlabel('Dealer Visible Card')
            ax.set_ylabel('Player Sum')
            ax.set_zlabel('State Value')
            ax.set_title(f'Value Function - {title}')
            
            # Set x-axis labels - show actual card names
            ax.set_xticks(dealer_nums)
            ax.set_xticklabels(dealer_cards)
            
            # Add colorbar
            fig.colorbar(surf, ax=ax, shrink=0.5)
        
        # plt.tight_layout()
        filename = f"{self.plot_dir}/{self.filename}_value_eps{self.episode}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Value function plot saved to {filename}")

def initial_policy(state):
    return 0 if state[0] >= 20 else 1        

def main():
    env = BlackJackInfinite()
    agent = BlackJackInfiniteMCESAgent(env=env, initial_policy=initial_policy, num_episodes=10000000)
    agent.run_MC_ES()

if __name__ == "__main__":
    main()
