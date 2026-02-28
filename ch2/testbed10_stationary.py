from scipy.stats import norm 
import numpy as np 
import matplotlib.pyplot as plt
import os
from tqdm import tqdm 


class TestBed: 
    def __init__(
        self, 
        mu = 0, 
        sigma = 1, 
        n = 10, 
        eps_len=1000,
    ): 
        
        self.mu = mu 
        self.sigma = sigma 
        self.n = n 
        self.actions = np.arange(n)  # More efficient numpy array

        self.episode_length = eps_len
        
        # Generate q* values once - these should stay constant for entire run
        self.new_problem() 

    def step(self, a): 
        mean = self.qstar[a]
        # More efficient scalar generation using numpy
        reward = np.random.normal(loc=mean, scale=self.sigma)
        self.t += 1 
        
        terminated = True if self.t >= self.episode_length else False 
        return reward, terminated 
    
    def get_optimal_action(self): 
        return np.argmax(self.qstar)
    
    def reset(self): 
        self.t = 0
        # qstar stays the same - don't regenerate!
    
    def new_problem(self):
        """Generate a new bandit problem (new q* values)"""
        self.qstar = norm.rvs(loc=self.mu, scale=self.sigma, size=self.n)
        self.t = 0

class TestBedAgent: 
    def __init__(
        self, 
        env: TestBed, 
        epsilons = [0, 0.01, 0.1],
        max_runs: int = 2000,
        filename: str = "testbed10_results",
    ): 
        self.env = env 
        self.epsilons = epsilons 
        self.max_runs = max_runs 

        self.policy_rewards = {}
        self.policy_optimal = {}
        

        self.plot_dir = "testbed_plots"
        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir) 
        self.filename = filename

    def _initialize_bandit(self): 
        # Generate new bandit problem for this run
        self.env.new_problem()  # Clean way to create new bandit problem
        
        # Reset Q-values and action counts for this run
        self.q = np.zeros(self.env.n)
        self.action_counts = np.zeros(self.env.n)
        
        # Update cached optimal action for this new bandit problem
        self.optimal_action = self.env.get_optimal_action()

    def _initialize_policy(self, epsilon): 
        self.epsilon = epsilon 
        self.run_count = 0
        
        self.rewards = np.zeros((self.max_runs, self.env.episode_length))
        self.optimal = np.zeros((self.max_runs, self.env.episode_length))

        self._initialize_bandit()
        
    def get_action(self): 
        if np.random.random() < self.epsilon:
            return np.random.randint(self.env.n)  # More efficient than choice
        else: 
            return np.argmax(self.q)
    
    def update(self, action, reward, terminated): 

        self.rewards[self.run_count, self.env.t-1] = reward

        is_optimal = 1 if action == self.optimal_action else 0  # Use cached optimal action
        self.optimal[self.run_count, self.env.t-1] = is_optimal 

        # Incremental Q-value update - much faster than recalculating mean
        self.action_counts[action] += 1
        self.q[action] += (reward - self.q[action]) / self.action_counts[action]

        if terminated: 
            self.run_count += 1
            self._initialize_bandit()

    def render_results(self): 

        f, ax = plt.subplots(1, 2, figsize=(10,5))

        for eps in self.epsilons: 
            ax[0].plot(self.policy_rewards[eps], label=eps)
            ax[1].plot(self.policy_optimal[eps], label=eps)
        ax[0].set_ylabel('Average Reward')
        ax[0].set_xlabel('Step')
        ax[1].set_ylabel('%Optimal Action')
        ax[1].set_xlabel('Step')
        ax[0].legend()
        ax[1].legend()

        plt.tight_layout()
        
        # Save the plot
        filename = f"{self.plot_dir}/{self.filename}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()  # Close the figure to free memory
        print(f"Saved policy plot: {filename}")

    def run_policy(self): 
        desc = f"ε={self.epsilon}"
        with tqdm(total=self.max_runs, desc=desc, unit="run") as pbar:
            while self.run_count < self.max_runs: 
                action = self.get_action()
                reward, terminated = self.env.step(a=action)
                self.update(action=action, reward=reward, terminated=terminated)
                
                if terminated:  # Update progress bar only when a run is completed
                    pbar.update(1)
        
        self.policy_rewards[self.epsilon] = np.mean(self.rewards, axis=0)
        self.policy_optimal[self.epsilon] = np.mean(self.optimal, axis=0)
    
    def run_all_policies(self): 
        for epsilon in self.epsilons:
            self._initialize_policy(epsilon=epsilon) 
            self.run_policy()
        self.render_results() 

        

def main():
    print("Creating TestBed environment...")
    env = TestBed(eps_len=100000) 
    print("Environment creation completed successfully!")
    
    print("\nCreating TestBed Agent...")
    agent = TestBedAgent(env=env)

    print("\nRunning all policies")
    agent.run_all_policies() 

if __name__ == "__main__":
    main()




        


    


    






