from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Robust import: works whether run as a module or a script
from testbed10_stationary import TestBed, TestBedAgent

class TestBedNonStationary(TestBed):
    """Non-stationary N-armed bandit where q* follows a precomputed random-walk path.

    q*(t, a) is generated once per problem as a Gaussian random walk with
    step standard deviation `walk_sigma`. The environment does not mutate q*
    in `step`; it simply reads q*(t, a) for the current time index.
    """

    def __init__(
        self,
        mu: float = 0.0,
        sigma: float = 1.0,
        n: int = 10,
        eps_len: int = 1000,
        walk_sigma: float = 0.01,
        q0: float = 0, 
    ) -> None:
        # Set fields needed by new_problem() BEFORE calling parent __init__,
        # because parent __init__ invokes self.new_problem() (dynamic dispatch).
        self.walk_sigma = float(walk_sigma)
        self.q0 = q0
        super().__init__(mu=mu, sigma=sigma, n=n, eps_len=eps_len)

    def new_problem(self):
        """Generate full q*(t, a) path for one episode and reset time step."""
        # Initial q*(0) per action: use provided scalar q0 for all actions
        q0 = np.full(self.n, float(self.q0))
        if self.episode_length > 1:
            # Random-walk increments for t = 1..T-1
            noise = np.random.normal(
                loc=0.0, scale=self.walk_sigma, size=(self.episode_length - 1, self.n)
            )
            # Stack q*(0) as the base and cumulative sum of increments afterwards
            increments = np.vstack([np.zeros((1, self.n)), np.cumsum(noise, axis=0)])
        else:
            increments = np.zeros((1, self.n))

        # Store the entire path in qstar with shape (T, n)
        self.qstar = q0 + increments
        # Precompute optimal action per time step for efficiency and clarity
        self.optimal_actions = np.argmax(self.qstar, axis=1)
        self.t = 0

    def get_optimal_action(self):
        """Return the optimal action at the current time t."""
        current_t = min(self.t, self.episode_length - 1)
        return int(np.argmax(self.qstar[current_t]))

    def step(self, a: int):
        """Take action a using q*(t) precomputed for the current time index."""
        current_t = min(self.t, self.episode_length - 1)
        mean = self.qstar[current_t, a]
        reward = np.random.normal(loc=mean, scale=self.sigma)
        self.t += 1
        terminated = self.t >= self.episode_length
        return reward, terminated


class TestBedNonStationaryAgent(TestBedAgent):
    """Agent specialized for non-stationary bandits.

    Differences from `TestBedAgent`:
    - Uses constant step-size `alpha` for Q updates (sample averages adapt too slowly)
    - Does not cache the optimal action; queries the environment each step
    - Calls `env.new_problem()` for each run to regenerate the q* trajectory
    """

    def __init__(
        self,
        env: TestBedNonStationary,
        epsilons = [0, 0.01, 0.1],
        max_runs: int = 2000,
        alpha: float | None = None,
        filename = "testbed10_nonstat_results",
        method = 'both',
    ) -> None:

        super().__init__(env=env, epsilons=epsilons, max_runs=max_runs)
        # Constant step-size to try for the constant-α variant; default to 0.1 if not provided
        self.alpha_constant = float(alpha) if alpha is not None else 0.1
        # Active alpha used by update(); set per-variant (None means sample-average)
        self.alpha = None
        self.filename = filename
        # Stores results for multiple variants per epsilon
        self.results_rewards: dict[str, np.ndarray] = {}
        self.results_optimal: dict[str, np.ndarray] = {}
        # Which update method(s) to run: 'constant', 'sample', or 'both'
        valid_methods = {"constant", "sample", "both"}
        if method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got {method}")
        self.method = method

    def _initialize_bandit(self):
        # New non-stationary problem per run
        self.env.new_problem()
        # Reset Q-values for this run
        self.q = np.zeros(self.env.n)
        # For sample-average updates when alpha is None
        if self.alpha is None:
            self.action_counts = np.zeros(self.env.n)

    def update(self, action, reward, terminated):
        # Log reward
        self.rewards[self.run_count, self.env.t - 1] = reward

        # Time-varying optimal action at the step just taken (t-1)
        is_optimal = 1 if action == int(self.env.optimal_actions[self.env.t - 1]) else 0
        self.optimal[self.run_count, self.env.t - 1] = is_optimal

        # Update rule: constant step-size if alpha provided, else sample average
        if self.alpha is None:
            self.action_counts[action] += 1
            self.q[action] += (reward - self.q[action]) / self.action_counts[action]
        else:
            self.q[action] += self.alpha * (reward - self.q[action])

        if terminated:
            self.run_count += 1
            self._initialize_bandit()

    def _run_variant(self, epsilon: float, label: str) -> None:
        # Initialize arrays and environment for this epsilon
        self._initialize_policy(epsilon=epsilon)
        # Run all episodes for this configuration
        with tqdm(total=self.max_runs, desc=label, unit="run") as pbar:
            while self.run_count < self.max_runs:
                action = self.get_action()
                reward, terminated = self.env.step(a=action)
                self.update(action=action, reward=reward, terminated=terminated)
                if terminated:
                    pbar.update(1)
        # Aggregate results across runs
        self.results_rewards[label] = np.mean(self.rewards, axis=0)
        self.results_optimal[label] = np.mean(self.optimal, axis=0)

    def run_all_policies(self):
        for epsilon in self.epsilons:
            if self.method in ("both", "sample"):
                # Sample-average variant
                self.alpha = None
                self._run_variant(epsilon=epsilon, label=f"ε={epsilon}, avg")

            if self.method in ("both", "constant"):
                # Constant step-size variant
                self.alpha = self.alpha_constant
                self._run_variant(epsilon=epsilon, label=f"ε={epsilon}, α={self.alpha_constant}")

        self.render_results()

    def render_results(self):
        f, ax = plt.subplots(1, 2, figsize=(10, 5))
        for label, y in self.results_rewards.items():
            ax[0].plot(y, label=label)
        for label, y in self.results_optimal.items():
            ax[1].plot(y, label=label)
        ax[0].set_ylabel('Average Reward')
        ax[0].set_xlabel('Step')
        ax[1].set_ylabel('%Optimal Action')
        ax[1].set_xlabel('Step')
        ax[0].legend(fontsize=8)
        ax[1].legend(fontsize=8)
        plt.tight_layout()
        filename = f"{self.plot_dir}/{self.filename}_{self.method}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved policy plot: {filename}")


def main():
    print("Creating TestBedNonStationary environment...")
    env = TestBedNonStationary(eps_len=100000) 
    print("Environment creation completed successfully!")
    
    print("\nCreating TestBedNonStationary Agent...")
    agent = TestBedNonStationaryAgent(env=env, filename='testbed10_nonstat')

    print("\nRunning all policies")
    agent.run_all_policies() 

if __name__ == "__main__":
    main()
