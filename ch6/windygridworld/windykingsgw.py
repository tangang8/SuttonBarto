from typing import Optional, Tuple, List
import numpy as np 
from windygw import WindyGridworld, WindyGridworldSARSAAgent

class WindyKingsGridworld(WindyGridworld): 
    def __init__(
        self,
        nrows: Optional[int] = 7,
        ncols: Optional[int] = 10,
        initial_state: Optional[Tuple[int, int]] = (3, 0),
        terminal_state: Optional[Tuple[int, int]] = (3, 7),
        wind: List[int] = [0, 0, 0, -1, -1, -1, -2, -2, -1, 0],
        num_wind_states: int = 1) -> None:

        super().__init__(nrows=nrows, ncols=ncols, initial_state=initial_state,
                         terminal_state=terminal_state, wind=wind, 
                         num_wind_states=num_wind_states)

        self.action_space = list(range(9)) # clockwise 
        self.actions_to_increment = {
            0: (-1, 0), 
            1: (-1, 1), 
            2: (0, 1), 
            3: (1, 1), 
            4: (1, 0), 
            5: (1, -1), 
            6: (0, -1), 
            7: (-1, -1),
            8: (0, 0),
        }


def main(): 
    env = WindyKingsGridworld(num_wind_states=3)
    agent = WindyGridworldSARSAAgent(env=env, num_episodes=50000, epsilon_decay_rate=0.99)

    print("🚀 Training SARSA agent...")
    performance_data = agent.sarsa(track_performance=True)
    
    print("\n📊 Plotting training progress...")
    agent.plot_training(performance_data)
    
    print("\n🎯 Demonstrating final learned policy...")
    agent.demonstrate_final_policy()
        


if __name__ == "__main__":
    main() 

