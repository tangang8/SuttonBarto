import unittest
import numpy as np
import sys
import os

# Add the current directory to path to import the racetrack module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from racetrack import RaceTrack, RaceTrackMCISAgent


class TestRaceTrack(unittest.TestCase):
    """Test cases for the RaceTrack environment"""
    
    def setUp(self):
        """Set up test environment before each test"""
        self.env = RaceTrack(map_str='a', max_velocity=5, max_episode_length=100)
    
    def test_initialization(self):
        """Test environment initialization"""
        # Check basic properties
        self.assertEqual(self.env.max_velocity, 5)
        self.assertEqual(self.env.max_episode_length, 100)
        self.assertEqual(self.env.nA, 9)  # 3x3 acceleration combinations
        
        # Check map loading
        self.assertIsNotNone(self.env.map)
        self.assertEqual(len(self.env.map.shape), 2)
        
        # Check spaces
        self.assertGreater(len(self.env.state_space), 0)
        self.assertGreater(len(self.env.velocity_space), 0)
        self.assertGreater(len(self.env.observation_space), 0)
        self.assertEqual(len(self.env.action_space), 9)
        
        # Check valid actions lookup exists
        self.assertIsInstance(self.env.valid_actions, dict)
    
    def test_velocity_space_constraints(self):
        """Test velocity space respects max_velocity constraints"""
        for x_vel, y_vel in self.env.velocity_space:
            # Check x_vel is in range [-max_velocity+1, 0]
            self.assertGreaterEqual(x_vel, -self.env.max_velocity + 1)
            self.assertLessEqual(x_vel, 0)
            
            # Check y_vel is in range [0, max_velocity-1]
            self.assertGreaterEqual(y_vel, 0)
            self.assertLessEqual(y_vel, self.env.max_velocity - 1)
    
    def test_valid_actions_lookup(self):
        """Test valid actions lookup system"""
        # Test that all velocity states have valid actions
        for vel_state in self.env.velocity_space:
            self.assertIn(vel_state, self.env.valid_actions)
            valid_acts = self.env.valid_actions[vel_state]
            self.assertIsInstance(valid_acts, list)
            self.assertGreater(len(valid_acts), 0)
            
            # All valid actions should be in action space
            for action in valid_acts:
                self.assertIn(action, self.env.action_space)
    
    def test_get_valid_actions_method(self):
        """Test get_valid_actions method"""
        # Test with current state
        valid_actions = self.env.get_valid_actions()
        self.assertIsInstance(valid_actions, list)
        self.assertGreater(len(valid_actions), 0)
        
        # Test with specific state
        test_state = (10, 5, -2, 3)
        if test_state in self.env.observation_space:
            valid_actions = self.env.get_valid_actions(test_state)
            self.assertIsInstance(valid_actions, list)
        
        # Test with invalid velocity state should raise error
        with self.assertRaises(ValueError):
            self.env.get_valid_actions((10, 5, 999, 999))
    
    def test_reset(self):
        """Test environment reset functionality"""
        obs, info = self.env.reset()
        
        # Check return types
        self.assertIsInstance(obs, tuple)
        self.assertIsInstance(info, dict)
        self.assertEqual(len(obs), 4)  # (x, y, x_vel, y_vel)
        
        # Check state is valid
        self.assertIn(self.env.state, self.env.starting_positions)
        self.assertEqual(self.env.velocity, (0, 0))
        self.assertEqual(self.env.t, 0)
        
        # Check observation matches state
        self.assertEqual(obs, (*self.env.state, *self.env.velocity))
    
    def test_step_valid_actions(self):
        """Test step function with valid actions"""
        self.env.reset()
        
        # Test all valid actions for current state
        valid_actions = self.env.get_valid_actions()
        for action in valid_actions[:3]:  # Test first 3 to save time
            env_copy = RaceTrack(map_str='a', max_velocity=5, max_episode_length=100)
            env_copy.reset(seed=42)  # Same initial state
            
            obs, reward, terminated, truncated, info = env_copy.step(action)
            
            # Check return types
            self.assertIsInstance(obs, tuple)
            self.assertIsInstance(reward, (int, float))
            self.assertIsInstance(terminated, bool)
            self.assertIsInstance(truncated, bool)
            self.assertIsInstance(info, dict)
            
            # Check reward values
            self.assertIn(reward, [-1, 0])  # intermediate or terminal reward
    
    def test_step_invalid_actions(self):
        """Test step function rejects invalid actions"""
        self.env.reset()
        
        # Test invalid action types
        with self.assertRaises(ValueError):
            self.env.step("invalid")
        
        with self.assertRaises(ValueError):
            self.env.step(3.14)
        
        # Test out of range actions
        with self.assertRaises(ValueError):
            self.env.step(-1)
        
        with self.assertRaises(ValueError):
            self.env.step(self.env.nA)
    
    def test_truncation_logic(self):
        """Test episode truncation works correctly"""
        env = RaceTrack(map_str='a', max_velocity=5, max_episode_length=5)  # Short episodes
        env.reset()
        
        step_count = 0
        terminated = False
        truncated = False
        
        while not terminated and not truncated and step_count < 10:
            valid_actions = env.get_valid_actions()
            action = np.random.choice(valid_actions)
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1
        
        # Should truncate at max_episode_length steps
        self.assertTrue(truncated or terminated or step_count < 10)
        if truncated:
            self.assertEqual(env.t, 5)
    
    def test_different_maps(self):
        """Test environment works with different maps"""
        env_a = RaceTrack(map_str='a')
        env_b = RaceTrack(map_str='b')
        
        # Maps should be different
        self.assertFalse(np.array_equal(env_a.map, env_b.map))
        
        # Both should have valid starting and terminal positions
        self.assertGreater(len(env_a.starting_positions), 0)
        self.assertGreater(len(env_b.starting_positions), 0)
        self.assertGreater(len(env_a.terminal_positions), 0)
        self.assertGreater(len(env_b.terminal_positions), 0)


class TestRaceTrackMCISAgent(unittest.TestCase):
    """Test cases for the RaceTrackMCISAgent"""
    
    def setUp(self):
        """Set up test agent before each test"""
        self.env = RaceTrack(map_str='a', max_velocity=3, max_episode_length=50)  # Smaller for faster tests
        self.agent = RaceTrackMCISAgent(self.env, epsilon=0.1, num_episodes=10)
    
    def test_agent_initialization(self):
        """Test agent initialization"""
        self.assertEqual(self.agent.epsilon, 0.1)
        self.assertEqual(self.agent.gamma, 1)
        self.assertEqual(self.agent.num_episodes, 10)
        
        # Check Q-values and counts are initialized
        self.assertIsInstance(self.agent.q, dict)
        self.assertIsInstance(self.agent.c, dict)
        self.assertIsInstance(self.agent.pi, dict)
        
        # Check all observation states have Q-values only for valid actions
        for state in self.env.observation_space[:10]:  # Check first 10 states
            self.assertIn(state, self.agent.q)
            self.assertIn(state, self.agent.c)
            self.assertIn(state, self.agent.pi)
            
            valid_actions = self.env.get_valid_actions(state)
            
            # Q-values should only exist for valid actions
            self.assertEqual(set(self.agent.q[state].keys()), set(valid_actions))
            self.assertEqual(set(self.agent.c[state].keys()), set(valid_actions))
            
            # Policy should be a valid action
            self.assertIn(self.agent.pi[state], valid_actions)
    
    def test_get_action(self):
        """Test action selection"""
        test_state = self.env.observation_space[0]
        valid_actions = self.env.get_valid_actions(test_state)
        
        # Test multiple action selections
        for _ in range(20):
            action = self.agent.get_action(test_state)
            self.assertIn(action, valid_actions)
            self.assertIsInstance(action, (int, np.integer))
    
    def test_epsilon_greedy_behavior(self):
        """Test epsilon-greedy action selection behavior"""
        test_state = self.env.observation_space[0]
        valid_actions = self.env.get_valid_actions(test_state)
        
        # Set Q-values to make one action clearly better
        best_action = valid_actions[0]
        for action in valid_actions:
            self.agent.q[test_state][action] = 0.0
        self.agent.q[test_state][best_action] = 10.0
        
        # With epsilon=0, should always choose best action
        agent_greedy = RaceTrackMCISAgent(self.env, epsilon=0.0, num_episodes=1)
        agent_greedy.q[test_state] = self.agent.q[test_state].copy()
        
        for _ in range(10):
            action = agent_greedy.get_action(test_state)
            self.assertEqual(action, best_action)
    
    def test_update_single_episode(self):
        """Test single episode update"""
        initial_q = {state: dict(self.agent.q[state]) for state in list(self.agent.q.keys())[:5]}
        
        # Run one update
        self.agent.update()
        
        # Check that some Q-values or counts changed (agent learned something)
        # Note: Due to exploration, we can't guarantee specific states were visited
        total_counts = sum(sum(self.agent.c[state].values()) for state in self.agent.c)
        self.assertGreater(total_counts, 0)
    
    def test_run_policy(self):
        """Test full training run"""
        agent = RaceTrackMCISAgent(self.env, epsilon=0.1, num_episodes=5)
        
        # Should complete without errors
        agent.run_policy()
        
        # Check that training occurred (some states were visited)
        total_visits = sum(sum(agent.c[state].values()) for state in agent.c)
        self.assertGreater(total_visits, 0)
    
    def test_generate_episode_with_policy(self):
        """Test policy episode generation"""
        # Train for a few episodes first
        self.agent.num_episodes = 5
        self.agent.run_policy()
        
        # Generate episode with learned policy (no rendering)
        steps, reward = self.agent.generate_episode_with_policy(render_mode=None, delay=0)
        
        self.assertIsInstance(steps, int)
        self.assertIsInstance(reward, (int, float))
        self.assertGreater(steps, 0)
        self.assertLessEqual(steps, self.env.max_episode_length)
    
    def test_importance_sampling_weights(self):
        """Test importance sampling weight calculation"""
        # This is tested indirectly through the update mechanism
        # We ensure it doesn't crash and produces reasonable results
        agent = RaceTrackMCISAgent(self.env, epsilon=0.1, num_episodes=3)
        
        # Should complete without mathematical errors (division by zero, etc.)
        agent.run_policy()
        
        # Check that counts and Q-values are reasonable
        for state in list(agent.c.keys())[:5]:
            for action in agent.c[state]:
                self.assertGreaterEqual(agent.c[state][action], 0)
                self.assertIsInstance(agent.q[state][action], (int, float))
                self.assertFalse(np.isnan(agent.q[state][action]))
                self.assertFalse(np.isinf(agent.q[state][action]))


class TestIntegration(unittest.TestCase):
    """Integration tests for environment and agent together"""
    
    def test_full_training_cycle(self):
        """Test complete training and evaluation cycle"""
        env = RaceTrack(map_str='a', max_velocity=3, max_episode_length=20)
        agent = RaceTrackMCISAgent(env, epsilon=0.1, num_episodes=10)
        
        # Training should complete without errors
        agent.run_policy()
        
        # Policy evaluation should work
        steps, reward = agent.generate_episode_with_policy(render_mode=None, delay=0)
        
        self.assertIsInstance(steps, int)
        self.assertIsInstance(reward, (int, float))
    
    def test_different_environment_configurations(self):
        """Test agent works with different environment configurations"""
        configs = [
            {'map_str': 'a', 'max_velocity': 3, 'max_episode_length': 20},
            {'map_str': 'b', 'max_velocity': 4, 'max_episode_length': 30},
        ]
        
        for config in configs:
            env = RaceTrack(**config)
            agent = RaceTrackMCISAgent(env, num_episodes=3)
            
            # Should initialize and run without errors
            agent.run_policy()
            
            # Basic sanity checks
            self.assertGreater(len(agent.q), 0)
            self.assertGreater(len(agent.c), 0)


if __name__ == '__main__':
    # Set random seed for reproducible tests
    np.random.seed(42)
    
    # Run tests with verbose output
    unittest.main(verbosity=2)
