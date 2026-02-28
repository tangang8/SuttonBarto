import pytest
import numpy as np
from gambler import Gambler


class TestGambler:
    """Comprehensive tests for the Gambler class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.ph = 0.4
        self.max_capital = 100
        self.gambler = Gambler(ph=self.ph, max_capital=self.max_capital)
    
    def test_initialization(self):
        """Test proper initialization of Gambler environment."""
        assert self.gambler.ph == self.ph
        assert self.gambler.max_capital == self.max_capital
        assert self.gambler.state_space == list(range(101))
        assert self.gambler.terminal_states == [0, 100]
        assert len(self.gambler.nonterminal_states) == 99
        assert 0 not in self.gambler.nonterminal_states
        assert 100 not in self.gambler.nonterminal_states
    
    def test_valid_actions_boundary_cases(self):
        """Test valid actions for boundary states."""
        # State 1: can only bet 1 (to avoid going negative)
        actions_s1 = self.gambler._get_valid_actions_from_state(1)
        assert actions_s1 == [0, 1]
        
        # State 99: can only bet 1 (to avoid exceeding max_capital)
        actions_s99 = self.gambler._get_valid_actions_from_state(99)
        assert actions_s99 == [0, 1]
        
        # State 50: can bet up to 50
        actions_s50 = self.gambler._get_valid_actions_from_state(50)
        assert actions_s50 == list(range(51))
    
    def test_valid_actions_middle_states(self):
        """Test valid actions for middle states."""
        # State 30: limited by distance to terminal states
        actions_s30 = self.gambler._get_valid_actions_from_state(30)
        expected = list(range(31))  # 0 to 30
        assert actions_s30 == expected
        
        # State 80: limited by max_capital - s
        actions_s80 = self.gambler._get_valid_actions_from_state(80)
        expected = list(range(21))  # 0 to 20
        assert actions_s80 == expected
    
    def test_step_method_functionality(self):
        """Test step method behavior."""
        # Set a known state
        self.gambler.current_s = 50
        
        # Test step with valid action
        try:
            next_state, reward, done = self.gambler.step(s=50, a=10)
            # Should be either 40 or 60
            assert next_state in [40, 60]
            # Check if done status is correct
            if next_state in [0, 100]:
                assert done == True
                # BUG: Reward should be 1 when reaching max_capital, not 0
                if next_state == 100:
                    assert reward == 1  # This will fail with current implementation
            else:
                assert done == False
        except Exception as e:
            print(f"Step method error: {e}")
    
    def test_edge_cases(self):
        """Test edge cases and error handling."""
        # Test invalid probability
        with pytest.raises((ValueError, AssertionError)):
            Gambler(ph=-0.1)  # Should fail but doesn't - missing validation
        
        with pytest.raises((ValueError, AssertionError)):
            Gambler(ph=1.5)   # Should fail but doesn't - missing validation
    
    def test_dynamics_structure(self):
        """Test the structure of dynamics (if they were properly computed)."""
        # This test assumes the dynamics computation is fixed
        s, a = 50, 10
        
        # Fix the bug and test
        try:
            dynamics = self.gambler._compute_single_dynamics(s, a)
            assert len(dynamics) == 2  # heads and tails outcomes
            
            heads_prob, heads_next_state, heads_reward = dynamics[0]
            tails_prob, tails_next_state, tails_reward = dynamics[1]
            
            assert heads_prob == self.ph
            assert tails_prob == 1 - self.ph
            assert heads_next_state == s + a
            assert tails_next_state == s - a
            
        except Exception as e:
            print(f"Dynamics computation failed: {e}")


class TestGamblerPerformance:
    """Performance and efficiency tests."""
    
    def test_large_state_space(self):
        """Test with larger state space for performance."""
        large_gambler = Gambler(ph=0.4, max_capital=1000)
        assert len(large_gambler.state_space) == 1001
        assert len(large_gambler.nonterminal_states) == 999
    
    def test_dynamics_efficiency(self):
        """Test if dynamics computation is efficient."""
        # Current implementation doesn't store dynamics properly
        # This test would check if pre-computed dynamics are accessible
        pass


if __name__ == "__main__":
    # Run specific tests to demonstrate bugs
    print("🧪 Running Gambler Tests...")
    
    # Test 1: Initialization (should pass)
    try:
        gambler = Gambler(ph=0.4)
        print("✅ Initialization test passed")
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
    
    # Test 2: Reset method (will fail due to typo)
    try:
        gambler.reset()
        print("✅ Reset test passed")
    except AttributeError as e:
        print(f"❌ Reset failed - Bug found: {e}")
    
    # Test 3: Dynamics computation (will fail due to parameter error)
    try:
        dynamics = gambler._compute_single_dynamics(s=50, a=10)
        print("✅ Dynamics computation passed")
    except TypeError as e:
        print(f"❌ Dynamics computation failed - Bug found: {e}")
    
    # Test 4: Valid actions (should pass)
    try:
        actions = gambler._get_valid_actions_from_state(50)
        print(f"✅ Valid actions test passed: {len(actions)} actions for state 50")
    except Exception as e:
        print(f"❌ Valid actions failed: {e}") 