#!/usr/bin/env python3

"""
Comprehensive test suite for Jack's Car Rental Implementation
Combines validation, verification, and basic testing functionality

This test suite includes:
1. JacksCarRentalTester - Tests for the original environment
2. JacksCarRentalModifiedTester - Tests for the modified environment with:
   - Modified transfer fee structure (first positive transfer is free)
   - Overflow penalties for states exceeding overflow_limit

Usage:
    python test_comprehensive.py quick           # Quick test with small environment
    python test_comprehensive.py                 # Full test with original environment
    python test_comprehensive.py modified        # Test modified environment (small)
    python test_comprehensive.py modified_overflow # Test modified environment (large, with overflow)
    python test_comprehensive.py both            # Test both original and modified (small)
    python test_comprehensive.py all             # Test all configurations
"""

import numpy as np
import sys
import os
from collections import defaultdict
import random
import time

sys.path.append(os.path.dirname(__file__))
from jacks_car_rental import JacksCarRental, JacksCarRentalPolicyIterationAgent
from jacks_car_rental_modified import JacksCarRentalModified

class JacksCarRentalTester:
    """Comprehensive test suite for Jack's Car Rental"""
    
    def __init__(self, max_cars=5, max_transfers=2):
        """Initialize with test environment"""
        self.max_cars = max_cars
        self.max_transfers = max_transfers
        self.env = None
        self.agent = None
        
    def setup_environment(self):
        """Create test environment"""
        print(f"Setting up test environment ({self.max_cars}x{self.max_cars}, {self.max_transfers} transfers)...")
        self.env = JacksCarRental(max_cars=self.max_cars, max_transfers=self.max_transfers)
        print(f"✓ Environment created: {len(self.env.state_space)} states, {len(self.env.actions)} actions")
    
    # ===== BASIC FUNCTIONALITY TESTS =====
    
    def test_initialization(self):
        """Test basic environment initialization"""
        print("\n=== Testing Basic Initialization ===")
        
        # Check basic attributes
        assert self.env.max_cars == self.max_cars, f"max_cars mismatch"
        assert self.env.rental_fee == 10, f"rental_fee mismatch"
        assert self.env.transfer_fee == -2, f"transfer_fee mismatch"
        
        # Check actions dictionary structure
        expected_action_count = 2 * self.max_transfers + 1
        assert len(self.env.actions) == expected_action_count, f"Action count mismatch"
        
        # Check state space
        expected_state_count = (self.max_cars + 1) ** 2
        assert len(self.env.state_space) == expected_state_count, f"State count mismatch"
        assert (0, 0) in self.env.state_space, "Corner state missing"
        assert (self.max_cars, self.max_cars) in self.env.state_space, "Corner state missing"
        
        print("✓ Basic initialization passed")
    
    def test_probability_computation(self):
        """Test probability distributions"""
        print("\n=== Testing Probability Computation ===")
        
        # Check probability arrays exist
        assert hasattr(self.env, 'prob_requests1'), "Missing request probabilities"
        assert hasattr(self.env, 'prob_returns1'), "Missing return probabilities"
        
        # Check probability sums (should be close to 1 due to truncation)
        prob_sums = [
            np.sum(self.env.prob_requests1),
            np.sum(self.env.prob_requests2),
            np.sum(self.env.prob_returns1),
            np.sum(self.env.prob_returns2)
        ]
        
        for i, prob_sum in enumerate(prob_sums):
            assert 0.95 < prob_sum <= 1.0, f"Probability sum {i} = {prob_sum} (should be ~1.0)"
        
        print(f"✓ Probability sums: {[f'{p:.4f}' for p in prob_sums]}")
    
    def test_state_space_validity(self):
        """Test state space boundaries and validity"""
        print("\n=== Testing State Space Validity ===")
        
        # Check all expected states are present
        missing_states = []
        extra_states = []
        
        expected_states = [(i, j) for i in range(self.max_cars + 1) for j in range(self.max_cars + 1)]
        
        for state in expected_states:
            if state not in self.env.state_space:
                missing_states.append(state)
        
        for state in self.env.state_space:
            if state not in expected_states:
                extra_states.append(state)
        
        assert not missing_states, f"Missing states: {missing_states[:5]}"
        assert not extra_states, f"Extra states: {extra_states[:5]}"
        
        print("✓ State space boundaries correct")
    
    # ===== TRANSITION DYNAMICS TESTS =====
    
    def test_transition_validity(self):
        """Test that all transitions lead to valid states"""
        print("\n=== Testing Transition Validity ===")
        
        invalid_transitions = []
        total_transitions = 0
        
        for state in self.env.state_space:
            for action in self.env.actions:
                # Only check valid actions
                if self.env.check_valid_action(state, action):
                    transitions = self.env.p[state][action]
                    
                    for prob, next_state, reward in transitions:
                        total_transitions += 1
                        
                        # Check next state validity
                        if next_state not in self.env.state_space:
                            invalid_transitions.append((state, action, next_state))
                        
                        # Check for negative states
                        if next_state[0] < 0 or next_state[1] < 0:
                            invalid_transitions.append((state, action, next_state, "negative"))
                        
                        # Check for overflow states
                        if next_state[0] > self.max_cars or next_state[1] > self.max_cars:
                            invalid_transitions.append((state, action, next_state, "overflow"))
        
        assert not invalid_transitions, f"Found {len(invalid_transitions)} invalid transitions: {invalid_transitions[:3]}"
        print(f"✓ All {total_transitions} transitions lead to valid states")
    
    def test_probability_conservation(self):
        """Test that probabilities sum to 1 for each VALID state-action pair"""
        print("\n=== Testing Probability Conservation ===")
        
        failed_pairs = []
        valid_pairs = 0
        
        for state in self.env.state_space:
            for action in self.env.actions:
                # Only check valid actions
                if self.env.check_valid_action(state, action):
                    transitions = self.env.p[state][action]
                    total_prob = sum(prob for prob, _, _ in transitions)
                    valid_pairs += 1
                    
                    if abs(total_prob - 1.0) > 1e-6:
                        failed_pairs.append((state, action, total_prob))
        
        assert not failed_pairs, f"Found {len(failed_pairs)} invalid probability sums: {failed_pairs[:3]}"
        print(f"✓ All {valid_pairs} valid state-action pairs have properly normalized probabilities")
    
    def test_overflow_handling(self):
        """Test overflow state handling"""
        print("\n=== Testing Overflow Handling ===")
        
        test_cases = [
            ((2, 3), (2, 3)),  # Normal state
            ((self.max_cars + 1, 2), (self.max_cars, 2)),  # Overflow lot 1
            ((2, self.max_cars + 2), (2, self.max_cars)),  # Overflow lot 2
            ((self.max_cars + 1, self.max_cars + 1), (self.max_cars, self.max_cars)),  # Both overflow
        ]
        
        for input_state, expected_output in test_cases:
            actual_output = self.env._check_overflow_state(input_state)
            assert actual_output == expected_output, f"Overflow test failed: {input_state} → {actual_output}, expected {expected_output}"
        
        print("✓ Overflow handling correct")
    
    # ===== REWARD CALCULATION TESTS =====
    
    def test_reward_structure(self):
        """Test reward calculation structure"""
        print("\n=== Testing Reward Structure ===")
        
        # Sample some transitions and check reward reasonableness
        sample_states = random.sample(self.env.state_space, min(10, len(self.env.state_space)))
        reward_stats = []
        
        for state in sample_states:
            for action in random.sample(list(self.env.actions.keys()), min(3, len(self.env.actions))):
                if action in self.env.p[state]:
                    transitions = self.env.p[state][action]
                    
                    for prob, next_state, reward in transitions[:3]:  # Check first 3
                        reward_stats.append(reward)
                        
                        # Basic sanity checks
                        assert isinstance(reward, (int, float)), f"Reward not numeric: {reward}"
                        assert -50 <= reward <= 200, f"Reward out of reasonable range: {reward}"
        
        if reward_stats:
            print(f"✓ Analyzed {len(reward_stats)} rewards:")
            print(f"  Range: [{min(reward_stats):.1f}, {max(reward_stats):.1f}]")
            print(f"  Mean: {np.mean(reward_stats):.2f}")
    
    # ===== POLICY ITERATION TESTS =====
    
    def test_policy_iteration_basic(self):
        """Test basic policy iteration functionality"""
        print("\n=== Testing Policy Iteration Basic Functionality ===")
        
        self.agent = JacksCarRentalPolicyIterationAgent(env=self.env, gamma=0.9, theta=0.1)
        
        # Check initialization
        assert len(self.agent.v) == len(self.env.state_space), "Value function size mismatch"
        assert len(self.agent.pi) == len(self.env.state_space), "Policy size mismatch"
        
        # Check that all states have valid actions in policy
        for state in self.env.state_space:
            assert state in self.agent.pi, f"State {state} missing from policy"
            assert len(self.agent.pi[state]) > 0, f"State {state} has no valid actions"
            
            # Check probability sums
            total_prob = sum(self.agent.pi[state].values())
            assert abs(total_prob - 1.0) < 1e-6, f"Policy probabilities don't sum to 1 for state {state}"
        
        print("✓ Policy iteration agent initialized correctly")
    
    def test_policy_iteration_convergence(self):
        """Test that policy iteration converges"""
        print("\n=== Testing Policy Iteration Convergence ===")
        
        if self.agent is None:
            self.agent = JacksCarRentalPolicyIterationAgent(env=self.env, gamma=0.9, theta=0.1)
        
        initial_values = dict(self.agent.v)
        initial_policy = {s: dict(actions) for s, actions in self.agent.pi.items()}
        
        # Run a few iterations
        max_iterations = 5
        for iteration in range(max_iterations):
            old_optimal = self.agent.optimal
            
            self.agent.evaluate_policy()
            self.agent.improve_policy()
            
            if self.agent.optimal:
                print(f"✓ Policy converged after {iteration + 1} iterations")
                break
        
        # Check that values changed
        value_changes = sum(abs(self.agent.v[s] - initial_values[s]) for s in self.agent.v)
        assert value_changes > 0, "Values didn't change during policy iteration"
        
        print(f"✓ Total value change: {value_changes:.2f}")
    
    # ===== PERFORMANCE TESTS =====
    
    def test_performance(self):
        """Test performance characteristics"""
        print("\n=== Testing Performance ===")
        
        sizes = [(3, 1), (5, 2)]
        if self.max_cars <= 5:  # Only test current size if it's small
            sizes.append((self.max_cars, self.max_transfers))
        
        for max_cars, max_transfers in sizes:
            start_time = time.perf_counter()
            test_env = JacksCarRental(max_cars=max_cars, max_transfers=max_transfers)
            setup_time = time.perf_counter() - start_time
            
            state_count = len(test_env.state_space)
            action_count = len(test_env.actions)
            
            print(f"  Size {max_cars}x{max_cars}: {setup_time:.2f}s, {state_count} states, {action_count} actions")
    
    # ===== MAIN TEST RUNNER =====
    
    def run_all_tests(self):
        """Run all tests in logical order"""
        print("=" * 80)
        print("COMPREHENSIVE JACK'S CAR RENTAL TEST SUITE")
        print("=" * 80)
        
        try:
            # Setup
            self.setup_environment()
            
            # Basic functionality tests
            self.test_initialization()
            self.test_probability_computation()
            self.test_state_space_validity()
            
            # Transition dynamics tests
            self.test_transition_validity()
            self.test_probability_conservation()
            self.test_overflow_handling()
            
            # Reward tests
            self.test_reward_structure()
            
            # Policy iteration tests
            self.test_policy_iteration_basic()
            self.test_policy_iteration_convergence()
            
            # Performance tests
            self.test_performance()
            
            print("\n" + "=" * 80)
            print("🎉 ALL TESTS PASSED!")
            print("=" * 80)
            return True
            
        except Exception as e:
            print(f"\n❌ TEST FAILED: {e}")
            import traceback
            traceback.print_exc()
            print("=" * 80)
            return False

def quick_validation(max_cars=3, max_transfers=1):
    """Quick validation for development"""
    print("Running quick validation...")
    tester = JacksCarRentalTester(max_cars=max_cars, max_transfers=max_transfers)
    return tester.run_all_tests()

def full_validation(max_cars=5, max_transfers=2):
    """Full validation for thorough testing"""
    print("Running full validation...")
    tester = JacksCarRentalTester(max_cars=max_cars, max_transfers=max_transfers)
    return tester.run_all_tests()


class JacksCarRentalModifiedTester:
    """Test suite specifically for JacksCarRentalModified"""
    
    def __init__(self, max_cars=5, max_transfers=2, overflow_fee=-4, overflow_limit=10):
        """Initialize with test environment"""
        self.max_cars = max_cars
        self.max_transfers = max_transfers
        self.overflow_fee = overflow_fee
        self.overflow_limit = overflow_limit
        self.env = None
        self.agent = None
        
    def setup_environment(self):
        """Create test environment"""
        print(f"Setting up modified test environment ({self.max_cars}x{self.max_cars}, {self.max_transfers} transfers)...")
        self.env = JacksCarRentalModified(
            max_cars=self.max_cars, 
            max_transfers=self.max_transfers,
            overflow_fee=self.overflow_fee,
            overflow_limit=self.overflow_limit
        )
        print(f"✓ Modified environment created: {len(self.env.state_space)} states, {len(self.env.actions)} actions")
    
    def test_modified_initialization(self):
        """Test modified environment initialization"""
        print("\n=== Testing Modified Environment Initialization ===")
        
        # Check new attributes
        assert hasattr(self.env, 'overflow_fee'), "Missing overflow_fee attribute"
        assert hasattr(self.env, 'overflow_limit'), "Missing overflow_limit attribute"
        assert self.env.overflow_fee == self.overflow_fee, f"overflow_fee mismatch: {self.env.overflow_fee} != {self.overflow_fee}"
        assert self.env.overflow_limit == self.overflow_limit, f"overflow_limit mismatch: {self.env.overflow_limit} != {self.overflow_limit}"
        
        # Check inheritance works
        assert isinstance(self.env, JacksCarRental), "Modified environment should inherit from JacksCarRental"
        assert isinstance(self.env, JacksCarRentalModified), "Modified environment should be instance of JacksCarRentalModified"
        
        print("✓ Modified initialization passed")
    
    def test_modified_cache_key(self):
        """Test that modified environment has different cache key"""
        print("\n=== Testing Modified Cache Key ===")
        
        # Create original environment
        original_env = JacksCarRental(
            max_cars=self.max_cars, 
            max_transfers=self.max_transfers
        )
        
        # Check cache keys are different
        original_key = original_env._get_cache_key()
        modified_key = self.env._get_cache_key()
        
        assert original_key != modified_key, "Modified environment should have different cache key"
        print(f"✓ Cache keys are different: original={original_key[:8]}..., modified={modified_key[:8]}...")
    
    def test_modified_reward_computation(self):
        """Test the modified reward computation logic"""
        print("\n=== Testing Modified Reward Computation ===")
        
        test_cases = [
            # (current_state, req1, req2, a, expected_description)
            ((5, 5), 2, 3, 0, "Normal state, no transfer, no overflow"),
            ((5, 5), 2, 3, 1, "Normal state, positive transfer"),
            ((5, 5), 2, 3, -1, "Normal state, negative transfer"),
            ((15, 5), 2, 3, 0, "Location 1 over limit, no transfer"),
            ((5, 15), 2, 3, 0, "Location 2 over limit, no transfer"),
            ((15, 15), 2, 3, 0, "Both locations over limit, no transfer"),
            ((15, 15), 2, 3, 2, "Both locations over limit, positive transfer"),
        ]
        
        for current_state, req1, req2, a, description in test_cases:
            reward = self.env.compute_reward(current_state, req1, req2, a)
            
            # Calculate expected reward manually
            base_reward = self.env.rental_fee * (req1 + req2)
            
            # Transfer fee calculation (corrected logic)
            if a == 0:
                transfer_fee = 0
            elif a > 0:
                # Positive transfer (1→2): first car free, rest cost $2 each
                transfer_fee = self.env.transfer_fee * max(0, a - 1)
            else:
                # Negative transfer (2→1): all cars cost $2 each
                transfer_fee = self.env.transfer_fee * abs(a)
            
            # Overflow fee calculation
            overflow_count = (
                (current_state[0] > self.overflow_limit) + 
                (current_state[1] > self.overflow_limit)
            )
            overflow_fee = self.overflow_fee * overflow_count
            
            expected_reward = int(base_reward + transfer_fee + overflow_fee)
            
            assert reward == expected_reward, (
                f"Reward mismatch for {description}: "
                f"got {reward}, expected {expected_reward} "
                f"(base={base_reward}, transfer={transfer_fee}, overflow={overflow_fee})"
            )
            
            print(f"  ✓ {description}: reward={reward}")
        
        print("✓ Modified reward computation passed")
    
    def test_overflow_fee_logic(self):
        """Test specific overflow fee logic"""
        print("\n=== Testing Overflow Fee Logic ===")
        
        test_cases = [
            # (state, expected_overflow_multiplier, description)
            ((5, 5), 0, "No overflow"),
            ((15, 5), 1, "Location 1 overflow only"),
            ((5, 15), 1, "Location 2 overflow only"),
            ((15, 15), 2, "Both locations overflow"),
            ((self.overflow_limit, 5), 0, "Exactly at limit location 1"),
            ((5, self.overflow_limit), 0, "Exactly at limit location 2"),
            ((self.overflow_limit + 1, 5), 1, "Just over limit location 1"),
            ((5, self.overflow_limit + 1), 1, "Just over limit location 2"),
        ]
        
        for state, expected_multiplier, description in test_cases:
            # Test with dummy values
            reward = self.env.compute_reward(state, 1, 1, 0)
            
            # Extract just the overflow component
            base_reward = self.env.rental_fee * 2  # 1 + 1 requests
            expected_overflow = self.overflow_fee * expected_multiplier
            expected_total = int(base_reward + expected_overflow)
            
            assert reward == expected_total, (
                f"Overflow logic failed for {description}: "
                f"got {reward}, expected {expected_total} "
                f"(overflow component should be {expected_overflow})"
            )
            
            print(f"  ✓ {description}: multiplier={expected_multiplier}")
        
        print("✓ Overflow fee logic passed")
    
    def test_transfer_fee_modification(self):
        """Test the modified transfer fee logic"""
        print("\n=== Testing Transfer Fee Modification ===")
        
        # Create original environment for comparison
        original_env = JacksCarRental(
            max_cars=self.max_cars, 
            max_transfers=self.max_transfers
        )
        
        test_cases = [
            # (action, expected_original_fee, expected_modified_fee, description)
            (0, 0, 0, "No transfer"),
            (-1, -2, -2, "Negative transfer: -1"),
            (-2, -4, -4, "Negative transfer: -2"),
            (1, -2, 0, "Positive transfer: 1 (should be free in modified)"),
            (2, -4, -2, "Positive transfer: 2 (should be (2-1)*-2 = -2 in modified)"),
        ]
        
        state = (1, 1)  # Use a simple state
        req1, req2 = 1, 1  # Use simple requests
        
        for action, expected_orig_fee, expected_mod_fee, description in test_cases:
            if action in self.env.actions:
                # Calculate rewards
                original_reward = original_env.compute_reward(state, req1, req2, action)
                modified_reward = self.env.compute_reward(state, req1, req2, action)
                
                # Extract transfer fees
                base_reward = self.env.rental_fee * (req1 + req2)  # 20
                
                original_transfer_fee = original_reward - base_reward
                modified_transfer_fee = modified_reward - base_reward
                
                # Check original transfer fee
                assert original_transfer_fee == expected_orig_fee, (
                    f"Original transfer fee mismatch for {description}: "
                    f"got {original_transfer_fee}, expected {expected_orig_fee}"
                )
                
                # Check modified transfer fee
                assert modified_transfer_fee == expected_mod_fee, (
                    f"Modified transfer fee mismatch for {description}: "
                    f"got {modified_transfer_fee}, expected {expected_mod_fee}"
                )
                
                print(f"  ✓ {description}: original_fee={original_transfer_fee}, modified_fee={modified_transfer_fee}")
        
        print("✓ Transfer fee modification passed")
    
    def test_modified_dynamics_validity(self):
        """Test that modified dynamics are still valid"""
        print("\n=== Testing Modified Dynamics Validity ===")
        
        # Use the same tests as original but for modified environment
        invalid_transitions = []
        total_transitions = 0
        
        for state in self.env.state_space:
            for action in self.env.actions:
                if self.env.check_valid_action(state, action):
                    transitions = self.env.p[state][action]
                    
                    for prob, next_state, reward in transitions:
                        total_transitions += 1
                        
                        # Check next state validity
                        if next_state not in self.env.state_space:
                            invalid_transitions.append((state, action, next_state))
                        
                        # Check for negative states
                        if next_state[0] < 0 or next_state[1] < 0:
                            invalid_transitions.append((state, action, next_state, "negative"))
                        
                        # Check for overflow states
                        if next_state[0] > self.max_cars or next_state[1] > self.max_cars:
                            invalid_transitions.append((state, action, next_state, "overflow"))
        
        assert not invalid_transitions, f"Found {len(invalid_transitions)} invalid transitions: {invalid_transitions[:3]}"
        print(f"✓ All {total_transitions} modified transitions lead to valid states")
    
    def test_modified_probability_conservation(self):
        """Test that modified dynamics preserve probability conservation"""
        print("\n=== Testing Modified Probability Conservation ===")
        
        failed_pairs = []
        valid_pairs = 0
        
        for state in self.env.state_space:
            for action in self.env.actions:
                if self.env.check_valid_action(state, action):
                    transitions = self.env.p[state][action]
                    total_prob = sum(prob for prob, _, _ in transitions)
                    valid_pairs += 1
                    
                    if abs(total_prob - 1.0) > 1e-6:
                        failed_pairs.append((state, action, total_prob))
        
        assert not failed_pairs, f"Found {len(failed_pairs)} invalid probability sums: {failed_pairs[:3]}"
        print(f"✓ All {valid_pairs} modified state-action pairs have properly normalized probabilities")
    
    def test_reward_differences(self):
        """Test that modified rewards are actually different from original"""
        print("\n=== Testing Reward Differences ===")
        
        # Create original environment for comparison
        original_env = JacksCarRental(
            max_cars=self.max_cars, 
            max_transfers=self.max_transfers
        )
        
        differences_found = 0
        total_comparisons = 0
        
        # Sample states that should trigger differences
        # Use states that exceed overflow_limit and test transfer fee differences
        sample_states = []
        
        # Add states that exceed overflow limit (if any fit in our state space)
        for i in range(self.max_cars + 1):
            for j in range(self.max_cars + 1):
                if i > self.overflow_limit or j > self.overflow_limit:
                    sample_states.append((i, j))
        
        # If no overflow states possible, test transfer fee differences
        if not sample_states:
            sample_states = [(0, 0), (1, 1), (self.max_cars, self.max_cars)]
        
        sample_actions = list(self.env.actions.keys())
        
        for state in sample_states:
            for action in sample_actions:
                if self.env.check_valid_action(state, action):
                    # Sample some request/return combinations
                    for req1, req2 in [(1, 1), (2, 3)]:
                        original_reward = original_env.compute_reward(state, req1, req2, action)
                        modified_reward = self.env.compute_reward(state, req1, req2, action)
                        
                        total_comparisons += 1
                        if original_reward != modified_reward:
                            differences_found += 1
                            print(f"  Difference at state {state}, action {action}, reqs ({req1},{req2}): "
                                  f"original={original_reward}, modified={modified_reward}")
        
        print(f"✓ Found {differences_found} reward differences out of {total_comparisons} comparisons")
        
        # Test specific cases that should definitely show differences
        # Test positive transfer fee difference (action > 0)
        if 1 in self.env.actions:
            original_reward = original_env.compute_reward((1, 1), 1, 1, 1)
            modified_reward = self.env.compute_reward((1, 1), 1, 1, 1)
            if original_reward != modified_reward:
                differences_found += 1
                print(f"  Transfer fee difference: original={original_reward}, modified={modified_reward}")
        
        # We expect differences for positive transfers or overflow states
        if differences_found == 0:
            print("⚠️  Warning: No reward differences found - this may be expected if no overflow states exist in small test environment")
    
    def run_all_tests(self):
        """Run all modified environment tests"""
        print("=" * 80)
        print("COMPREHENSIVE JACK'S CAR RENTAL MODIFIED TEST SUITE")
        print("=" * 80)
        
        try:
            # Setup
            self.setup_environment()
            
            # Modified-specific tests
            self.test_modified_initialization()
            self.test_modified_cache_key()
            self.test_modified_reward_computation()
            self.test_overflow_fee_logic()
            self.test_transfer_fee_modification()
            
            # Dynamics validity tests
            self.test_modified_dynamics_validity()
            self.test_modified_probability_conservation()
            
            # Comparison tests
            self.test_reward_differences()
            
            print("\n" + "=" * 80)
            print("🎉 ALL MODIFIED TESTS PASSED!")
            print("=" * 80)
            return True
            
        except Exception as e:
            print(f"\n❌ MODIFIED TEST FAILED: {e}")
            import traceback
            traceback.print_exc()
            print("=" * 80)
            return False


def test_modified_environment(max_cars=3, max_transfers=1):
    """Test the modified environment"""
    print("Running modified environment tests...")
    tester = JacksCarRentalModifiedTester(max_cars=max_cars, max_transfers=max_transfers)
    return tester.run_all_tests()


def test_modified_environment_with_overflow(max_cars=15, max_transfers=2, overflow_limit=10):
    """Test the modified environment with overflow conditions"""
    print("Running modified environment tests with overflow conditions...")
    tester = JacksCarRentalModifiedTester(
        max_cars=max_cars, 
        max_transfers=max_transfers, 
        overflow_limit=overflow_limit
    )
    return tester.run_all_tests()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "quick":
            quick_validation()
        elif sys.argv[1] == "modified":
            test_modified_environment()
        elif sys.argv[1] == "modified_overflow":
            test_modified_environment_with_overflow()
        elif sys.argv[1] == "both":
            print("Testing original environment...")
            quick_validation()
            print("\n" + "="*50 + "\n")
            print("Testing modified environment...")
            test_modified_environment()
        elif sys.argv[1] == "all":
            print("Testing original environment...")
            quick_validation()
            print("\n" + "="*50 + "\n")
            print("Testing modified environment...")
            test_modified_environment()
            print("\n" + "="*50 + "\n")
            print("Testing modified environment with overflow...")
            test_modified_environment_with_overflow()
    else:
        full_validation() 