import numpy as np 


class BlackJack:
    def __init__(self) -> None:

        self.dealer = 0 
        self.dealer_visible = 0
        self.dealer_usable = 0
        self.dealer_bust = 0 
        self.player = 0 
        self.player_usable = 0 
        self.player_bust = 0 

        # Card categories and values (Face aggregates 10/J/Q/K)
        self.cards = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'Face']
        self.card_values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=int)
        # Initial counts per category for a single deck: 4 of each 2-9 and A, 16 face cards
        self.initial_counts = np.array([4, 4, 4, 4, 4, 4, 4, 4, 4, 16], dtype=int)
        self.card_to_index = {c: i for i, c in enumerate(self.cards)}
        self.ace_idx = self.card_to_index['A']
    
    def new_game(self): 
        draw = self.draw_cards(num_cards=4)
        player_idxs = draw[:2]
        dealer_visible_idx = draw[2]
        dealer_hidden_idx = draw[3]

        # Evaluate hands with Ace logic first
        self.player, self.player_usable, self.player_bust = self.evaluate_hand(player_idxs)
        self.dealer, self.dealer_usable, self.dealer_bust = self.evaluate_hand(np.array([dealer_visible_idx, dealer_hidden_idx]))
        self.dealer_visible = self.cards[dealer_visible_idx]

        if self.player_bust or self.dealer_bust: 
            # not a valid episode 
            self.reset() 
            self.new_game() 

    def draw_cards(self, num_cards): 
        deck_indices = np.repeat(np.arange(len(self.cards)), self.remaining_counts)
    
        draw = np.random.choice(deck_indices, size=num_cards, replace=False)

        # Update remaining counts to reflect drawn cards
        for idx in draw:
            self.remaining_counts[idx] -= 1
        return draw


    def get_card_probabilities(self) -> np.ndarray:
        """Return current draw probabilities for each category in the same order as self.cards."""
        total = int(self.remaining_counts.sum())
        if total == 0:
            return np.zeros_like(self.remaining_counts, dtype=float)
        return self.remaining_counts / total

    def get_prob_of(self, card: str) -> float:
        """Return the current probability of drawing a given card category by name."""
        idx = self.card_to_index[card]
        probs = self.get_card_probabilities()
        return float(probs[idx])

    def evaluate_hand(self, card_indices: np.ndarray) -> tuple[int, int, int]:
        """Compute hand total with Ace logic and bust status.

        Returns (total, usable_ace, is_bust) where:
        - total uses Ace as 11 if it helps (exactly one Ace elevated), else as 1
        - usable_ace is 1 if an Ace is counted as 11, else 0
        - is_bust is 1 if total > 21, else 0
        """
        if not isinstance(card_indices, np.ndarray):
            card_indices = np.asarray(card_indices)

        num_aces = int(np.sum(card_indices == self.ace_idx))

        # Base total: count all Aces as 1 initially
        total = int(self.card_values[card_indices].sum())
        usable_ace = 0

        # If there is at least one Ace and we can add 10 without busting, make one Ace usable (11 instead of 1)
        if num_aces > 0 and total + 10 <= 21:
            total += 10
            usable_ace = 1

        is_bust = 1 if total > 21 else 0
        return total, usable_ace, is_bust

    
    def reset(self): 
        self.dealer = 0 
        self.dealer_visible = 0
        self.dealer_usable = 0
        self.dealer_bust = 0 
        self.player = 0 
        self.player_usable = 0 
        self.player_bust = 0 
        self.remaining_counts = self.initial_counts.copy()


