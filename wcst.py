"""
Wisconsin Card Sorting Test (WCST) Data Generation Module

This module generates trials for the Wisconsin Card Sorting Test.
Each card is encoded with properties: color, shape, quantity.
Trials consist of 4 category cards + 1 trial card + separator + category label.
"""

import numpy as np
import random
from typing import List, Tuple, Dict, Optional
from enum import Enum

# Token definitions
CARD_TOKENS = list(range(64))  # 0-63: card indices
CATEGORY_TOKENS = list(range(64, 68))  # 64-67: C1, C2, C3, C4
SEP_TOKEN = 68  # separator token
EOS_TOKEN = 69  # end of sequence token

class Color(Enum):
    RED = 0
    BLUE = 1
    GREEN = 2
    YELLOW = 3

class Shape(Enum):
    CIRCLE = 0
    SQUARE = 1
    STAR = 2
    CROSS = 3

class Quantity(Enum):
    ONE = 0
    TWO = 1
    THREE = 2
    FOUR = 3

class SortingRule(Enum):
    COLOR = 0
    SHAPE = 1
    QUANTITY = 2

def encode_card(color: int, shape: int, quantity: int) -> int:
    """
    Encode a card with given properties into a single index.
    Ordering: color (outer) -> shape (middle) -> quantity (inner)
    
    Args:
        color: Color index (0-3)
        shape: Shape index (0-3) 
        quantity: Quantity index (0-3)
    
    Returns:
        Card index (0-63)
    """
    return color * 16 + shape * 4 + quantity

def decode_card(card_index: int) -> Tuple[int, int, int]:
    """
    Decode a card index into its color, shape, quantity properties.
    
    Args:
        card_index: Card index (0-63)
    
    Returns:
        Tuple of (color, shape, quantity) indices
    """
    color = card_index // 16
    shape = (card_index % 16) // 4
    quantity = card_index % 4
    return color, shape, quantity

def get_card_property(card_index: int, rule: SortingRule) -> int:
    """
    Get the relevant property of a card based on the sorting rule.
    
    Args:
        card_index: Card index (0-63)
        rule: Sorting rule to apply
    
    Returns:
        Property value (0-3) for the given rule
    """
    color, shape, quantity = decode_card(card_index)
    if rule == SortingRule.COLOR:
        return color
    elif rule == SortingRule.SHAPE:
        return shape
    elif rule == SortingRule.QUANTITY:
        return quantity
    else:
        raise ValueError(f"Unknown rule: {rule}")

def generate_category_cards() -> List[int]:
    """
    Generate 4 category cards that differ in all properties.
    This ensures each category represents a unique combination.
    
    Returns:
        List of 4 card indices
    """
    # Generate 4 cards that are maximally different
    category_cards = [
        encode_card(0, 0, 0),  # red circle 1
        encode_card(1, 1, 1),  # blue square 2  
        encode_card(2, 2, 2),  # green star 3
        encode_card(3, 3, 3),  # yellow cross 4
    ]
    return category_cards

def find_matching_category(trial_card: int, category_cards: List[int], rule: SortingRule) -> int:
    """
    Find which category the trial card belongs to under the given rule.
    
    Args:
        trial_card: Trial card index
        category_cards: List of 4 category card indices
        rule: Sorting rule to apply
    
    Returns:
        Category index (0-3) that the trial card matches
    """
    trial_property = get_card_property(trial_card, rule)
    
    for i, category_card in enumerate(category_cards):
        category_property = get_card_property(category_card, rule)
        if trial_property == category_property:
            return i
    
    # If no exact match, this shouldn't happen with proper category cards
    raise ValueError(f"No matching category found for trial card {trial_card} under rule {rule}")

def generate_trial(category_cards: Optional[List[int]] = None, 
                  rule: Optional[SortingRule] = None,
                  trial_card: Optional[int] = None) -> Tuple[List[int], int]:
    """
    Generate a single trial for the WCST.
    
    Args:
        category_cards: Optional preset category cards
        rule: Optional preset sorting rule
        trial_card: Optional preset trial card
    
    Returns:
        Tuple of (trial_sequence, correct_category)
        trial_sequence: [cat1, cat2, cat3, cat4, trial, sep]
        correct_category: category token (64-67)
    """
    if category_cards is None:
        category_cards = generate_category_cards()
    
    if rule is None:
        rule = random.choice(list(SortingRule))
    
    if trial_card is None:
        trial_card = random.randint(0, 63)
    
    # Find correct category
    category_idx = find_matching_category(trial_card, category_cards, rule)
    correct_category = CATEGORY_TOKENS[category_idx]
    
    # Build trial sequence
    trial_sequence = category_cards + [trial_card, SEP_TOKEN]
    
    return trial_sequence, correct_category

def generate_episode(num_trials: int, 
                    rule_changes: Optional[List[int]] = None,
                    category_cards: Optional[List[int]] = None) -> List[int]:
    """
    Generate an episode with multiple trials and potential rule changes.
    
    Args:
        num_trials: Number of trials in the episode
        rule_changes: List of trial indices where rule changes occur
        category_cards: Optional preset category cards for all trials
    
    Returns:
        Complete episode sequence with EOS tokens between trials
    """
    if category_cards is None:
        category_cards = generate_category_cards()
    
    if rule_changes is None:
        rule_changes = []
    
    episode = []
    current_rule = random.choice(list(SortingRule))
    
    for trial_idx in range(num_trials):
        # Check if rule should change
        if trial_idx in rule_changes:
            current_rule = random.choice(list(SortingRule))
        
        # Generate trial
        trial_sequence, correct_category = generate_trial(
            category_cards=category_cards,
            rule=current_rule
        )
        
        # Add trial to episode
        episode.extend(trial_sequence)
        episode.append(correct_category)
        episode.append(EOS_TOKEN)
    
    return episode

def create_dataset(num_episodes: int, 
                  trials_per_episode: int = 10,
                  rule_change_prob: float = 0.1) -> List[List[int]]:
    """
    Create a dataset of WCST episodes.
    
    Args:
        num_episodes: Number of episodes to generate
        trials_per_episode: Number of trials per episode
        rule_change_prob: Probability of rule change at each trial
    
    Returns:
        List of episodes, each episode is a list of tokens
    """
    dataset = []
    
    for _ in range(num_episodes):
        # Determine rule changes for this episode
        rule_changes = []
        for trial_idx in range(1, trials_per_episode):  # Start from trial 1
            if random.random() < rule_change_prob:
                rule_changes.append(trial_idx)
        
        episode = generate_episode(
            num_trials=trials_per_episode,
            rule_changes=rule_changes
        )
        dataset.append(episode)
    
    return dataset

def visualize_card(card_index: int) -> str:
    """
    Create a text representation of a card for debugging.
    
    Args:
        card_index: Card index (0-63)
    
    Returns:
        String description of the card
    """
    color, shape, quantity = decode_card(card_index)
    
    color_names = ["red", "blue", "green", "yellow"]
    shape_names = ["circle", "square", "star", "cross"]
    quantity_names = ["1", "2", "3", "4"]
    
    return f"{color_names[color]} {shape_names[shape]} x{quantity_names[quantity]}"

def visualize_trial(trial_sequence: List[int], correct_category: int) -> str:
    """
    Create a text representation of a trial for debugging.
    
    Args:
        trial_sequence: Trial sequence ending with SEP_TOKEN
        correct_category: Correct category token (64-67)
    
    Returns:
        String description of the trial
    """
    if len(trial_sequence) != 6 or trial_sequence[-1] != SEP_TOKEN:
        return "Invalid trial sequence"
    
    category_cards = trial_sequence[:4]
    trial_card = trial_sequence[4]
    
    result = "Category cards:\n"
    for i, card in enumerate(category_cards):
        result += f"  C{i+1}: {visualize_card(card)}\n"
    
    result += f"Trial card: {visualize_card(trial_card)}\n"
    result += f"Correct category: C{correct_category - 63}\n"
    
    return result

if __name__ == "__main__":
    # Test the implementation
    print("Testing WCST data generation...")
    
    # Test card encoding/decoding
    test_card = encode_card(1, 2, 3)  # blue star 4
    print(f"Encoded card: {test_card}")
    color, shape, quantity = decode_card(test_card)
    print(f"Decoded: color={color}, shape={shape}, quantity={quantity}")
    print(f"Visualization: {visualize_card(test_card)}")
    
    # Test trial generation
    print("\nGenerating a test trial:")
    trial_seq, correct_cat = generate_trial()
    print(visualize_trial(trial_seq, correct_cat))
    
    # Test episode generation
    print("\nGenerating a test episode:")
    episode = generate_episode(num_trials=3, rule_changes=[1])
    print(f"Episode length: {len(episode)}")
    print(f"Episode tokens: {episode}")