import pytest

from pokerbot.games.base import Game


class TinyGame(Game):
    """Smallest possible game: one chance flip, then it's over."""

    def initial_state(self):
        return ()

    def is_terminal(self, state):
        return len(state) == 1

    def is_chance_node(self, state):
        return len(state) == 0

    def chance_outcomes(self, state):
        return [("heads", 0.5), ("tails", 0.5)]

    def current_player(self, state):
        return 0

    def legal_actions(self, state):
        return []

    def next_state(self, state, action):
        return state + (action,)

    def utility(self, state, player):
        return 1.0 if state[0] == "heads" else -1.0

    def infoset_key(self, state):
        return ""


def test_game_is_abstract():
    with pytest.raises(TypeError):
        Game()


def test_complete_subclass_can_be_created():
    game = TinyGame()
    assert game.num_players == 2
    assert game.is_chance_node(game.initial_state())
