"""Training mode: Elo estimate, weight tuning and training sessions
(REQ-013, covers REQ-010/011/012). A fake external engine replaces Stockfish."""

import random

import chess
import pytest

from chesscore import engine, train
from chesscore.engine import DEFAULT_WEIGHTS
from chesscore.storage import STARTING_RATING, Storage


class FakeExternal:
    """Plays the first legal move, so games are quick and repeatable."""

    name = "Fake"

    def play(self, board):
        return next(iter(board.legal_moves))


@pytest.fixture
def storage(tmp_path):
    return Storage(str(tmp_path / "data"))


def quick_games(monkeypatch, max_moves=3):
    """Make training games short: depth 1 and only a few moves."""
    monkeypatch.setattr(train, "MAX_MOVES", max_moves)


# --- Engine weights -----------------------------------------------------------


def test_play_training_game_records_game_and_stats(storage, monkeypatch):
    quick_games(monkeypatch)
    game, score, stats = train.play_training_game(
        storage, FakeExternal(), 1500, chess.WHITE, depth=1)
    assert game["id"] == 1
    assert game["white"] == "ChessCore v1" and game["black"] == "Fake"
    assert game["result"] == "1/2-1/2"          # stopped after MAX_MOVES
    assert len(game["moves"]) == 6
    assert game["opponent_rating"] == 1500 and game["depth"] == 1
    assert "pgn" in game                        # game 1 is saved as PGN
    assert score == 0.5
    assert stats["games"] == stats["draws"] == 1
    assert stats["rating"] == pytest.approx(train.update_rating(STARTING_RATING, 1500, 0.5), abs=0.1)
    assert storage.games()[0]["moves"] == game["moves"]
    assert storage.version_stats(1) == stats


def test_play_training_game_as_black(storage, monkeypatch):
    quick_games(monkeypatch)
    game, _, _ = train.play_training_game(storage, FakeExternal(), 1500, chess.BLACK, 1)
    assert game["white"] == "Fake" and game["black"] == "ChessCore v1"


def test_win_and_loss_are_counted(storage, monkeypatch):
    # ChessCore (Black) delivers Fool's mate: a win.
    white = iter(["f2f3", "g2g4"])
    black = iter(["e7e5", "d8h4"])

    class Scripted:
        name = "Scripted"

        def play(self, board):
            return chess.Move.from_uci(next(white))

    monkeypatch.setattr(train, "play_match_game",
                        lambda ext, color, depth, max_moves: _scripted_board(ext, black))
    _, score, stats = train.play_training_game(storage, Scripted(), 1500, chess.BLACK, 1)
    assert score == 1
    assert (stats["wins"], stats["draws"], stats["losses"]) == (1, 0, 0)
    assert stats["rating"] > STARTING_RATING


def _scripted_board(external, black_moves):
    board = chess.Board()
    while not board.is_game_over():
        if board.turn == chess.WHITE:
            board.push(external.play(board))
        else:
            board.push_uci(next(black_moves))
    return board


def test_train_session_summary_and_pgn_sampling(storage, monkeypatch, tmp_path):
    quick_games(monkeypatch, max_moves=2)
    calls = []
    summary = train.train(storage, FakeExternal(), 1400, games=12, depth=1,
                          on_game=lambda *args: calls.append(args))
    assert [number for number, *_ in calls] == list(range(1, 13))
    games = storage.games()
    assert len(games) == 12
    # Colours alternate, ChessCore starts with White.
    assert games[0]["white"].startswith("ChessCore") and games[1]["black"].startswith("ChessCore")
    assert [game["id"] for _, game, _, _ in calls if "pgn" in game] == [1, 11]
    assert sorted(p.name for p in (tmp_path / "data" / "pgn").iterdir()) == [
        "game_0001.pgn", "game_0011.pgn"]
    assert summary["draws"] == 12 and summary["wins"] == summary["losses"] == 0
    assert summary["version"] == 1
    assert summary["rating"] == storage.version_stats(1)["rating"]
    # Too few positions to tune yet.
    assert summary["error_before"] is None and summary["new_version"] is None
    assert storage.current_version()["version"] == 1


def test_train_creates_new_version_when_tuning_helps(storage, monkeypatch):
    quick_games(monkeypatch, max_moves=8)
    monkeypatch.setattr(train, "MIN_POSITIONS", 1)
    tuned = {**DEFAULT_WEIGHTS, "knight": 330}
    monkeypatch.setattr(train, "tune_weights", lambda positions, weights: (tuned, 0.2, 0.1))
    summary = train.train(storage, FakeExternal(), 1400, games=10, depth=1)
    assert summary["new_version"]["version"] == 2
    assert storage.current_version()["weights"] == tuned
    assert engine.get_weights() == tuned
    assert summary["old_weights"] == DEFAULT_WEIGHTS
    # The new version starts from the old version's rating.
    assert storage.version_stats(2)["rating"] == summary["rating"]


def test_train_keeps_version_when_tuning_does_not_help(storage, monkeypatch):
    quick_games(monkeypatch, max_moves=8)
    monkeypatch.setattr(train, "MIN_POSITIONS", 1)
    monkeypatch.setattr(train, "tune_weights",
                        lambda positions, weights: (dict(weights), 0.2, 0.2))
    summary = train.train(storage, FakeExternal(), 1400, games=10, depth=1)
    assert summary["error_before"] == summary["error_after"] == 0.2
    assert summary["new_version"] is None
    assert len(storage.versions()) == 1


def test_train_uses_current_version_weights(storage, monkeypatch):
    quick_games(monkeypatch, max_moves=1)
    tuned = {**DEFAULT_WEIGHTS, "rook": 520}
    storage.add_version(tuned)
    train.train(storage, FakeExternal(), 1400, games=1, depth=1)
    assert engine.get_weights() == tuned
    assert storage.games()[0]["white"] == "ChessCore v2"


# --- New evaluation terms -----------------------------------------------------


class FakeAnalyser:
    """Stands in for the full-strength engine that grades positions: scores
    every position as a 50-centipawn edge for White and records the depth."""

    def __init__(self):
        self.depths = []

    def evaluate(self, board, depth=None):
        self.depths.append(depth)
        return 50


def test_train_with_analyser_grades_self_play_and_tunes_on_it(storage, monkeypatch):
    quick_games(monkeypatch, max_moves=8)
    monkeypatch.setattr(train, "MIN_POSITIONS", 1)
    seen = []

    def fake_tune(positions, weights):
        seen.extend(positions)
        return dict(weights), 0.2, 0.2

    monkeypatch.setattr(train, "tune_weights", fake_tune)
    grading = []
    summary = train.train(storage, FakeExternal(), 1400, games=3, depth=1,
                          rng=random.Random(2), analyser=FakeAnalyser(),
                          on_grading=grading.append)
    assert grading == [1, 2, 3]
    stored = storage.positions()
    assert stored and all(p["eval"] == 50 for p in stored)
    # Tuned on the graded positions, not on ChessCore's game results.
    assert len(seen) == len(stored) == summary["positions"]
    assert all(target == pytest.approx(train.win_probability(50)) for _, target in seen)


