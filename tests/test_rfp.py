"""Reverse futility pruning (REQ-013, covers REQ-005).

In a null-window node near the leaves, a static evaluation far enough above
beta returns at once. This is real pruning: the tests check exactly when it
fires and that it stays off where it would be unsafe.
"""

import chess
import chess.polyglot
import pytest

from chesscore import engine
from chesscore.engine import MATE_SCORE, RFP_MARGIN, RFP_MAX_DEPTH, evaluate, negamax

# White is a queen up and to move: far above any small beta.
WINNING = chess.Board("4k3/8/8/8/8/8/PPP5/1K1Q4 w - - 0 1")


def static(board):
    return evaluate(board) * engine.side_sign(board)


def searched_nodes(board, depth, alpha, beta):
    engine.clear_transposition_table()
    engine._nodes = 0
    score = negamax(board, depth, alpha, beta)
    return score, engine._nodes


def test_constants():
    assert RFP_MAX_DEPTH == 6 and RFP_MARGIN == 80


@pytest.mark.parametrize("depth", [1, 3, RFP_MAX_DEPTH])
def test_prunes_null_window_node_far_above_beta(depth):
    beta = static(WINNING) - RFP_MARGIN * depth
    score, nodes = searched_nodes(WINNING, depth, beta - 1, beta)
    assert score == static(WINNING) >= beta
    assert nodes == 1
    # Nothing is stored for a pruned node.
    assert chess.polyglot.zobrist_hash(WINNING) not in engine.TRANSPOSITION_TABLE


def test_no_pruning_when_margin_not_met():
    depth = 3
    beta = static(WINNING) - RFP_MARGIN * depth + 1
    _, nodes = searched_nodes(WINNING, depth, beta - 1, beta)
    assert nodes > 1


def test_no_pruning_in_pv_node():
    _, nodes = searched_nodes(WINNING, 2, -1000, 0)
    assert nodes > 1


def test_no_pruning_beyond_max_depth():
    depth = RFP_MAX_DEPTH + 1
    beta = static(WINNING) - RFP_MARGIN * depth - 1000
    _, nodes = searched_nodes(WINNING, depth, beta - 1, beta)
    assert nodes > 1


def test_no_pruning_in_check():
    # Still a queen up, but the rook on b8 gives check down the b-file.
    board = chess.Board("1r2k3/8/8/8/8/8/P1P5/1K1Q4 w - - 0 1")
    assert board.is_check()
    beta = static(board) - 2000
    _, nodes = searched_nodes(board, 2, beta - 1, beta)
    assert nodes > 1


@pytest.mark.parametrize("beta", [-MATE_SCORE, -MATE_SCORE - 5])
def test_no_pruning_near_mate_scores(beta):
    # abs(beta) >= MATE_SCORE: the window is about a mate, keep searching,
    # even though the static evaluation is far above beta.
    _, nodes = searched_nodes(WINNING, 2, beta - 1, beta)
    assert nodes > 1


def test_rfp_max_depth_zero_turns_it_off(monkeypatch):
    monkeypatch.setattr(engine, "RFP_MAX_DEPTH", 0)
    beta = static(WINNING) - 1000
    _, nodes = searched_nodes(WINNING, 2, beta - 1, beta)
    assert nodes > 1


def test_pruned_score_is_a_correct_fail_high():
    # The real score of the winning position is also above beta.
    beta = static(WINNING) - RFP_MARGIN * 2
    engine.clear_transposition_table()
    exact = negamax(WINNING, 2, -float("inf"), float("inf"))
    assert exact >= beta
    assert negamax(WINNING, 2, beta - 1, beta) >= beta


def test_search_still_finds_mates_with_pruning():
    # Back-rank mate: Ra8#. Black's extra material makes the static
    # evaluation misleading, so pruning must not hide the mate.
    board = chess.Board("6k1/5ppp/8/8/8/2q5/5PPP/R5K1 w - - 0 1")
    move, score = engine.find_best_move(board, 3)
    assert move.uci() == "a1a8"
    assert score >= MATE_SCORE
