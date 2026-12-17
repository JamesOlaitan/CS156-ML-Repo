"""Focused tests for prospective clocks, ratings, and legal board replay."""

from collections import Counter
import unittest

from data_pipeline import (
    TEST_START, TRAIN_END, add_prior_ratings, cell_of, chess, evenly_spaced, position_rows,
)


PGN = """[Event "Clock audit"]
[White "Example"]
[Black "Opponent"]
[Result "*"]
[UTCDate "2026.07.01"]
[UTCTime "01:00:00"]

1. e4 {[%clk 0:01:00.8]} e5 {[%clk 0:00:58.6]}
2. Nf3 {[%clk 0:01:00.0]} Nc6 {[%clk 0:00:58.1]}
3. Bb5 {[%clk 0:00:59.4]} a6 {[%clk 0:00:56.9]}
4. Ba4 {[%clk 0:00:59.0]} Nf6 {[%clk 0:00:55.8]}
5. O-O {[%clk 0:00:58.2]} Be7 {[%clk 0:00:54.1]}
6. Re1 {[%clk 0:00:57.0]} b5 {[%clk 0:00:52.0]}
7. Bb3 d6 {[%clk 0:00:50.2]}
8. c3 {[%clk 0:00:55.0]} O-O {[%clk 0:00:50.3]} *
"""


def example_game(color):
    return {
        "url": "https://www.chess.com/game/live/1",
        "pgn": PGN, "time_control": "60+1", "player_side": color, "time_class": "bullet",
        "start_time": 1782867600, "end_time": 1782867660, "split": "train",
        "player_elo": None, "opponent_elo": None,
        "player_elo_source_game": None, "opponent_elo_source_game": None,
    }


class ProspectiveDataTest(unittest.TestCase):
    def test_white_clocks_and_missing_annotation(self):
        rows = [candidate.row for candidate in position_rows(example_game("white"), Counter())]
        sixth, seventh, eighth = rows
        self.assertEqual((sixth["ply"], sixth["move_san"], sixth["move_uci"]), (10, "Re1", "f1e1"))
        self.assertEqual(sixth["pre_clock_seconds"], 58.2)
        self.assertEqual(sixth["opponent_pre_clock_seconds"], 54.1)
        self.assertEqual(sixth["post_clock_seconds"], 57.0)
        self.assertAlmostEqual(sixth["thinking_time_seconds"], 2.2)
        self.assertEqual(seventh["pre_clock_seconds"], 57.0)
        self.assertIsNone(seventh["post_clock_seconds"])
        self.assertIsNone(eighth["pre_clock_seconds"])
        self.assertIsNone(eighth["thinking_time_seconds"])
        self.assertEqual(eighth["opponent_pre_clock_seconds"], 50.2)

    def test_black_clocks_and_board_transitions(self):
        candidate = position_rows(example_game("black"), Counter())[0]
        sixth = candidate.row
        self.assertEqual((sixth["ply"], sixth["move_san"], sixth["move_uci"]), (11, "b5", "b7b5"))
        self.assertEqual(sixth["pre_clock_seconds"], 54.1)
        self.assertEqual(sixth["opponent_pre_clock_seconds"], 57.0)
        self.assertAlmostEqual(sixth["thinking_time_seconds"], 3.1)
        self.assertEqual(candidate.board.turn, chess.BLACK)
        self.assertEqual(candidate.board.piece_at(chess.F1), None)
        self.assertEqual(candidate.board.piece_at(chess.E1), chess.Piece(chess.ROOK, chess.WHITE))
        candidate.board.push(candidate.move)
        self.assertEqual(candidate.board.fen(), sixth["post_fen"])

    def test_ratings_only_from_earlier_completions(self):
        def rating_game(url, start, end, white, black, fmt="bullet"):
            pgn = PGN.replace("01:00:00", start)
            return {
                "url": url, "pgn": pgn, "time_class": fmt, "player_side": "white",
                "end_time": end, "white": {"username": "example", "rating": white},
                "black": {"username": "opponent", "rating": black},
            }
        first = rating_game("1", "00:55:00", 1782867360, 1100, 1200)
        other = rating_game("2", "00:56:00", 1782867430, 1600, 1500, fmt="rapid")
        simultaneous = rating_game("3", "00:58:00", 1782867600, 1110, 1190)
        fourth = rating_game("4", "01:00:00", 1782867660, 1120, 1180)
        add_prior_ratings([first, other, simultaneous, fourth])
        self.assertIsNone(first["player_elo"])
        self.assertEqual(fourth["player_elo"], 1100)
        self.assertEqual(fourth["opponent_elo"], 1200)
        self.assertEqual(fourth["player_elo_source_game"], "1")
        self.assertEqual(fourth["opponent_elo_source_game"], "1")

    def test_chronological_boundaries_and_sampling(self):
        self.assertEqual(cell_of(TRAIN_END - 1), "train")
        self.assertEqual(cell_of(TRAIN_END), "validation")
        self.assertEqual(cell_of(TEST_START - 1), "validation")
        self.assertEqual(cell_of(TEST_START), "test")
        self.assertEqual(evenly_spaced(list(range(9)), 3), [0, 4, 8])
        self.assertEqual(evenly_spaced(list(range(3)), 8), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
