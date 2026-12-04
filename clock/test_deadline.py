import unittest
from unittest.mock import Mock, patch

from match import timed_move


class Deadline(unittest.TestCase):
    def test_move_before_deadline(self):
        engine = Mock()
        engine.wait.return_value = ("bestmove a3a4", "info depth 5 nodes 123 time 3")
        with patch("match.time.monotonic_ns", side_effect=[1000, 6000]):
            move, timing = timed_move(engine, [], "wtime 1 btime 1 winc 0 binc 0", 5001)
        self.assertEqual(move, "a3a4")
        self.assertEqual(timing["elapsed_ns"], 5000)
        self.assertEqual(timing["nodes"], 123)

    def test_reply_exactly_at_deadline(self):
        engine = Mock()
        engine.wait.return_value = ("bestmove a3a4", "")
        with patch("match.time.monotonic_ns", side_effect=[1000, 6000]):
            move, timing = timed_move(engine, [], "wtime 1 btime 1 winc 0 binc 0", 5000)
        self.assertIsNone(move)
        self.assertEqual(timing["elapsed_ns"], 5000)

    def test_no_reply(self):
        engine = Mock()
        engine.wait.side_effect = TimeoutError()
        with patch("match.time.monotonic_ns", side_effect=[1000, 6500]):
            move, timing = timed_move(engine, [], "wtime 1 btime 1 winc 0 binc 0", 5000)
        self.assertIsNone(move)
        self.assertEqual(timing["elapsed_ns"], 5500)


if __name__ == "__main__":
    unittest.main()
