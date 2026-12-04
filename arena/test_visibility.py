"""A public dark-cannon reveal with a dark capture visible only to its capturer."""
import unittest

from match import Color, LIB, NativeGame, NativeRules, Setup, apply, square


class CaptureVisibility(unittest.TestCase):
    def test_dark_on_dark(self):
        truth = list(Setup.from_seed(387532).board)
        attacker = truth[square("b2")].code(reveal=True)
        victim = truth[square("b9")].code(reveal=True)
        public = "".join(p.code() if p else "." for p in truth)
        history = {side: [] for side in Color}
        with NativeGame(NativeRules(LIB), public, Color.RED) as game:
            # Black's cannon at b7 is the only screen between b2 and b9.
            apply(truth, game, history, "b2b9", Color.RED)
            self.assertEqual(history[Color.RED], ["b2b9" + attacker + victim])
            self.assertEqual(history[Color.BLACK], ["b2b9" + attacker])
            self.assertEqual(game.snapshot().board[square("b9")], attacker)


if __name__ == "__main__":
    unittest.main()
