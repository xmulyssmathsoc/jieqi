"""Time-horizon features available from the moving player's public board."""
from dataclasses import dataclass, field

# Unknown pieces are valued at their initial average material. No captured secret
# identity is required; the fifth letter is read only when a covered mover reveals.
VALUE = {"r": 9, "n": 4.5, "c": 4.5, "a": 2, "b": 2, "p": 1, "k": 0, "x": 49/15}
FEATURES = ["bias", "turn", "turn_squared", "piece_count", "dark_count", "own_dark", "material_diff",
            "absolute_material_diff", "rook_diff", "quiet_streak", "advanced_game", "clear_board",
            "few_pieces", "decisive_material"]


def starting_board():
    board = {}
    for keys, ranks in ((str.upper, (0,2,3)), (str.lower,(9,7,6))):
        back,cannon,pawn = ranks
        for f in "abcdefghi":
            board[f+str(back)] = keys("k" if f=="e" else "x")
        for f in "bh":
            board[f+str(cannon)] = keys("x")
        for f in "acegi":
            board[f+str(pawn)] = keys("x")
    return board


@dataclass
class PublicPosition:
    board: dict = field(default_factory=starting_board)
    plies: int = 0
    quiet: int = 0

    def move(self, token):
        src, dst = token[:2], token[2:4]
        piece = self.board.pop(src)
        self.quiet = 0 if dst in self.board else self.quiet+1
        if piece.lower()=="x":
            piece = token[4]
            if piece.lower() not in "nrabcp":
                raise ValueError(f"missing public reveal in {token}")
        self.board[dst]=piece
        self.plies+=1

    def features(self):
        pieces=list(self.board.values())
        side=(self.plies%2==0)
        own=[pc.lower() for pc in pieces if pc.isupper()==side]
        other=[pc.lower() for pc in pieces if pc.isupper()!=side]
        dark=own.count("x")+other.count("x")
        material=sum(VALUE[p] for p in own)-sum(VALUE[p] for p in other)
        turn=min(self.plies//2, 90)/45
        return [1, turn, turn**2, len(pieces)/32, dark/30, own.count("x")/15, material/20,
                abs(material)/20, (own.count("r")-other.count("r"))/2, min(self.quiet,40)/40,
                max(0,turn-1), float(dark==0), max(0,16-len(pieces))/16, max(0,abs(material)-6)/12]


def model_value(features, weights):
    return sum(x * w for x,w in zip(features,weights))


def horizon(position, model):
    features = position.features()
    remaining = model_value(features,model["horizon_weights"])
    unspent = model_value(features,model["spare_clock_weights"])
    remaining = max(6, min(50, remaining))
    unspent = max(0, min(0.25, unspent))
    return max(5, round(remaining * (1 - unspent)))
