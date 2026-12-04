"""Disclosure-safe features of a 9x10 position visible to a Jieqi player."""
from math import log1p

START = "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX"
VALUES = {"R":9,"N":4,"B":2,"A":2,"C":4.5,"P":1,"K":0,"X":3}


def unpack(fen_rows):
    return [c for row in reversed(fen_rows.split("/")) for token in row
            for c in ("."*int(token) if token.isdigit() else token)]


def square(name):
    return ord(name[0])-97 + 9*int(name[1])


def observe(uci):
    fields = uci.split()
    board = unpack(START if fields[1] == "startpos" else fields[2])
    turn = 0 if fields[1] == "startpos" else max(0,2*(int(fields[6])-1)+(fields[3]=="b"))
    if "moves" in fields:
        for move in fields[fields.index("moves")+1:]:
            src,dst=square(move[:2]),square(move[2:4])
            piece=board[src]
            board[dst] = move[4] if piece.upper()=="X" else piece
            board[src]="."
            turn+=1
    return board,turn


def features(board,ply):
    live=[(i,p) for i,p in enumerate(board) if p!="."]
    counts=[sum(p.upper()==kind for _,p in live) for kind in "XRCN"]
    values=sum(VALUES[p.upper()]*(1 if p.isupper() else -1) for _,p in live)
    central=sum(2<=i%9<=6 and 3<=i//9<=6 for i,_ in live)
    advanced=sum((p.isupper() and i//9>=5) or (p.islower() and i//9<5) for i,p in live)
    # Adjacent opposing pieces and long-range orthogonal contacts indicate local tension.
    touch=rays=0
    for i,p in live:
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            x,y=i%9+dx,i//9+dy
            if 0<=x<9 and 0<=y<10:
                q=board[9*y+x]
                touch+=q!="." and q.isupper()!=p.isupper()
            if p.upper() not in ("R","C"):continue
            while 0<=x<9 and 0<=y<10:
                q=board[9*y+x]
                if q!=".":
                    rays+=q.isupper()!=p.isupper()
                    break
                x+=dx
                y+=dy
    return [len(live),*counts,abs(values),central,advanced,touch,rays,log1p(ply)]
