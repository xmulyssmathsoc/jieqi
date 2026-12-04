"""Leave each deal out of the second-stage fit and evaluate its actual terminal outcomes."""
import json

from train import OUT, final, read


def main():
    screen, confirm = read("screen"), read("confirm")
    pairs = []
    for deal in sorted({r["deal"] for r in confirm}):
        held = [r for r in confirm if r["deal"] == deal]
        fitted, _ = final(screen, [r for r in confirm if r["deal"] != deal])
        moves = {r["history"]:r["bestmove"] for r in fitted}
        for color in ("red", "black"):
            ctrl = next(r for r in held if r["arm"] == "auto" and r["color"] == color)
            arm = moves.get(ctrl["context"], "auto")
            row = next((r for r in held if r["color"] == color and r["arm"] == arm and r["context"] == ctrl["context"]), None)
            pairs.append({"deal":deal, "color":color, "context":ctrl["context"], "chosen":arm,
                          "reward":row["reward"] if row else None, "control":ctrl["reward"]})
    comparable = [r for r in pairs if r["reward"] is not None]
    result = {"comparable":len(comparable), "observations":len(pairs), "policy_wins":sum(r["reward"] for r in comparable),
              "unmodified_wins":sum(r["control"] for r in comparable), "pairs":pairs}
    (OUT/"xval.json").write_text(json.dumps(result, indent=2)+"\n")
    print({k:v for k,v in result.items() if k != "pairs"})


if __name__ == "__main__":
    main()
