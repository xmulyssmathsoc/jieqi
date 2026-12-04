# Reveal-aware opening policy

The policy stores 400 UCI moves indexed by the current player's move history. Each entry contains the teacher search's depth, score, nodes and principal variation. The UCI wrapper plays its stored move when the complete history matches. It otherwise delegates to the configured engine, including all unrestricted middlegame and endgame decisions.

## Training

Six published match archives supply the frequencies of opening histories. Only move coordinates, public reveals and captures visible to the player to move enter the history. Every dark capture is removed from the victim's observed suffix. The selector pools file-reflected histories, retains the most frequent 400 over the first six plies, and discards the game outcomes and published engine scores. No match seed or unrevealed layout enters a label. The six archives contain 6,000 games with overlapping pairs and deals across competitions. The corpus serves as opening data, not evidence of performance here.

The teacher was the Linux x86-64 release of Maskfish 261201 using its bundled NNUE, one thread and 32 MiB hash cleared for each position. We searched 240,000 nodes for the initial position, 60,000 nodes for other histories occurring at least 100 times, and 15,000 nodes otherwise. The full allocation was 7,215,000 nodes. The engine can exceed a node target at its periodic stop checks. The node targets, selected moves and reported diagnostics are in [opening.jsonl](opening.jsonl).

Training references are [the jqe match corpus at 331a6e6](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078/results/formal) and [Maskfish](https://github.com/nguyenhungitc/maskfish/releases). SHA-256 values for this teacher installation:

| File | SHA-256 |
| --- | --- |
| Release executable | 75f0ba382c00ae4c336c3f932cf9d51940ffee7ca4f92df77bda65c941e0f743 |
| maskfish.nnue | 24dba30eb2dd8fcdbfe96b1705873264759fd175b8c3e1dfc768af73661cbc5b |

To regenerate, check out the corpus at the revision above, place the Maskfish executable beside its network and run from this project's root:

```sh
python3 -m book.analyze --engine /path/to/maskfish --corpus /path/to/jqe --output /tmp/opening-new.jsonl
```

An existing output is resumed by history. Use a new output path when changing the teacher, corpus or node settings. NPS and elapsed-millisecond diagnostics vary between machines.

## Play

```sh
python3 -m book.play -- /path/to/uci-engine
```

For the arena, set `JIEQI_BOOK_ENGINE` to the absolute path of the backend, select `book/engine` as the candidate executable and pass the desired `EvalFile` as a candidate option. At game time only the frozen JSONL is required; the engine receives ordinary UCI commands. A book hit uses no backend search time and does not transfer saved milliseconds to later turns in fixed-movetime matches.

## Development results

The 50 ms-per-move development match against the official AB-JChess 20261127 Android x86-64 release used Maskfish with its release network for the online fallback. Across 12 independently dealt pairs, the candidate won 13, drew one and lost ten. It played 40 of its 961 moves directly from the book. All games replayed successfully. The raw win rate was 54.17%, with a paired bootstrap 95% interval of 33.33%–75.00%. This run did not establish the requested win rate. [Development games and metadata](../experiments/dev-book-50/)

## Synthetic response tree

`response_tree.py` explores alternating candidate moves and baseline responses in descending order of estimated reach probability. The baseline model searches the official opponent at two node budgets in both file orientations, giving up to four action votes. The teacher searches each candidate position more deeply. Both seatings start at the root, each reveal branches by its exact remaining count, and the tree stops at the first dark capture. Consequently no hidden deal or evaluator game is needed. The output includes the portable policy, each baseline response-model query and file hashes. Generation smoke-tested on three labels with a 1,024-node base budget. To generate or extend an offline tree, for example:

```sh
python3 -m book.response_tree \
  --teacher .cache/maskfish-261201/maskfish --teacher-net .cache/maskfish-261201/maskfish.nnue \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --baseline-net .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  --output book/tree --nodes 400000 --labels 1000
```

Run a generated tree with `python3 -m book.play --book book/tree/opening.jsonl -- /path/to/uci-engine`.
