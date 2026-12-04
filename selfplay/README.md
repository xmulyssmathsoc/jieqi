# Native self-play and neural value updates

The loop runs the official November 27 AB-JChess Android x86-64 binary on random complete Jieqi deals, loading an explicit parent NNUE. Both players use that parent and receive only their own information. Every game starts from the normal initial position. Each side's fifteen identities are independently shuffled. One search worker generates a shard at a time. Shard seeds derive from SHA-256 of the campaign name and shard index. The engine mixes each shard seed with the game index and keeps separate search state for the two players.

The configuration records the engine and parent SHA-256, budget, hash and limits. Completed shard directories are atomically renamed into place. Generation locks the campaign directory, verifies completed shards and resumes at the next missing shard. A larger shard count extends a data campaign with new deals. Use a new campaign and output directory for a subsequent round's different network.

## Data

Every move, including the last one, is preserved in a compressed native 112-byte little-endian record. Each record contains the player-visible 90-square board, side to move, both visible six-slot urns, search score, ultimate result from the acting player's perspective, search flags, ply, chosen move and no-capture counter. Hidden pieces on the board always use the dark code. After a concealed capture, the capturer's observation incorporates the victim identity while the other player's observation retains uncertainty.

`games.json` indexes each deal and every game's record offset and length. Each deal is assigned wholly to training or validation using a hash of its seed. Each `generator.log` is the native console transcript. Raw and compressed observations have separate SHA-256 digests. Run `python3 -m selfplay.audit selfplay/round1/shards` to check all available data, including captures, reveals, public board transitions, inventory consistency, result perspective and clocks. The release's own referee supplies training outcomes. Tournament games use the repository's independent arena.

## Training

For learning a static evaluation, take positions after three plies where the player is out of check, the searched move is a noncapture, and the score is within ±2400 centipawns. Map scores to probabilities with scale 400. The target uses 65% of the current search value, 20% of the search value six plies later from the same player's perspective, and 15% of the final result. At the end of a game the observed result replaces an unavailable future search. Only these targets consult later game records. All neural-network inputs come from the current observation.

The extractor uses the quantized network's own integer features and gives 768 inputs plus its native base evaluation. Optimisation fits a regularized log-loss correction for FC1's bypass output, tied across the eight material stacks in each hidden/revealed phase. The correction is shrunk, quantized and merged into the existing int8 head. The inference architecture is unchanged. The resulting `model/head.json` contains the complete changed rows and biases, parent digest and restored model digest. The metrics evaluate both complete networks through the native extractor on previously unseen deals. A tournament compares the updated candidate and the official release with identical engine executables, budget and hash. Its games are excluded from all training.

## Run round one

Use the repository root as the working directory. Python needs NumPy and SciPy. Build the activation extractor with the pinned Maskfish revision in the build script and generate the residual-v1 parent:

```sh
python3 model/materialize.py .cache/AB-JChess-20261127/abjchess-20261127.nnue .cache/selfplay/parent.nnue
bash model/distill/build.sh /path/to/maskfish-checkout .cache/selfplay/extractor
python3 -m selfplay.run_round \
  --engine .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --parent .cache/selfplay/parent.nnue --baseline-net .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  --extractor .cache/selfplay/extractor --net-out .cache/selfplay/round1.nnue \
  --out selfplay/round1 --campaign jieqi-round1-20261204 --seed 563290116 \
  --shards 16 --games-per-shard 32 --nodes 8192 --pairs 32
```

Generation, training, weight restoration and development are individually resumable. The training step restarts from complete shards. The coordinator checks component digests. A machine-specific executable rebuild with different bytes should use a fresh round directory. To restore only a published checkpoint run:

```sh
python3 -m selfplay.network .cache/selfplay/parent.nnue selfplay/round1/model/head.json .cache/selfplay/round1.nnue
```

For another generation, supply that checkpoint as the parent. Specify a new round directory, candidate path, campaign and development seed, and choose the number of shards. Original public games used to fit the residual-v1 starting point are documented under [model](../model/). All training games in this directory were generated locally.
