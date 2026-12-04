# Synthetic opening policy v2

The teacher and fallback use the AVX-512 native backend with its learned quiet-move ordering. AB-JChess 20261127 provides the released network and the separate official Android x86-64 opponent used to predict opening replies. Both seatings receive half of the initial mass. Baseline predictions use 40,000 and 105,000 nodes, with direct and mirrored file order. Candidate labels use 1.2 million nodes in the first two plies, 600,000 in the next two, and 300,000 in the remainder. The limit is 650 labels and six plies, prioritised by estimated reach probability. Node limits are search targets; the final completed iterative-deepening report records fewer nodes when interrupted partway through a depth.

Public reveals branch in proportion to each remaining identity. Expansion stops at an initial dark capture. Pure reveal sequences with distinct sources and initially empty distinct targets permit within-colour reordering. The table reuses the move for the identical final board and both urns only when the available labels agree. Engines consult this extension only on legal histories supplied by the referee. The preparation uses no deals and no evaluation game records.

The development run uses 32 colour-swapped pairs, fixed seed 78123, one thread, 16 MiB hash and 50 ms per move. The baseline receives its published network and normal search settings. No model or parameter selection occurs within this run.

Run the following after preparing the opponent and native policy engine with the repository's corresponding build scripts:

```sh
python3 -m book.response_tree \
  --teacher .cache/native-abj-policy/bin/abjchess-x86-64-avx512icl \
  --teacher-net .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --baseline-net .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  --output book/v2 --nodes 300000 --labels 650 --reply-nodes 40000 105000
python3 -m book.transpose book/v2/opening.jsonl book/v2/policy.jsonl
python3 arena/match.py --candidate book/v2/engine \
  --candidate-option EvalFile=.cache/AB-JChess-20261127/abjchess-20261127.nnue \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --baseline-option EvalFile=.cache/AB-JChess-20261127/abjchess-20261127.nnue \
  --movetime 50 --pairs 32 --seed 78123 --jobs 1 --hash 16 --out experiments/dev-book-v2-50
```

The generated tree contains 650 labelled decisions and 733 positions at which AB's replies were modelled. It uses 288.30 million target teacher nodes and 212.57 million target baseline nodes. The compiled policy contains 1,567 entries including 917 transpositions.

In the development pilot, the candidate won 28 games, drew 3 and lost 33. Its win rate was 43.75% and its score rate was 46.09%. The 95% paired bootstrap win-rate interval was 32.81%–54.69%. The opening policy supplied 146 of 2,466 candidate moves. The candidate won 18 of its 32 red games and 10 of its 32 black games. All 64 games passed replay validation. This configuration was not advanced to independent testing. [Per-game records and audit](../../experiments/dev-book-v2-50/)
