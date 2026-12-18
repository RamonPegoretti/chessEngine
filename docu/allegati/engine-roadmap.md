# ChessCore engine roadmap

The order to add the features from Ramon's list (saer.zip). Each step is one PR, with a test match against the previous version before moving on. Ticked items are done.

## Stage 1: search foundations

- [x] 1. **Negamax** (fail-soft) instead of minimax. One function serves both sides: each side maximises its own score, and the score flips sign at every level.
- [x] 2. **Iterative deepening**: search depth 1, then 2, then 3, and so on, keeping the best move of the last finished depth.
- [x] 3. **Hard time limit**: stop searching when the time per move runs out, and play the best move found so far.
- [x] 4. **Version test matches**: let a new ChessCore version play the previous one over many games and report whether it is stronger (a simple SPRT). This lets every later step be checked.
- [x] 5. **Basic move ordering** (captures by MVV-LVA). Already in, together with promotions and checks first.
- [x] 6. **Quiescence search**: at the end of the search, keep looking at captures until the position is quiet. This fixes "I take your queen, but miss that you take mine back".
- [x] 7. **Transposition table**: remember positions already searched, and try the remembered best move first.

## Stage 2: move ordering and pruning

- [x] 8. Butterfly history heuristic
- [x] 9. PVS (principal variation search)
- [x] 10. Aspiration windows
- [x] 11. RFP (reverse futility pruning)
- [ ] 12. NMP (null move pruning)
- [ ] 13. LMR (late move reductions, log formula)
- [ ] 14. Killer moves
- [ ] 15. LMP (late move pruning)
- [ ] 16. Futility pruning
- [ ] 17. IIR (internal iterative reduction)
- [ ] 18. Improving heuristic
- [ ] 19. QS SEE pruning
- [ ] 20. PVS SEE pruning (captures and quiets)
- [ ] 21. Continuation history (CMH, FMH)
- [ ] 22. Capture history heuristic
- [ ] 23. History pruning
- [ ] 24. Singular extensions
- [ ] 25. Multicut (from the singular search result)
- [ ] 26. Double, triple and negative extensions
- [ ] 27. Cutnode (in negative extensions, LMR and so on)
- [ ] 28. Static eval correction history
- [ ] 29. QS futility pruning

## Time management (on hold: Ramon asked to leave it out for now)

- [ ] 30. Soft time limit, checked before each new depth
- [ ] 31. Node-based scaling
- [ ] 32. Best move stability
- [ ] 33. Eval stability

Parameter tuning (for example SPSA) after each addition, using the version test matches from step 4.

## Stage 3: NNUE evaluation (later, needs a decision first)

An NNUE would replace the hand-written evaluation and the current Texel tuning. ChessCore is written in Python, which runs a neural network much more slowly than C++, so this needs numpy and a test of whether it pays off. The items that make sense in Python:

- [ ] 34. Data generation: self-play from an opening book plus random moves, removing very unbalanced positions
- [ ] 35. Basic NNUE (768->N)x2->1 with SCReLU, trained on low WDL
- [ ] 36. Training: linear or cosine learning-rate decay, increasing WDL schedule, a final fine-tuning stage
- [ ] 37. Accumulator updates: only add and subtract the pieces that moved, done lazily
- [ ] 38. Horizontal mirroring
- [ ] 39. Output buckets by piece count (8)
- [ ] 40. Input buckets by king position, plus Finny tables
- [ ] 41. Data: higher node counts, random FEN skipping, piece-count filtering, WDL skipping, relabelling

These items are CPU-instruction optimisations for C++ or Rust engines and can't be done from Python, so they are left out: dpbusd and packus, sparse affine and its permutations, vbmi2 threats, king-plane merging. Multilayer networks, dual activations, threat inputs and pawn-pawn inputs could come after 41, but they cost a lot of speed in Python.

The acronym list in the zip is reference only.
