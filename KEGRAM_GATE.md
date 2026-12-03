# Team 4 review: KE-gram gate against the docstring formula, and three seams

Review base `f4af28c`. This PR adds two test files and changes four lines in two source files; it does not touch `MANIFEST.json`
(#1 and #2 both edit it). It is independent of #1 to #4: the KE-gram hunks sit below #1's constructor check and inside `memory()`
above #1's `history` block, and the `embedding_head.py` hunk is one line in `KASInput.forward`.

## Result

**The KE-gram code is numerically right at the production settings.** `KEGram.memory`, `KEGram.gate` and every gradient
(G, Phi, W, Wk, s, hidden) agree with an independent float64 implementation of the `kegram.py` docstring formula, at
onehot8192 (G = I(256), Phi = I(32), D = 8,192), n = 2 and n = 3, hash terms off, on the full p1536 byte table (131,072 ids):

| Quantity | max relative error vs float64 (width 1,024, depth 16, 48 positions) |
|---|---:|
| memory | 3.4e-7 |
| gate increment | 4.3e-7 |
| gradients: W, s, Wk, hidden | < 1e-6 |
| gradients: G, Phi | 4.5e-6, 1.4e-5 |

Document reset: a packed row [doc A | doc B] equals the two documents run separately, bitwise. Dtypes: after `model.to(bf16)`
the 1/sqrt(len) weights, `cells()` and the memory stay fp32 and the increment follows the hidden dtype; under CPU autocast bf16
the memory is bitwise equal to the plain run. Two identical calls are bitwise equal.

## Findings (each has a test that fails at f4af28c and passes with the fix)

1. **A byte codebook with the wrong row count is accepted and silently changes the output width.** `KEGram` reads
   `C = G0.shape[1]` and never checks `G0.shape[0] == 256`, while `cells()` reshapes to `[n·256·L, -1]`. `KEGram(G0 [64, 256], …)`
   (the lab2048 codebook passed transposed) builds, and `memory()` returns width d/4 with no error. *Fix:* `G0 [256, C]` and a square
   `Phi0 [L, L]` are required in the constructor.
2. **A table and a KEGram built with different L fail deep inside `embedding_bag`** ("Index 66 is out of bounds … range 0 to …").
   *Fix:* `memory()` checks `tables.cell.shape[1] == self.L` and names both values.
3. **`KASInput` widens bf16 weights to fp32 but not fp16 weights.** Under `model.half()` the codec contraction and the bag run in
   fp16 and the result differs from the fp32 computation of the same weights. Production is bf16, so this is a consistency fix,
   not a training defect. *Fix:* widen `(bf16, fp16)`.

Not changed: T = 0 (`memory()` raises on an empty sequence at f4af28c) is fixed in #1.

## Tests

- `tests/gates/test_kegram_gate.py`: parity (memory, gate, all gradients) for n = 2 and 3, document reset, dtypes under
  `model.to(bf16)` and autocast, short sequences and the largest id. Width and depth are inputs (`V5_KEGRAM_WIDTH`,
  `V5_KEGRAM_LAYERS`); `V5_TABLE` replaces the synthetic table with a raw byte table.
- `tests/gates/test_kegram_validation.py`: the three findings above.

```sh
$ PYTHONPATH=. OMP_NUM_THREADS=4 python -m pytest -q tests/gates/test_kegram_gate.py tests/gates/test_kegram_validation.py
11 passed
$ V5_TABLE=<lab>/teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz V5_KEGRAM_WIDTH=1024 V5_KEGRAM_LAYERS=16 \
  PYTHONPATH=. python -m pytest -q tests/gates/test_kegram_gate.py
7 passed
$ PYTHONPATH=. python tests/gates/test_embedding_head.py          # released gate, unchanged
GATES_PASS
$ V5_LAB=<folder with repo_val = a lab checkout, inputs/raw_table_P32.npz> PYTHONPATH=. python tests/gates/test_embedding_head_parity.py
PARITY_PASS
```

At `f4af28c` (the same two files copied into a clean checkout): `4 failed, 7 passed`; the four are the validation tests.
CPU only, torch 2.14.1. The same checks run inside era-v5-lab as the T04 R1 gate (`teams/04-ke2/kegram_gate/`), with the
production p1536 table and a CPU timer.
