# lattn.py: layer attention over depth (production module), interface note for the review repo

File: `lattn.py` (standalone, torch only). It is the module the production model uses when layer attention is on. The lab DepthAttention arm that PR #1303 tested is a different code path; tests should import this one.

## What it computes
For block k >= 1 with block input `x` and the earlier block deltas `delta_j = block_j(x_j) - x_j` (j < k), all `[B, T, d]`:
- single head (`n_heads = 1`): `w = softmax_j( rn(x) . rn(delta_j) / sqrt(d) )`, `mix = sum_j w_j * delta_j`
- `n_heads = H`: the width is split into H slices; each head has its own softmax over depth from its slice, `/ sqrt(d / H)`; `mix` is the concatenation of the per-head weighted sums
- the block output becomes `y + alpha * rn(mix)`, with `alpha = 1 / sqrt(2 * L)` (L = number of layers; `lattn_alpha` in the model config overrides it)
- `rn` is a parameter-free RMS normalisation in fp32; with `per_slice_norm=True` it is applied per head slice (only differs for `n_heads > 1`)
- no learned parameters at any head count

## Public interface
| name | signature | notes |
|---|---|---|
| `rn(t)` | `[..., d] -> [..., d]` | fp32 RMS norm, cast back to the input dtype; eps from `RN_EPS[0]` (None = torch default) |
| `rn_slices(t, n_heads)` | `[..., d] -> [..., d]` | RMS norm per width slice |
| `lattn_mix(x, deltas, n_heads=1, per_slice_norm=False)` | `x [B,T,d]`, `deltas` = list of k tensors `[B,T,d]` -> `mix [B,T,d]` (before `rn` and `alpha`) | raises `ValueError` if `d % n_heads` (for `n_heads > 1`) |
| `LayerAttention(n_layers, n_heads=1, per_slice_norm=False)` | module; `forward(y, x, deltas)` | returns `y` unchanged when `deltas` is empty; else `y + alpha * rn(mix)` |
| `RN_EPS` | `[None]` | process-global eps list; in the full model it lives in `v5/model/norms.py` |

## Things worth testing (not covered by the lab arm)
1. `n_heads = 1` matches the single-head formula above exactly (same einsum strings as the lab code).
2. For `n_heads = H` with `per_slice_norm=True`, head h of `mix` depends only on slice h of `x` and of every delta (checked). With the default `per_slice_norm=False` the normalisation runs over the full width, so head h also depends on the other slices through the norm; a test must not assume independence there.
3. `deltas = []` returns `y` unchanged; `k = 1` gives weight 1.0 on the only delta (the softmax of one element), so `mix == delta_0`.
4. dtype: with bf16 inputs the softmax logits are computed in fp32 and the weights are cast back to the delta dtype.
5. Gradients flow to `x`, every delta, and `y`; there are no parameters (`list(LayerAttention(8).parameters()) == []`).
6. Where it is allowed: the production model refuses layer attention with the `midpoint_*` stack modes (plain stacks only).

## Not in this file
What `delta` means in the 4-stream mHC stack is decided in the model, not here; this module takes plain `[B, T, d]` tensors. A learned zero-init query variant (arm f of the proposal) is not implemented.
