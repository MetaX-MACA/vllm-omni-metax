# Optional native block-sparse attention for MiniMax-H3

The plugin can delegate complete 64-token H3 tiles to
`vllm_metax.vsa.vsa_forward`. This requires a source build of vLLM-MetaX
with the VSA operator on the 0.32 release line. The ordinary installation
works without the optional operator.

## Enable

Use a supported C550, BF16, head dimension 128 and the existing
`FASTVIDEO_VSA` backend with the default `auto` provider. Set these before
starting the workers.

```bash
export USE_PRECOMPILED_KERNEL=0
export VLLM_OMNI_METAX_ENABLE_H3_VSA=1
```

Keep the existing FastVideo dependencies for requests that need the
original provider. The global `VLLM_OMNI_METAX_DISABLE_PATCHES=1` switch
also disables this integration. Unset `VLLM_OMNI_METAX_ENABLE_H3_VSA` and
restart workers to restore the default behavior.

## Scope

The H3 implementation still owns tiling, prefix and video selection,
compression gates, un-tiling and packed padding. Only its local sparse
attention call changes. The adapter converts the upstream boolean block map
to compact int32 indices and counts, transposes BSHD to BHSD and returns
a contiguous BSHD output. The native operator also computes LSE, which H3
does not consume.

Explicit providers, non-BF16 requests, other head sizes, unsupported devices,
graph capture and missing native support use the existing selection path.
Partial blocks also use the original provider so padded keys never enter
the native softmax. The complete-block check reads one device predicate.
Layout conversions, the predicate and map conversion are additional work
beyond standalone operator timings. H3 in this release supplies 64-token
tiles only. This patch does not change dense attention or enable 128-token
H3 routing.

## Verification

```bash
python -m pytest -q tests/unit/test_h3_vsa_patch.py
```

These CPU tests cover dispatch and the adapter contract. For device checks,
compare the same H3 request with and without the opt-in, holding model,
seed, dimensions and sampler settings fixed. Confirm the H3 log reports
`provider=metax_vsa` for complete tiles and the original provider for a
ragged prefix. Check output quality separately from kernel timings.
