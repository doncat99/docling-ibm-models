# Hugging Face Hub 2 compatibility

Date: 2026-12-28

The Semantica upstream-sync PR needs Transformers 5.25.0 to address
GHSA-p9cj-vqc4-6qf6. That version requires huggingface-hub >=2.4,<3, while
this fork previously imposed <2. Production Python modules in this repository
do not import huggingface_hub directly; TableFormerV2 uses the native
Transformers configuration, model registration and checkpoint APIs.

The dependency upper bound is widened to <3. The user explicitly approved the
exact package increment from 4.0.4+ontoscience.3 to 4.0.4+ontoscience.4 on
2026-12-28. No App version, data contract, profile revision or customer data is
changed. Semantica must consume the qualified immutable wheel rather than this
source checkout.

An isolated dependency target (without changing the existing virtualenv) was
used with Transformers 5.25.0 and huggingface-hub 2.4.0. With HF_HUB_OFFLINE=1
and TRANSFORMERS_OFFLINE=1, the native TableFormerV2 model was initialized
without pretrained weights, run on a synthetic image, saved locally, loaded
through AutoConfig/AutoModel, and checked for identical logits and cell boxes.
Cached decoding was also compared with the full-prefix result. No downloaded
checkpoint or live inference service was used.

`tests/test_tableformer_v2_offline_roundtrip.py` and the existing
`tests/test_tableformer_generation_limits.py`: 30 passed in 24.10 seconds.
This proves the exercised native offline boundary, not downloaded-checkpoint
quality, full Docling end-to-end behavior, or release acceptance.

The new roundtrip also passes with the existing Transformers 5.20.2 and
huggingface-hub 1.33.0 environment (1 passed in 6.20 seconds). Ruff lint and
format checks pass for the added test.

The built `docling_ibm_models-4.0.4+ontoscience.4-py3-none-any.whl` has SHA256
`e11b98a2bba97b1a84aaa57664f35fa676333fec7e1c0c312a619f6b6eb99e76`.
All 25 packaged Python files match the source bytes with no missing/extra
modules. The wheel was installed into an isolated target and imported from
there (not the checkout); the same 30 tests passed in 8.88 seconds with the new
Transformers/Hub combination. The existing uv.lock had retained the older
editable package version .2; regeneration aligns it to the approved .4 and
updates the Hub bound, without changing other resolved dependency versions.
