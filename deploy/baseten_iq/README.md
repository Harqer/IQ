# Current IQ — cloud-only Baseten deployment

This configuration follows the active main-branch H200 chat launcher, not
the historical 235-layer experiment or the separate 24-layer Phase 5e probe.

- Checkpoint: private HF bucket `kofecheckmate/mocha` (82 pinned shards,
  approximately 33.85 GB of BF16 artifacts).
- Lexical and recurrent foundation: `state-spaces/mamba3-mimo-1.5b`.
- Tokenizer: `unsloth/Meta-Llama-3.1-8B`, pinned revision
  `e9a141a2091ea561b96483212645a2a05e6f99fc`, 128256 IDs.
- Architecture: 80 physical layers, 32 Mamba-3 MIMO, 12 CSA, 12 HCA, 24
  Stable LatentMoE, 32 experts per layer and top-8 routing, Block AttnRes.
- GLM-5.3 is historical capability-weight provenance only, not a tokenizer,
  hosted model, or required remote GLM model download.
- One H200; existing native CUDA 12.8/PyTorch 2.10 full-prefix MIMO runtime.
  No vLLM, CPU fallback, or emulation. No personal device involved.

## GitHub Actions

Use the **IQ Baseten cloud** workflow. Pull requests run only metadata and
HTTP protocol tests on GitHub-hosted runners. After merging, manually select
`validate` (no credentials or GPU), `dry-run` (requires Baseten API key,
no deployment), or `deploy` (requires explicit
`I_APPROVE_BILLABLE_H200` input). A first deployment may become the
production deployment by Baseten default; its distinct experimental model
name avoids replacing other IQ models. No push to Baseten occurs on PRs.

Required credentials for dry-run/deployment:
1. GitHub Actions repository secret `BASETEN_API_KEY`.
2. Baseten organization secret `hf_access_token` with read access to
   the private Mocha bucket. Never commit either credential.

Do not run deploy until credits/billing are reviewed. Min replicas 0, max 1
are requested; this is not a promise of free GPU inference. Deactivate
the experimental deployment in Baseten when done, especially if startup
fails or repeats. The GitHub runner only packages source; the Baseten
replica fetches and hashes shards and installs the pinned GPU runtime.
Cloud startup duration, available disk, container compatibility and the
actual GPU forward remain unverified.

## Quality gate

The previous Mocha audit showed incoherent language generation despite
HTTP 200 and valid tensor coverage. Mocha is weight-only and experimental.
The Baseten adapter requires a real arithmetic response before serving
/health. Failure is reported as MODEL_QUALITY_FAILURE, not readiness.
Even a passing arithmetic canary is not general language-quality proof.
Do not promote the model for production use until held-out generation tests
pass. The existing server supports non-streaming chat only.

When ready, use the OpenAI SDK with
`https://model-{model_id}.api.baseten.co/deployment/{deployment_id}/sync/v1`,
model `IQ`, and `stream=False`. Credentials belong in the client secret
store. No actual GPU deployment is performed by this repository change.
