# Riverfield Super Prompt v0.4 — Control Center V7

Additive upgrade. All five original node classes and their methods remain
intact. V4–V6 workflows stay compatible. The V7 workflow adds three nodes;
existing model filenames, system prompts, generation switches, seeds, SLA,
pi-H3 settings, resolution, length, native merge, and both Relay VSR branches
are unchanged.

## Installation

Via the registry / ComfyUI Manager:

```bash
comfy node install riverfield-super-prompt
```

Or manually:

1. Back up your current custom-node directory and save open workflows.
2. Copy the files from the archive's `ComfyUI-Riverfield-SuperPrompt/`
   directory into the already-installed custom-node directory. **Merge the
   folder; do not delete it** (retain the current registry metadata, LICENSE,
   and existing workflow files).
3. Restart ComfyUI and refresh the frontend.
4. Open the included V7 workflow
   (`workflows/pi-H3-1_5-DWD-Control-Center-v7-Production.json`). V6 remains a
   separate backup.

## Nodes

| Node | Purpose |
| --- | --- |
| **Riverfield — Episode Brief** | Brief, episode duration and native token budget, as a JSON `request`. |
| **Riverfield — Production Instructions** | Builds the system and user prompts from the request and the H3 native guide. |
| **Riverfield — Episode JSON to Batcher** | Validates the generated plan; outputs `prepend`, `prompts`, `append`. |
| **Riverfield — Super Prompt Priority** | Lazy, list-aware switch between manual and generated prompt lists. |
| **Riverfield — Sampler + DWD Capture** | Samples and captures that clip's DWD pixels in one call (v0.3). |
| **Riverfield — Production Session V7** | Session ID, `resume` / `regenerate` / `off`, segment selection, audio context, clip MP4s. |
| **Riverfield — Durable Prompt List** | Persists the exact selected prompt strings so a resume never calls the LLM again. |
| **Riverfield — Sequential DWD Production** | Ordered sampling with an atomic checkpoint committed after every clip; also returns the decoded audio. |

## V7 — Production Session (Control Center)

| Control | Behavior |
| --- | --- |
| session_id | Unique ID per production, e.g. room404_ep01. Use the same ID for recovery. |
| mode = resume | New ID starts a new production; existing ID reuses exact saved prompts and checkpoints, samples missing segments only. Default. |
| mode = regenerate | Re-samples only the chosen segment. All other base clips must already exist. Reassembles in original order. |
| mode = off | No disk checkpoints, prompt-plan cache or individual MP4 exports. Audio context is independent; set it to 0 for ordinary independent sampling. |
| regenerate_segment | 1-based index of the clip to replace. |
| regenerate_seed_offset | Added to the fixed native seed for the chosen clip only. Increment to get a different attempt; 0 repeats the original seed. |
| audio_context_seconds | Default 1.0 s (40 H3 audio latent frames); 0 disables. Max 3 s. |
| save_clip_mp4 | Independent playable MP4 preview per segment, default on. No impact on raw checkpoint pixels. |

To create a new episode, use a new session ID; do not reuse an existing ID
with a different brief or render configuration. The ID contains only letters,
digits, underscores and hyphens.

## Persistence and recovery

ComfyUI/output/riverfield_sessions/<session_id>/

- plan.json: the exact ordered native prompt strings after the original
  manual / enhanced / super writer routing. The lazy prompt cache bypasses
  the writer completely during resume.
- render.json: fingerprints of the production's prompt list and upstream
  render configuration. Changed prompt, model, resolution, reference,
  native seed, steps or audio context settings are rejected for an existing
  session. For new content use a new ID; for recovery restore the settings.
- segment_0001.pt etc: original DWD pixels and **actual sampled H3 audio
  latent**, committed atomically immediately after each sampling call,
  before audio decode, MP4 export or the next sampler call.
- segment_0001_audio.pt etc: native decoded waveform, cached separately.
- segment_0001.mp4 etc: playable native segment previews (if enabled).
  The final merged video and both VSR paths consume the original pixels and
  waveform, not the lossy preview export. Preview revision metadata ensures
  a regenerated clip's export is refreshed.

If the run crashes after a checkpoint commit, restart ComfyUI, open V7
with exactly the same source settings, enter the same session ID,
select resume and run. The saved plan is reused and completed clips skip
sampling; missing clips continue in order. If the failure was audio decode
or MP4 encoding, the already committed DWD pixels survive. Corrupt
checkpoints are rejected rather than silently accepted.

To improve only clip 3, set mode=regenerate, regenerate_segment=3 and a
seed offset, then run. Other base checkpoints are not overwritten.
Return to resume afterwards. The regenerated clip uses the previous
saved clip's audio latent; later clips stay untouched, so review the
outgoing audio boundary. Optional upscaler branches can rerun their normal
processing when enabled; V7 does not checkpoint VSR intermediates.

The raw checkpoints intentionally preserve exact native tensors, including
float pixel precision. They can be large: 960 x 544 x 362 RGB float32
frames alone are about 2.27 GB per 15 s clip; 60 s about 9 GB. A conservative
free-space preflight runs before each new sampling call. Keep sufficient
disk and RAM; this is not an unbounded streaming renderer.

## Experimental latent audio context (not crossfade)

H3 uses a joint nested AV latent, with a [1,32,2,T] audio stream at 40 Hz.
For each clip after the first, the previous output's last approximately
one second of audio latent is passed directly to the same H3 DiT as an
additional native `minimax_refs` block of kind audio, after existing
reference blocks. No waveform re-encoding, no copy of the previous
audio into the output, no changes to text prompt or video length. This
build uses the native model's reference layout so the new target timeline
follows the reference span. The method is experimental: the generated
soundtrack may still change, or repeat speech/music, at a boundary. Audio
continuity must be assessed on real renders. Disable with 0.0 and a fresh
session ID for comparison.

## Validation and first run

- Python compilation succeeded.
- Ten CPU tests with mocked native tensor/sampler/VAE/video interfaces:
  lazy prompt reuse, interrupted 3-clip job resume, previous latent
  forwarding, selective replacement, audio-decode and MP4 retry, changed
  render setting rejection, off mode, missing checkpoints and atomic writes.
- Existing production prompt parser / native guide / lazy route tests pass.
- Workflow link graph and V6 settings preservation checked.
- No real ComfyUI/ROCm GPU run here. The upstream native source signatures
  for H3 conditioning, sampler, audio decode and video creation were reviewed;
  compatibility with the user's installed builds and perceptual audio
  continuity require a local test.

Start with a new session ID, 2 steps, 0.5 MP, two 5–10 second clips,
Super Prompt ON, both VSR switches OFF. Run once, then run again in resume
mode: the logs should show restored prompts and two RESTORED clips with
no H3 sampling. Finally regenerate only clip 2. Compare the actual sound
joins with a separate run with audio context disabled.
