# Riverfield Super Prompt Generator v0.3

Add-on for the user's existing pi-H3 Control Center workflow.
No model weights, no pip dependencies, no ComfyUI core changes.

## Installation

Via the registry / ComfyUI Manager:

```bash
comfy node install riverfield-super-prompt
```

Or manually: clone or extract the folder `ComfyUI-Riverfield-SuperPrompt` into
`ComfyUI/custom_nodes/`, restart ComfyUI and refresh the UI.

Then import the workflow that matches the version you need:
`workflows/pi-H3-1_5-DWD-Control-Center-v6-ImmediateDWD.json` for v0.3, or
`workflows/pi-H3-1_5-DWD-Control-Center-v4-SuperPrompt.json` for the plain
v0.2 flow. All existing dependencies, including ComfyUI-Simple-Prompt-Batcher
and piFlow, must still be installed.

## Nodes

| Node | Purpose |
| --- | --- |
| **Riverfield — Episode Brief** | Collects the brief, the episode duration in seconds and the native generator's token budget. Emits a JSON `request`. |
| **Riverfield — Production Instructions** | Builds the system and user prompts from the request, the H3 native guide, the clip frame count and the generation mode. |
| **Riverfield — Episode JSON to Batcher** | Parses and validates the generated plan and outputs `prepend`, `prompts`, `append` for the batcher. |
| **Riverfield — Super Prompt Priority** | Lazy, list-aware switch between the manual prompt list and the generated one. |
| **Riverfield — Sampler + DWD Capture** | Runs the native sampler and captures that clip's DWD pixels in the same call, before piFlow's bounded pixel cache can evict them (v0.3). |

## Control Center

- **Super Prompt Generator — ON / OFF (priority)**: OFF by default. When OFF,
  existing manual batching and existing Prompt Generator switch work as before.
  When ON, the new lazy list-aware router uses only the production branch,
  bypassing the original Prompt Generator even if its switch remains ON.
- **Episode brief**: plot, characters, art direction, dialogue language, etc.
- **Episode seconds**: target narrative duration in seconds.
- **Max output tokens**: native TextGenerateV2 limit (up to 32768 on the
  upstream version checked); lower limits may apply to a particular installed build.
- **Duration** (existing control): duration of each H3 clip, not the episode.
- **Generation mode** (existing control): OFF = T2VA without images; ON =
  Ref2VA using the four existing reference image inputs. The original matching
  system guide is reused verbatim with an added production JSON contract.
- Existing seed, resolution, steps, VSR and all model names are unchanged.

The super writer runs a single native TextGenerateV2 call prior to producing
a batch. Its plain-text marker envelope is parsed into a canonical JSON object by Python and validated before generation. The language model does not need to escape dialogue quotes or newlines. Valid legacy JSON is also accepted. The original Simple Prompt
Batcher class receives three connected string fields (prepend, prompts, append).
A second, hidden instance inside the H3 subgraph is used for production;
the existing manual instance is untouched. Final prompt preview follows the
selected route. The generated material is not automatically assembled or trimmed.

For a first test, use 26 seconds episode duration and existing 13-second clip
setting (two clips; actual duration based on the graph's frame rounding).
All clips have the existing fixed length. The episode target is rounded up
to whole clips; the final clip is instructed to resolve and hold its ending.
Long productions remain subject to the installed native generator's actual
output and context limits. Incomplete or malformed output fails before sampling,
rather than silently rendering an incomplete episode. No automatic chunked
LLM continuation is implemented in this first version.

## Validation

The v4 workflow JSON is unchanged. Local pure Python tests for the new envelope, embedded quotes, legacy JSON, incomplete outputs and lazy list routing passed. No live
ComfyUI instance or GPU render was available to test the installed native node
versions and full graph execution. This is an additive experimental release.

## Upgrade from v0.1

Replace the existing custom-node folder with this folder (or overwrite its __init__.py); restart ComfyUI. Keep the same workflow JSON. A bounded preview of any rejected output will be printed in the local console for diagnosis.

## v0.3 — immediate DWD pixel capture

All v0.2 nodes and behavior are retained. The additional
`RiverfieldSamplerDWDCapture` node invokes the installed native
`SamplerCustomAdvanced` and installed piFlow `DWD Decode` for each
individual list item, in the same node call. It returns both native
latents and the DWD images. The workflow v6 uses the pixel output in
CreateVideo and retains native audio VAE decoding, merge and VSR paths.

This avoids losing the first clips in a list longer than piFlow's four-run
pixel cache. No piFlow source modification or cache-size increase is needed.
Captured images remain referenced in host memory until downstream nodes
have consumed them. Long productions still need sufficient RAM; this
version does not persist each clip to disk or provide crash recovery.

Install by replacing the v0.2 nodepack files in the existing
ComfyUI-Riverfield-SuperPrompt directory (backup first), then restart ComfyUI
and import v6. Do not restart a session containing unsaved renders that
you still want to recover. Native ComfyUI and piFlow remain dependencies.

The node loads `SamplerCustomAdvanced` from ComfyUI and `DWD Decode` from the
installed piFlow pack at call time, so neither is copied nor patched here.
