# RiverField Super Prompt Generator

Episode-level prompt planning for **MiniMax-H3** video workflows in ComfyUI.

An LLM writes the whole episode once: a shared prompt prefix, one native shot
timeline per generated clip, and a shared audio suffix. Python parses that
plain-text envelope, validates it, and feeds the pieces into
[Simple Prompt Batcher](https://github.com/ai-joe-git/ComfyUI-Simple-Prompt-Batcher).
Nothing is sampled until the plan is complete and consistent.

- No model weights, no pip dependencies, no ComfyUI core patches.
- Purely additive: an OFF switch leaves an existing graph untouched.

## Installation

Via the registry / ComfyUI Manager:

```bash
comfy node install riverfield-super-prompt
```

Or manually, by cloning into `ComfyUI/custom_nodes/`:

```bash
git clone https://github.com/ai-joe-git/ComfyUI-Riverfield-SuperPrompt
```

Restart ComfyUI. `requirements.txt` is intentionally absent: this node only uses
the Python standard library.

## Nodes

| Node | Purpose |
| --- | --- |
| **Riverfield — Episode Brief** | Collects the brief, the target episode duration in seconds and the native generator's token budget. Emits a JSON `request`. |
| **Riverfield — Production Instructions** | Builds the system and user prompts for the native text generator from the request, the H3 native guide, the clip frame count and the generation mode. Also emits the token limit and how many clips the episode needs. |
| **Riverfield — Episode JSON to Batcher** | Parses the generated plan (delimited envelope, fenced block or legacy JSON), validates it, and outputs `prepend`, `prompts` and `append` for the batcher. |
| **Riverfield — Super Prompt Priority** | Lazy, list-aware switch. Routes either the existing manual prompt list or the generated production list, and never evaluates the branch it does not use. |

### Episode Brief

| Input | Type | Default | Range |
| --- | --- | --- | --- |
| `brief` | STRING (multiline) | — | must be non-empty |
| `episode_seconds` | INT | 26 | 3 – 360000 |
| `max_output_tokens` | INT | 8192 | 512 – 32768 |

Output: `request` (JSON string).

### Production Instructions

Inputs: `request`, `native_guide`, `frame_count`, `ref2va`.
Outputs: `system_prompt`, `user_prompt`, `max_length`, `expected_segments`.

The system prompt keeps the native H3 guide as the authority for shot syntax,
dialogue markup, timing and reference semantics, and replaces only its
single-video response layout with the production envelope. The number of clip
segments is derived from the episode duration at 24 fps:

```
segments = ceil(episode_seconds * 24 / frame_count)
```

### Episode JSON to Batcher

Accepted model output, exactly one envelope per response, delimiters on their
own line:

```
<<<PREPEND>>>
shared art direction, character identities, locations
<<<PROMPTS>>>
<<<CLIP>>>
[Shot 1] 00:00.000 ...
<<<CLIP>>>
[Shot 1] 00:00.000 ...
<<<APPEND>>>
overall_soundscape: ...
non_diegetic_music: ...
<<<END>>>
```

The parser also accepts:

- a fenced ```` ``` ```` block around the whole answer,
- one leading ` thinking...</think>` reasoning block,
- a legacy strict JSON object `{"prepend", "prompts", "append"}`,
- output that omits the `<<<CLIP>>>` markers but still has unambiguous `[Shot 1]` lines.

Validation rejects empty fields, a wrong number of clips, a clip that does not
start with `[Shot 1]`, or any text outside the envelope. On failure the node
raises before sampling and prints a bounded preview of the raw model output to
the console, so the problem is visible without dumping the full response.

Because Python owns the encoding, the language model never has to escape
dialogue quotes or newlines.

### Super Prompt Priority

`INPUT_IS_LIST` + lazy evaluation: only the selected branch is resolved, so a
long manual prompt list or an expensive generator is not executed when switched
off. The switch is a single boolean and OFF is the default in the bundled
workflow.

## Workflow

`workflows/pi-H3-1_5-DWD-Control-Center-v4-SuperPrompt.json` is the reference
graph. It also needs, besides this node:

- [Simple Prompt Batcher](https://github.com/ai-joe-git/ComfyUI-Simple-Prompt-Batcher)
- [RiverField nodes](https://github.com/ai-joe-git/riverfield-nodes) (timeline planners, DWD sampler)
- [RiverField H3 SLA Attention (ROCm)](https://github.com/ai-joe-git/comfyui-h3-sla-attention-rocm)
- [ComfyUI H3 Text Encoders](https://github.com/ai-joe-git/ComfyUI-H3-Text-Encoders)
- pi-Flow, RelayVSR and the MiniMax-H3 model pack

The manual batcher instance stays in the graph. Production uses a second,
hidden batcher inside the H3 subgraph; the route is chosen by the priority
switch right before generation, and the prompt preview follows the selected
branch.

## Behaviour and limits

- Each clip is generated independently at the same configured frame length.
  The episode target is rounded up to whole clips; the last clip is instructed
  to resolve the story and hold an intentional ending.
- Timelines restart at `[Shot 1] 00:00.000` in every clip; the global episode
  clock is never used locally.
- Long productions are still bounded by the installed native text generator's
  context and output limits. There is no automatic chunked continuation in this
  version: incomplete or malformed output fails instead of rendering a partial
  episode.

## Development

```bash
python -m unittest discover -s tests -v
```

The tests cover the envelope parser, quoted dialogue, legacy JSON, fenced and
reasoning-wrapped answers, incomplete output, lazy list routing and the segment
arithmetic. They do not require ComfyUI.

## License

MIT. See [LICENSE](LICENSE).
