"""Additive production-prompt tools for ComfyUI. No model loading or core patches."""
import json
import re

CATEGORY = "Riverfield/Production"
FPS = 24

class RiverfieldEpisodeRequest:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "brief": ("STRING", {"default": "", "multiline": True}),
            "episode_seconds": ("INT", {"default": 26, "min": 3, "max": 360000, "step": 1}),
            "max_output_tokens": ("INT", {"default": 8192, "min": 512, "max": 32768, "step": 256}),
        }}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("request",)
    FUNCTION = "request"
    CATEGORY = CATEGORY

    def request(self, brief, episode_seconds, max_output_tokens):
        if not brief.strip():
            raise ValueError("Super Prompt Generator: enter an episode brief.")
        if not 3 <= episode_seconds <= 360000 or not 512 <= max_output_tokens <= 32768:
            raise ValueError("Super Prompt Generator: episode duration or native output budget out of range.")
        return (json.dumps({"brief": brief.strip(), "episode_seconds": episode_seconds,
                            "max_output_tokens": max_output_tokens}, ensure_ascii=False),)


OUTPUT_FORMAT = """<<<PREPEND>>>
shared native prompt prefix
<<<PROMPTS>>>
<<<CLIP>>>
[Shot 1] 00:00.000 first clip timeline...
<<<CLIP>>>
[Shot 1] 00:00.000 second clip timeline...
<<<APPEND>>>
overall_soundscape: ...
non_diegetic_music: ...
<<<END>>>"""

PRODUCTION_RULES = """
# Production writer mode — mandatory final output contract
The native guide remains the authority for H3 shot syntax, visual storytelling, dialogue markup, timing, and reference semantics. Its single-video response layout is superseded ONLY by the production envelope below. Output plain text, not JSON, no Markdown or commentary. Use each delimiter on its own line. Write the actual content instead of the placeholders. Repeat the <<<CLIP>>> delimiter once per requested clip. End with <<<END>>>.
""" + OUTPUT_FORMAT + """
- PREPEND: declare the shared art direction, character identities (stable S1/S2/etc., distinct silhouettes, faces, clothes, voice timbre, pitch, accent, cadence), setting and props once. Give a compact visual bible for every recurring location if the story travels.
- Each CLIP: one native shot timeline with correctly attributed dialogue, chronologically ordered. Restart [Shot 1] and 00:00.000 in each clip. Use declared identity labels rather than repeating full character descriptions. Describe current positions, wardrobe/prop changes, actions, camera, expressions and line delivery where relevant. Keep speech comfortably within each shot's local timing. One speaker per speaking shot whenever practical. Use explicit positive descriptions; preserve the requested dialogue language and native <d> tags. Each segment must be independently renderable without seeing prior outputs; carry forward state and make the next opening a natural cut from the previous ending. Do not assume a previous clip is attached. Do not repeat the shared prefix or suffix inside each clip. Write one line per clip; ordinary quotes inside dialogue are allowed.
- APPEND: shared overall_soundscape and non_diegetic_music with their exact native field labels. Use a consistent audio palette and voice identities; per-shot/scene-specific sounds or musical changes belong in the individual timeline.
- Use exactly the requested number of clips. Each segment is generated independently at the same configured frame length. The last segment should resolve the story around the requested remaining time and hold an intentional ending for any residual frames. Do not use timestamps from the global episode clock in the local segment timeline.
- Begin with <<<PREPEND>>> and finish with <<<END>>>. Never use JSON quoting, escape sequences, or a partial episode. Do not write anything outside the envelope.
"""


class RiverfieldEpisodeInstructions:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"request": ("STRING", {"forceInput": True}),
                             "native_guide": ("STRING", {"forceInput": True}),
                             "frame_count": ("INT", {"forceInput": True}),
                             "ref2va": ("BOOLEAN", {"forceInput": True})}}
    RETURN_TYPES = ("STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("system_prompt", "user_prompt", "max_length", "expected_segments")
    FUNCTION = "prepare"
    CATEGORY = CATEGORY

    def prepare(self, request, native_guide, frame_count, ref2va):
        req = json.loads(request)
        seconds = int(req["episode_seconds"])
        if frame_count < 1:
            raise ValueError("Super Prompt Generator: invalid clip frame count.")
        n = (seconds * FPS + frame_count - 1) // frame_count
        duration = frame_count / FPS
        remaining = seconds - (n - 1) * duration
        mode = (
            "REF2VA: use the supplied image references and the guide's real subject labels. "
            "In prepend preserve the shared subject_definitions, summary and retention_analysis, then open detailed_description: for the segment timeline. "
            "Use the actual provided reference mappings; do not invent reference assets. Include recurring character voice identities."
            if ref2va else
            "T2VA (FL2VA model, no new reference images): begin prepend with integrated_multimodal_description: "
            "then the art direction, world and character descriptions. Do not invent image alignment instructions or reference placeholders."
        )
        system = ("PRODUCTION MODE: use the plain-text output envelope at the end of this system prompt. "
                  "The native guide below determines shot content, not the outer response format.\n\n"
                  + native_guide + "\n\n" + PRODUCTION_RULES + "\n\n" + mode
                  + "\nReturn the production envelope only: <<<PREPEND>>> through <<<END>>>.")
        prompt = (f"Write the complete ordered production plan for the following brief.\n"
                  f"Mode: {'Ref2VA' if ref2va else 'text-only T2VA'}.\n"
                  f"Requested episode: {seconds} seconds. Exactly {n} clips. "
                  f"Every generated clip: {frame_count} frames at {FPS} fps ({duration:.3f} seconds). "
                  f"Final story beat at approximately {remaining:.3f} seconds within the final clip; "
                  f"hold an intentional ending until that clip ends.\n\n"
                  f"EPISODE BRIEF:\n{req['brief']}\n\n"
                  f"OUTPUT: exactly {n} <<<CLIP>>> blocks between <<<PROMPTS>>> and <<<APPEND>>>. "
                  "Begin <<<PREPEND>>> and finish <<<END>>>.")
        print(f"[Riverfield Production v0.2] {n} clips x {frame_count} frames; target {seconds}s, rendered total {n * duration:.3f}s.")
        return (system, prompt, int(req["max_output_tokens"]), n)


class RiverfieldEpisodeJSON:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"generated_json": ("STRING", {"forceInput": True}),
                             "expected_segments": ("INT", {"forceInput": True})}}
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prepend", "prompts", "append")
    FUNCTION = "parse"
    CATEGORY = CATEGORY

    @staticmethod
    def _unwrap(raw):
        raw = raw.strip().lstrip("\ufeff").strip()
        # Accept a complete reasoning prefix or one complete outer code fence.
        if raw.startswith("<think>") and "</think>" in raw:
            raw = raw.split("</think>", 1)[1].strip()
        fence = re.fullmatch(r"```(?:json|text|plaintext)?[ \t]*\r?\n([\s\S]*?)\r?\n```", raw, flags=re.IGNORECASE)
        return fence.group(1).strip() if fence else raw

    @staticmethod
    def _envelope(raw):
        marker = re.compile(r"^[ \t]*(?:\*\*)?<<<[ \t]*(PREPEND|PROMPTS|CLIP|APPEND|END)[ \t]*>>>(?:\*\*)?[ \t]*$", re.MULTILINE | re.IGNORECASE)
        marks = list(marker.finditer(raw))
        kinds = [m.group(1).upper() for m in marks]
        if len(kinds) < 4 or kinds[:2] != ["PREPEND", "PROMPTS"] or kinds[-2:] != ["APPEND", "END"] or any(k != "CLIP" for k in kinds[2:-2]):
            raise ValueError(f"invalid envelope marker order: {kinds[:24]} (expected PREPEND, PROMPTS, CLIP(s), APPEND, END)")
        if raw[:marks[0].start()].strip() or raw[marks[-1].end():].strip():
            raise ValueError("unexpected text outside the production envelope")
        chunks = [raw[m.end():marks[i+1].start()].strip() for i, m in enumerate(marks[:-1])]
        if len(kinds) > 4:
            if chunks[1]:
                raise ValueError("unexpected content before the first CLIP marker")
            clips = chunks[2:-1]
        else:
            # A model may omit only the CLIP markers. Accept if timelines can
            # still be separated unambiguously at their own [Shot 1] line.
            body = chunks[1]
            starts = list(re.finditer(r"^[ \t]*\[Shot 1\]", body, re.MULTILINE))
            if not starts or body[:starts[0].start()].strip():
                raise ValueError("missing CLIP separators and no unambiguous [Shot 1] lines")
            clips = [body[m.start():starts[i+1].start() if i+1<len(starts) else len(body)].strip()
                     for i, m in enumerate(starts)]
        return {"prepend": chunks[0], "prompts": clips, "append": chunks[-1]}

    @staticmethod
    def _diagnostic(raw, exc):
        # Local console only. Bounded preview, with exact JSON error context.
        if isinstance(exc, json.JSONDecodeError):
            p = exc.pos
            detail = repr(raw[max(0, p-150):min(len(raw), p+150)])
            print(f"[Riverfield Production v0.2] JSON error at char {p}: {exc.msg}; nearby: {detail}")
        preview = raw if len(raw) <= 5000 else raw[:2500] + "\n...[middle omitted]...\n" + raw[-2500:]
        print(f"[Riverfield Production v0.2] REJECTED model output ({len(raw)} chars): {exc}\n--- BEGIN RAW ---\n{preview}\n--- END RAW ---")

    def parse(self, generated_json, expected_segments):
        raw = self._unwrap(generated_json)
        try:
            # Support old strict JSON outputs for compatibility.
            if raw.startswith("{"):
                data = json.loads(raw)
                source = "JSON"
            else:
                data = self._envelope(raw)
                source = "delimited text"
            if not isinstance(data, dict) or set(data) != {"prepend", "prompts", "append"}:
                raise ValueError("expected exactly prepend, prompts, append")
            a, p, z = data["prepend"], data["prompts"], data["append"]
            if not isinstance(a, str) or not a.strip() or not isinstance(z, str) or not z.strip():
                raise ValueError("prepend and append must be nonempty strings")
            if not isinstance(p, list) or len(p) != expected_segments:
                got = len(p) if isinstance(p, list) else "not an array"
                raise ValueError(f"expected {expected_segments} clips, got {got}")
            lines = []
            for i, line in enumerate(p, 1):
                if not isinstance(line, str) or not line.strip():
                    raise ValueError(f"clip {i} is empty or not a string")
                line = " ".join(part.strip() for part in line.splitlines() if part.strip())
                if not line.startswith("[Shot 1]"):
                    raise ValueError(f"clip {i} must start with [Shot 1]")
                lines.append(line)
            # Python owns the JSON encoding: dialogue quotes and newlines no
            # longer need to be escaped by the language model.
            canonical = json.loads(json.dumps({"prepend": a.strip(), "prompts": lines, "append": z.strip()}, ensure_ascii=False))
        except (ValueError, TypeError) as exc:
            self._diagnostic(raw, exc)
            raise ValueError(f"Super Prompt Generator v0.2: {exc}. No videos generated. Inspect the RAW output in the console.") from exc
        print(f"[Riverfield Production v0.2] Validated {len(lines)} clips ({source} -> canonical JSON); passing three fields into Simple Prompt Batcher.")
        return (canonical["prepend"], "\n".join(canonical["prompts"]), canonical["append"])


class RiverfieldPromptPriority:
    """Lazy, list-preserving switch. Cached inactive list length cannot duplicate clips."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"super_enabled": ("BOOLEAN", {"forceInput": True}),
                             "legacy": ("STRING", {"lazy": True, "forceInput": True}),
                             "production": ("STRING", {"lazy": True, "forceInput": True})}}
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True,)
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "route"
    CATEGORY = CATEGORY

    @staticmethod
    def _selected(super_enabled):
        if not isinstance(super_enabled, (list, tuple)):
            super_enabled = [super_enabled]
        if len(super_enabled) != 1:
            raise ValueError("Super Prompt Generator: expected a single switch value.")
        return "production" if super_enabled[0] else "legacy"

    @staticmethod
    def _missing(values):
        return values is None or not values or all(v is None for v in values)

    def check_lazy_status(self, super_enabled, legacy=None, production=None):
        selected = self._selected(super_enabled)
        value = production if selected == "production" else legacy
        return [selected] if self._missing(value) else []

    def route(self, super_enabled, legacy=None, production=None):
        selected = self._selected(super_enabled)
        value = production if selected == "production" else legacy
        if self._missing(value) or any(not isinstance(x, str) for x in value):
            raise ValueError("Super Prompt Generator: missing selected prompt list.")
        return (list(value),)


class RiverfieldSamplerDWDCapture:
    """Run the native sampler and immediately capture this item's DWD pixels.

    Do not set INPUT_IS_LIST: Comfy maps the node over the prompt list, and
    every call captures its own pixels before the next sampling call starts.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",),
            "guider": ("GUIDER",),
            "sampler": ("SAMPLER",),
            "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT",),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "IMAGE")
    RETURN_NAMES = ("output", "denoised_output", "pixels")
    FUNCTION = "sample_and_capture"
    CATEGORY = CATEGORY

    def sample_and_capture(self, noise, guider, sampler, sigmas, latent_image):
        # Use the installed upstream implementations, not a copied sampler.
        import nodes
        from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced

        decoder_cls = nodes.NODE_CLASS_MAPPINGS.get("DWD Decode")
        if decoder_cls is None:
            raise RuntimeError("Riverfield DWD capture requires the installed piFlow DWD Decode node.")
        decoder = decoder_cls()
        decode = getattr(decoder, decoder.FUNCTION)

        execute = getattr(SamplerCustomAdvanced, "execute", None)
        if execute is None:
            execute = SamplerCustomAdvanced().sample
        result = execute(noise=noise, guider=guider, sampler=sampler,
                         sigmas=sigmas, latent_image=latent_image)
        outputs = getattr(result, "result", result)
        sampled, denoised = outputs
        # Decode the very same latent object before another sampler call can
        # evict it from piFlow's bounded pixel cache.
        pixels, = decode(samples=sampled)
        # Retain our own reference beyond piFlow cache eviction. Host memory
        # avoids holding all output frames on the compute device.
        pixels = pixels.detach().cpu()
        print(f"[Riverfield DWD Capture] Captured {pixels.shape[0]} frames immediately after sampling.")
        return (sampled, denoised, pixels)


NODE_CLASS_MAPPINGS = {
    "RiverfieldSamplerDWDCapture": RiverfieldSamplerDWDCapture,
    "RiverfieldEpisodeRequest": RiverfieldEpisodeRequest,
    "RiverfieldEpisodeInstructions": RiverfieldEpisodeInstructions,
    "RiverfieldEpisodeJSON": RiverfieldEpisodeJSON,
    "RiverfieldPromptPriority": RiverfieldPromptPriority,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RiverfieldSamplerDWDCapture": "Riverfield — Sampler + DWD Capture",
    "RiverfieldEpisodeRequest": "Riverfield — Episode Brief",
    "RiverfieldEpisodeInstructions": "Riverfield — Production Instructions",
    "RiverfieldEpisodeJSON": "Riverfield — Episode JSON to Batcher",
    "RiverfieldPromptPriority": "Riverfield — Super Prompt Priority",
}

# V7 production features. Keep all original V0.3 node IDs and code intact.
from .production import RiverfieldProductionSession, RiverfieldProductionPromptCache, RiverfieldEpisodeSampler

NODE_CLASS_MAPPINGS.update({
    "RiverfieldProductionSession": RiverfieldProductionSession,
    "RiverfieldProductionPromptCache": RiverfieldProductionPromptCache,
    "RiverfieldEpisodeSampler": RiverfieldEpisodeSampler,
})
NODE_DISPLAY_NAME_MAPPINGS.update({
    "RiverfieldProductionSession": "Riverfield — Production Session V7",
    "RiverfieldProductionPromptCache": "Riverfield — Durable Prompt List",
    "RiverfieldEpisodeSampler": "Riverfield — Sequential DWD Production",
})
