"""V7 production sessions: ordered native H3 sampling, durable capture, audio context.

No model or system-prompt modifications. The only experimental operation is
appending a previous H3 audio latent as a native minimax_refs audio block.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid
from contextlib import contextmanager

CATEGORY = "Riverfield/Production"
SCHEMA = 1
FPS = 24
AUDIO_LATENT_FPS = 40

def _sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()

def _one(xs, label):
    if not isinstance(xs, (list, tuple)):
        return xs
    if len(xs) != 1:
        raise ValueError(f"Riverfield V7: {label} must be a single value, got {len(xs)}")
    return xs[0]

def _list(xs, n, label):
    if not isinstance(xs, (list, tuple)):
        xs = [xs]
    if len(xs) == 1:
        return list(xs) * n
    if len(xs) != n:
        raise ValueError(f"Riverfield V7: {label} has {len(xs)} items, expected 1 or {n}")
    return list(xs)

def _session_dir(session):
    import folder_paths
    sid = session["session_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", sid):
        raise ValueError("Riverfield V7: session ID must be 1-80 letters, digits, underscores or hyphens.")
    base = Path(folder_paths.get_output_directory()).resolve() / "riverfield_sessions"
    base.mkdir(parents=True, exist_ok=True)
    path = base / sid
    if path.is_symlink():
        raise ValueError("Riverfield V7: session directory cannot be a symlink.")
    path.mkdir(exist_ok=True)
    return path

def _sync_dir(path):
    # POSIX durability. Windows does not support opening a directory this way.
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

def _atomic(path, writer):
    tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp{path.suffix}")
    try:
        writer(tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)

def _write_json(path, data):
    _atomic(path, lambda p: p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"))

def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

@contextmanager
def _lock(directory):
    # Comfy queues are normally serial. Prevent concurrent writers on Linux.
    f = (directory / ".lock").open("a+b")
    try:
        if os.name == "posix":
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Riverfield V7: session already in use.") from exc
        yield
    finally:
        f.close()

def _file_identity(class_type, key, value):
    # Detect changed reference bytes even when the image filename stays fixed.
    if class_type == "LoadImage" and key == "image" and isinstance(value, str):
        import folder_paths
        p = Path(folder_paths.get_annotated_filepath(value))
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024*1024), b""):
                    h.update(chunk)
            return {"value": value, "sha256": h.hexdigest()}
    # Avoid hashing tens of GB of weights for every run, but capture file
    # identity (name, size, mtime) for conventional model loader inputs.
    if isinstance(value, str) and value.endswith((".safetensors", ".gguf", ".ckpt", ".pt")):
        import folder_paths
        for category in ("diffusion_models", "unet", "text_encoders", "clip", "vae", "loras", "checkpoints"):
            try:
                p = folder_paths.get_full_path(category, value)
                if p:
                    st = os.stat(p)
                    return {"value": value, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
            except (KeyError, OSError):
                pass
    return value

def _graph_signature(graph, uid, inputs):
    """Hash expanded API dependency subgraph; ignore UI positions and resume controls.
    Refuse when the actual dependency graph is unavailable rather than mix runs.
    """
    uid = str(uid)
    if not isinstance(graph, dict) or uid not in graph:
        raise ValueError("Riverfield V7: expanded API prompt unavailable; cannot safely resume.")
    memo, active = {}, set()
    def node(nid):
        nid = str(nid)
        if nid in memo:
            return memo[nid]
        if nid in active:
            raise ValueError("Riverfield V7: cycle in production dependency graph.")
        active.add(nid)
        d = graph[nid]
        kind = d["class_type"]
        ins = d.get("inputs", {})
        if kind == "RiverfieldProductionSession":
            # These execution-only controls may change between runs.
            ins = {k:v for k,v in ins.items() if k == "audio_context_seconds"}
        value = [kind, {k: val(v, kind, k) for k,v in sorted(ins.items())}]
        memo[nid] = _sha(value)
        active.remove(nid)
        return memo[nid]
    def val(v, kind, key):
        if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] in graph and isinstance(v[1], int):
            return {"dependency": node(v[0]), "slot": v[1]}
        if isinstance(v, dict):
            return {k:val(x,kind,k) for k,x in sorted(v.items())}
        if isinstance(v, list):
            return [val(x,kind,key) for x in v]
        return _file_identity(kind,key,v)
    root = graph[uid]
    return _sha({k:val(root["inputs"][k],root["class_type"],k) for k in inputs})

class RiverfieldProductionSession:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "session_id": ("STRING", {"default": "episode_001", "multiline": False}),
            "mode": (["resume", "regenerate", "off"], {"default": "resume"}),
            "regenerate_segment": ("INT", {"default": 1, "min": 1, "max": 100000}),
            "regenerate_seed_offset": ("INT", {"default": 1, "min": 0, "max": 2147483647}),
            "audio_context_seconds": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.25}),
            "save_clip_mp4": ("BOOLEAN", {"default": True}),
        }}
    RETURN_TYPES = ("RIVERFIELD_SESSION",)
    RETURN_NAMES = ("session",)
    FUNCTION = "configure"
    CATEGORY = CATEGORY

    def configure(self, session_id, mode, regenerate_segment, regenerate_seed_offset, audio_context_seconds, save_clip_mp4):
        if mode not in {"resume","regenerate","off"}:
            raise ValueError("Riverfield V7: invalid mode.")
        if not 0 <= audio_context_seconds <= 3:
            raise ValueError("Riverfield V7: audio context must be 0–3 seconds.")
        cfg = dict(session_id=session_id.strip(), mode=mode, regenerate_segment=int(regenerate_segment),
                   regenerate_seed_offset=int(regenerate_seed_offset), audio_context_seconds=float(audio_context_seconds),
                   save_clip_mp4=bool(save_clip_mp4))
        if mode != "off":
            _session_dir(cfg)
        return (cfg,)

class RiverfieldProductionPromptCache:
    """Persist exact selected native strings. A resume never asks the LLM again."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "session": ("RIVERFIELD_SESSION",),
            "prompts": ("STRING", {"lazy": True, "forceInput": True}),
        }, "hidden": {"api_prompt":"PROMPT", "unique_id":"UNIQUE_ID"}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "route"
    CATEGORY = CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def _existing(self, session, api_prompt, unique_id):
        if session["mode"] == "off":
            return None
        path = _session_dir(session) / "plan.json"
        sig = _graph_signature(api_prompt, unique_id, ("prompts",))
        if not path.exists():
            if session["mode"] == "regenerate":
                raise ValueError("Riverfield V7: no saved plan. Run resume first.")
            return None
        data = _read_json(path)
        if data.get("schema") != SCHEMA or data.get("source") != sig:
            raise ValueError("Riverfield V7: prompt/reference inputs changed. Use a new session ID (or restore original settings).")
        prompts = data.get("prompts")
        if not isinstance(prompts,list) or not prompts or any(not isinstance(p,str) or not p.strip() for p in prompts) or data.get("digest") != _sha(prompts):
            raise ValueError("Riverfield V7: invalid or damaged saved prompt plan.")
        return prompts

    def check_lazy_status(self, session, prompts=None, api_prompt=None, unique_id=None):
        cfg = _one(session,"session")
        existing = self._existing(cfg, _one(api_prompt,"API prompt"), _one(unique_id,"node ID"))
        if existing is not None:
            return []
        return ["prompts"] if not prompts or all(p is None for p in prompts) else []

    def route(self, session, prompts=None, api_prompt=None, unique_id=None):
        cfg = _one(session,"session")
        graph, uid = _one(api_prompt,"API prompt"), _one(unique_id,"node ID")
        if cfg["mode"] != "off":
            directory = _session_dir(cfg)
            with _lock(directory):
                existing = self._existing(cfg,graph,uid)
                if existing is not None:
                    print(f"[Riverfield V7] Restored {len(existing)} exact prompts from {directory.name}; writer skipped.")
                    return (existing,)
                self._validate(prompts)
                _write_json(directory/"plan.json",dict(schema=SCHEMA,source=_graph_signature(graph,uid,("prompts",)),
                                                       prompts=list(prompts),digest=_sha(list(prompts))))
                print(f"[Riverfield V7] Saved {len(prompts)} exact prompts to {directory / 'plan.json'}")
        else:
            self._validate(prompts)
        return (list(prompts),)

    @staticmethod
    def _validate(prompts):
        if not isinstance(prompts,(list,tuple)) or not prompts or any(not isinstance(p,str) or not p.strip() for p in prompts):
            raise ValueError("Riverfield V7: selected prompt list is empty or invalid.")

def _audio_latent(latent):
    s = latent["samples"]
    if not getattr(s,"is_nested",False):
        raise ValueError("Riverfield V7: expected H3 joint AV latent, not a single stream.")
    parts = list(s.unbind())
    if len(parts)!=2 or parts[0].ndim!=5 or parts[0].shape[1]!=24 or parts[1].ndim!=4 or tuple(parts[1].shape[:3])!=(1,32,2):
        raise ValueError("Riverfield V7: unsupported H3 AV latent layout.")
    return parts[1]

def _with_audio_context(guider, tail):
    if tail is None:
        return guider
    original = getattr(guider,"original_conds",None)
    if not isinstance(original,dict) or not original.get("positive"):
        raise RuntimeError("Riverfield V7: native BasicGuider original_conds unavailable.")
    result = copy.copy(guider)
    result.original_conds = {}
    # Native CFGGuider stores converted condition dictionaries, not raw CLIP pairs.
    # Append after existing references: target audio begins immediately after tail.
    for name, entries in original.items():
        patched = []
        for entry in entries:
            item = dict(entry)
            refs = list(item.get("minimax_refs") or [])
            refs.append({"kind":"audio","ref_audio_t":int(tail.shape[-1]),"audio_latent":tail})
            item["minimax_refs"] = refs
            patched.append(item)
        result.original_conds[name] = patched
    return result

def _tail(audio, seconds):
    count = min(audio.shape[-1],round(seconds*AUDIO_LATENT_FPS))
    return audio[..., -count:].detach().cpu().clone() if count else None

def _torch_save(path, data):
    import torch
    _atomic(path, lambda p: torch.save(data,p))

def _torch_load(path):
    import torch
    # Only tensors and simple primitive containers; no pickle class execution.
    return torch.load(path,map_location="cpu",weights_only=True,mmap=True)

def _native_audio(audio_vae, latent):
    from comfy_extras.nodes_audio import VAEDecodeAudio
    result = VAEDecodeAudio.execute(vae=audio_vae,samples={"samples":latent})
    audio, = getattr(result,"result",result)
    return {"waveform":audio["waveform"].detach().cpu(), "sample_rate":int(audio["sample_rate"])}

def _preview(path, pixels, audio):
    from comfy_extras.nodes_video import CreateVideo, Types
    result = CreateVideo.execute(images=pixels,fps=FPS,audio=audio,bit_depth="auto",color_space="sRGB",codec="none",chroma_subsampling="auto")
    video, = getattr(result,"result",result)
    _atomic(path,lambda p: video.save_to(str(p),format=Types.VideoContainer("mp4"),codec=Types.VideoCodec("h264")))

def _checkpoint_path(directory, i):
    return directory / f"segment_{i:04d}.pt"

def _load_clip(path, index, signature, prompt, frames, shape):
    data = _torch_load(path)
    if data.get("schema")!=SCHEMA or data.get("index")!=index or data.get("render")!=signature or data.get("prompt")!=_sha(prompt):
        raise ValueError(f"Riverfield V7: checkpoint {index} does not belong to this production.")
    pix, aud = data["pixels"],data["audio_latent"]
    if pix.ndim!=4 or tuple(pix.shape)!=(frames,*shape,3) or aud.ndim!=4 or tuple(aud.shape[:3])!=(1,32,2) or aud.shape[-1]!=round(frames*40/24):
        raise ValueError(f"Riverfield V7: incorrect tensor layout in checkpoint {index}.")
    return data

def _render_shape(latent):
    a = _audio_latent(latent)
    v = latent["samples"].unbind()[0]
    t = int(v.shape[2])
    frames = sum((1,4,4,4,4)[i%5] for i in range(t))
    if a.shape[-1]!=round(frames*40/24):
        raise ValueError("Riverfield V7: video/audio time axes are not aligned.")
    return frames,(int(v.shape[3])*16,int(v.shape[4])*16)

class RiverfieldEpisodeSampler:
    """Own the entire ordered list; each successful DWD capture commits before next clip."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "noise":("NOISE",), "guider":("GUIDER",), "sampler":("SAMPLER",),
            "sigmas":("SIGMAS",), "latent_image":("LATENT",),
            "audio_vae":("VAE",), "session":("RIVERFIELD_SESSION",),
            "prompts":("STRING",{"forceInput":True}),
        }, "hidden":{"api_prompt":"PROMPT","unique_id":"UNIQUE_ID"}}
    RETURN_TYPES=("IMAGE","AUDIO")
    RETURN_NAMES=("pixels","audio")
    INPUT_IS_LIST=True
    OUTPUT_IS_LIST=(True,True)
    FUNCTION="render"
    CATEGORY=CATEGORY

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def render(self, noise, guider, sampler, sigmas, latent_image, audio_vae, session, prompts, api_prompt=None, unique_id=None):
        cfg = _one(session,"session")
        RiverfieldProductionPromptCache._validate(prompts)
        count=len(prompts)
        items = [_list(x,count,k) for k,x in zip(("noise","guider","sampler","sigmas","latent","audio VAE"),(noise,guider,sampler,sigmas,latent_image,audio_vae))]
        graph, uid = _one(api_prompt,"API prompt"), _one(unique_id,"node ID")
        if cfg["mode"]=="off":
            return self._run(cfg,prompts,items,None,None)
        directory = _session_dir(cfg)
        with _lock(directory):
            signature = _sha([_graph_signature(graph,uid,("noise","guider","sampler","sigmas","latent_image","audio_vae")),
                              _sha(list(prompts)),cfg["audio_context_seconds"]])
            plan = _read_json(directory/"plan.json")
            if plan["digest"]!=_sha(list(prompts)):
                raise ValueError("Riverfield V7: sampler received prompts inconsistent with saved plan.")
            render_path=directory/"render.json"
            manifest=dict(schema=SCHEMA,signature=signature,segments=count,prompts=plan["digest"])
            if render_path.exists():
                if _read_json(render_path)!=manifest:
                    raise ValueError("Riverfield V7: render settings changed (seed/model/resolution/steps/audio context/reference). Use a new session ID.")
            else:
                if cfg["mode"]=="regenerate":
                    raise ValueError("Riverfield V7: no saved render. Run resume first.")
                _write_json(render_path,manifest)
            return self._run(cfg,prompts,items,directory,signature)

    def _run(self,cfg,prompts,items,directory,signature):
        from . import RiverfieldSamplerDWDCapture
        import comfy.model_management
        count=len(prompts)
        target=cfg["regenerate_segment"] if cfg["mode"]=="regenerate" else None
        if target is not None:
            if not 1<=target<=count:
                raise ValueError(f"Riverfield V7: segment number must be 1–{count}.")
            missing=[i for i in range(1,count+1) if i!=target and not _checkpoint_path(directory,i).is_file()]
            if missing:
                raise ValueError(f"Riverfield V7: other segments missing {missing}; resume first.")
        images,audios,tail=[],[],None
        # Validate existing checkpoint metadata before spending GPU time in selective mode.
        if target is not None:
            for i in range(1,count+1):
                if i==target: continue
                f,sh=_render_shape(items[4][i-1])
                data=_load_clip(_checkpoint_path(directory,i),i,signature,prompts[i-1],f,sh)
                del data
        for i,(n,g,s,si,latent,vae,prompt) in enumerate(zip(*items,prompts),1):
            comfy.model_management.throw_exception_if_processing_interrupted()
            frames,shape=_render_shape(latent)
            path=_checkpoint_path(directory,i) if directory else None
            if path and path.exists() and i!=target:
                try:
                    data=_load_clip(path,i,signature,prompt,frames,shape)
                except Exception as exc:
                    raise RuntimeError(f"Riverfield V7: cannot restore segment {i}; regenerate that segment explicitly.") from exc
                print(f"[Riverfield V7] {i}/{count} RESTORED (no sampling).")
            else:
                if path:
                    needed=frames*shape[0]*shape[1]*3*4 + 64*1024**2
                    if shutil.disk_usage(directory).free<needed:
                        raise RuntimeError(f"Riverfield V7: insufficient disk space before segment {i}; need approximately {needed/1e9:.2f} GB free.")
                seed=int(getattr(n,"seed",0))
                if i==target:
                    n=copy.copy(n)
                    n.seed=(seed+cfg["regenerate_seed_offset"])%(2**64)
                    seed=n.seed
                guided=_with_audio_context(g,tail)
                print(f"[Riverfield V7] {i}/{count} SAMPLING seed={seed}; previous audio context={0 if tail is None else tail.shape[-1]} latent frames.")
                sampled,_,pixels=RiverfieldSamplerDWDCapture().sample_and_capture(n,guided,s,si,latent)
                audio_latent=_audio_latent(sampled).detach().cpu().clone()
                pixels=pixels.detach().cpu().contiguous()
                if pixels.storage_offset() or pixels.untyped_storage().nbytes() != pixels.numel()*pixels.element_size():
                    pixels=pixels.clone()
                if tuple(pixels.shape)!=(frames,*shape,3):
                    raise ValueError(f"Riverfield V7: DWD returned unexpected shape {tuple(pixels.shape)}.")
                data=dict(schema=SCHEMA,index=i,render=signature,prompt=_sha(prompt),seed=seed,
                          revision=uuid.uuid4().hex,pixels=pixels,audio_latent=audio_latent)
                if path:
                    _torch_save(path,data)
                    print(f"[Riverfield V7] {i}/{count} CHECKPOINT COMMITTED: {path.name}")
                del sampled,_
            pixels,audio_latent=data["pixels"],data["audio_latent"]
            # Checkpoint is already durable, so a failed audio VAE / MP4 can be
            # retried on resume without any diffusion sampling.
            audio_path=directory/f"segment_{i:04d}_audio.pt" if directory else None
            audio=None
            if audio_path and audio_path.exists():
                try:
                    cached=_torch_load(audio_path)
                    if cached.get("revision")==data["revision"]:
                        audio=cached["audio"]
                except (RuntimeError, OSError, ValueError, KeyError):
                    pass
            if audio is None:
                audio=_native_audio(vae,audio_latent)
                if audio_path:
                    _torch_save(audio_path,dict(revision=data["revision"],audio=audio))
            if directory and cfg["save_clip_mp4"]:
                preview=directory/f"segment_{i:04d}.mp4"
                meta=directory/f"segment_{i:04d}_preview.json"
                try:
                    current=preview.is_file() and meta.is_file() and _read_json(meta).get("revision")==data["revision"]
                except (ValueError,OSError):
                    current=False
                if not current:
                    _preview(preview,pixels,audio)
                    _write_json(meta,dict(revision=data["revision"]))
            tail=_tail(audio_latent,cfg["audio_context_seconds"])
            images.append(pixels)
            audios.append(audio)
        if target is not None:
            print(f"[Riverfield V7] Replaced ONLY segment {target}; later saved clips remain unchanged (audio seam may need review).")
        return (images,audios)
