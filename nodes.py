import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import soundfile as sf
import torch
from PIL import Image
from typing_extensions import override

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, InputImpl, io, ui


NODE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = NODE_DIR / "config.json"
VIDU_S3_MODEL = io.Custom("VIDU_S3_MODEL")
WEIGHT_SOURCE_OPTIONS = ["official_cache", "loccraft_nvfp4_experimental"]
LOCRAFT_ENV_KEYS = ("VIDU_S3_LOCRAFT_BACKBONE", "VIDU_S3_LOCRAFT_REFINER")


def _local_config():
    candidates = []
    try:
        candidates.append(Path(folder_paths.get_user_directory()) / "vidu-s3.json")
    except Exception:
        pass
    candidates.append(CONFIG_PATH)
    for path in candidates:
        try:
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return {}


def _configured_path(config, env_name, config_name):
    value = os.environ.get(env_name) or config.get(config_name)
    return Path(value).expanduser() if value else None


def _first_existing(candidates):
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _default_nvfp4_root(config):
    configured = _configured_path(config, "VIDU_S3_NVFP4_ROOT", "nvfp4_root")
    if configured:
        return configured
    return _first_existing((
        NODE_DIR / "vidu-s3-single-gpu-nvfp4",
        NODE_DIR / "nvfp4-src",  # legacy in-package development layout
    ))


def _default_vidu_root(config, nvfp4_root):
    configured = _configured_path(config, "VIDU_S3_VIDU_ROOT", "vidu_root")
    if configured:
        return configured
    return _first_existing((
        nvfp4_root / "vidu-s3-workspace" / "Vidu-S3",
        nvfp4_root.parent / "Vidu-S3",  # side-by-side development checkout
        NODE_DIR / "Vidu-S3",  # legacy in-package development layout
    ))


def _default_model_root(config, nvfp4_root):
    configured = _configured_path(config, "VIDU_S3_MODEL_ROOT", "model_root")
    if configured:
        return configured
    models_dir = getattr(folder_paths, "models_dir", None)
    preferred = Path(models_dir) / "vidu-s3-nvfp4" if models_dir else None
    if preferred and preferred.exists():
        return preferred
    # Existing development installations keep working, but new zero-configuration
    # installs follow the normal ComfyUI models-directory convention.
    for legacy in (
        nvfp4_root / "vidu-s3-workspace" / "models",
        NODE_DIR / "models" / "vidu-s3",
    ):
        if legacy.exists():
            return legacy
    return preferred or nvfp4_root / "vidu-s3-workspace" / "models"


def _image_file(image, path):
    frame = image[0].detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    Image.fromarray(frame[..., :3], "RGB").save(path)


def _audio_file(audio, path):
    waveform = audio["waveform"].detach().cpu().float()
    if waveform.ndim != 3 or waveform.shape[0] != 1:
        raise ValueError("Vidu S3 Avatar expects one audio clip")
    samples = waveform[0].T.numpy()
    sf.write(path, samples, int(audio["sample_rate"]), subtype="PCM_16")


def _weight_env(model_root, weight_source):
    if weight_source == "official_cache":
        return {}
    if weight_source != "loccraft_nvfp4_experimental":
        raise ValueError(f"Unknown Vidu weight source: {weight_source}")
    config = _local_config()
    loccraft_dir = Path(model_root) / "loccraft"
    backbone = (_configured_path(config, "VIDU_S3_LOCRAFT_BACKBONE", "loccraft_backbone")
                or _first_existing((
                    loccraft_dir / "vidu_s3_avatar_mini_backbone_nvfp4.safetensors",
                    loccraft_dir / "diffusion_models" / "vidu_s3_avatar_mini_backbone_nvfp4.safetensors")))
    refiner = (_configured_path(config, "VIDU_S3_LOCRAFT_REFINER", "loccraft_refiner")
               or _first_existing((
                   loccraft_dir / "vidu_s3_avatar_refiner_nvfp4.safetensors",
                   loccraft_dir / "diffusion_models" / "vidu_s3_avatar_refiner_nvfp4.safetensors")))
    missing = [str(path) for path in (backbone, refiner) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing loccraft NVFP4 weights: " + "; ".join(missing) +
            ". Put them under models/vidu-s3/loccraft or set loccraft_backbone/loccraft_refiner in vidu-s3.json."
        )
    env = {"VIDU_S3_LOCRAFT_BACKBONE": str(backbone), "VIDU_S3_LOCRAFT_REFINER": str(refiner)}
    wan = (_configured_path(config, "VIDU_S3_WAN_ENCODER", "loccraft_wan_encoder")
           or _first_existing((
               loccraft_dir / "vidu_s3_wan22_encoder_bf16.safetensors",
               loccraft_dir / "vae" / "vidu_s3_wan22_encoder_bf16.safetensors")))
    if wan.is_file():
        env["VIDU_S3_WAN_ENCODER"] = str(wan)
    t5 = (_configured_path(config, "VIDU_S3_T5GEMMA_INT4", "loccraft_t5gemma_int4")
          or loccraft_dir / "text_encoders" / "vidu_s3_t5gemma_9b_int4")
    if (t5 / "vidu_s3_t5gemma_9b_int4.safetensors").is_file():
        env["VIDU_S3_T5GEMMA_INT4"] = str(t5)
    return env


def _validate_paths(vidu_root, nvfp4_root, model_root):
    runner = nvfp4_root / "scripts" / "run_avatar_mini.py"
    for path, label in ((runner, "runner"), (vidu_root / "engine", "Vidu engine"), (model_root / "avatar-mini", "Avatar weights")):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")


def _paths(vidu_root=None, nvfp4_root=None, model_root=None):
    config = _local_config()
    nvfp4_root = Path(nvfp4_root).expanduser() if nvfp4_root else _default_nvfp4_root(config)
    vidu_root = Path(vidu_root).expanduser() if vidu_root else _default_vidu_root(config, nvfp4_root)
    model_root = Path(model_root).expanduser() if model_root else _default_model_root(config, nvfp4_root)
    _validate_paths(vidu_root, nvfp4_root, model_root)
    return vidu_root, nvfp4_root, model_root


def _log_tail(path, count=20):
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:])
    except OSError:
        return ""


class ViduWorker:
    def __init__(self, vidu_root, nvfp4_root, model_root, weight_source="loccraft_nvfp4_experimental"):
        self.lock = threading.Lock()
        output_dir = Path(folder_paths.get_output_directory()) / "vidu-s3"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = output_dir / "worker.log"
        self.stderr = self.log_path.open("ab")
        env = os.environ.copy()
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        env.pop("PYTORCH_ALLOC_CONF", None)
        env["PYTHONPATH"] = os.pathsep.join((str(nvfp4_root), str(vidu_root), env.get("PYTHONPATH", "")))
        for key in LOCRAFT_ENV_KEYS:
            env.pop(key, None)
        env.update(_weight_env(model_root, weight_source))
        env.update({
            "VIDU_FUSE_NVFP4_SWIGLU": "1",
            "VIDU_PACK_STATIC_KV": "1",
            "VIDU_PACK_EXTERNAL_HISTORY": "1",
            "VIDU_VAE_CUDNN_BENCHMARK": "1",
            "VIDU_VAE_FUSE_RMS_SILU": "1",
            "VIDU_VAE_CHANNELS_LAST": "1",
            "VIDU_VAE_CL_RMS": "1",
            "VIDU_VAE_FUSED_FINALIZE": "1",
            "VIDU_VAE_FIXED_TEMPORAL_CACHE": "1",
            "VIDU_VAE_SKIP_RESIDUAL_CLONE": "1",
            "VIDU_VAE_BFLOAT16_UPSAMPLE": "1",
            "VIDU_VAE_NATIVE_CONV_PADDING": "1",
            "VIDU_VAE_SINGLE_FRAME_CONV2D": "1",
        })
        worker = Path(__file__).with_name("worker.py")
        self.process = subprocess.Popen(
            [sys.executable, str(worker), str(nvfp4_root), str(vidu_root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        self.stdout_queue = queue.Queue()
        self.stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self.stdout_thread.start()

    def _read_stdout(self):
        for line in self.process.stdout:
            self.stdout_queue.put(line)
        self.stdout_queue.put("")

    def interrupt(self):
        if self.process.poll() is None:
            self.process.kill()

    def request(self, payload, progress_callback=None):
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError(f"Vidu worker exited with code {self.process.returncode}; see {self.log_path}")
            try:
                self.process.stdin.write(json.dumps(payload) + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise RuntimeError(f"Vidu worker communication failed; see {self.log_path}") from error
            while True:
                try:
                    line = self.stdout_queue.get(timeout=0.2)
                except queue.Empty:
                    if comfy.model_management.processing_interrupted():
                        self.interrupt()
                        raise comfy.model_management.InterruptProcessingException()
                    continue
                if not line:
                    raise RuntimeError(f"Vidu worker exited without a response; see {self.log_path}")
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    self.stderr.write(f"[worker stdout] {line}".encode("utf-8", errors="replace"))
                    self.stderr.flush()
                    continue
                if message.get("event") == "progress":
                    if progress_callback is not None:
                        progress_callback(message.get("value", 0), message.get("total", 100), message.get("stage", ""))
                    continue
                if not message.get("ok"):
                    raise RuntimeError(message.get("error") or "Vidu worker request failed")
                return message

    def shutdown(self):
        if self.process.poll() is None:
            try:
                self.request({"cmd": "shutdown"})
            except RuntimeError:
                self.process.kill()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.stderr.close()


_WORKERS = {}
_WORKERS_LOCK = threading.Lock()


def _worker_key(vidu_root, nvfp4_root, model_root, weight_source="loccraft_nvfp4_experimental"):
    return (*tuple(str(Path(path).resolve()) for path in (vidu_root, nvfp4_root, model_root)), weight_source)


def _get_worker(vidu_root, nvfp4_root, model_root, weight_source="loccraft_nvfp4_experimental"):
    key = _worker_key(vidu_root, nvfp4_root, model_root, weight_source)
    conflicting = []
    with _WORKERS_LOCK:
        worker = _WORKERS.get(key)
        if worker is not None and worker.process.poll() is not None:
            _WORKERS.pop(key, None)
            worker = None
        if worker is None:
            # Do not keep official and experimental weight copies resident at once.
            for old_key, old_worker in list(_WORKERS.items()):
                if old_key[:3] == key[:3] and old_key[3] != weight_source:
                    conflicting.append((old_key, _WORKERS.pop(old_key)))
            worker = ViduWorker(vidu_root, nvfp4_root, model_root, weight_source)
            _WORKERS[key] = worker
    for _, old_worker in conflicting:
        old_worker.shutdown()
    return key, worker


def _shutdown_worker(key):
    with _WORKERS_LOCK:
        worker = _WORKERS.pop(key, None)
    if worker is not None:
        worker.shutdown()


def _prepare_job(image, audio, prompt):
    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    output_root = Path(folder_paths.get_output_directory())
    job = output_root / "vidu-s3" / time.strftime("%Y%m%d") / f"avatar-{uuid.uuid4().hex[:12]}"
    job.mkdir(parents=True, exist_ok=True)
    image_path = job / "input.png"
    audio_path = job / "input.wav"
    prompt_path = job / "prompt.txt"
    _image_file(image, image_path)
    _audio_file(audio, audio_path)
    prompt_path.write_text(prompt, encoding="utf-8")
    return output_root, job, image_path, audio_path, prompt_path


def _generation_args(vidu_root, model_root, job, image_path, audio_path, prompt_path,
                     duration, seed, resolution, use_refiner, cuda_graph, memory_mode="performance", kv_cache="default"):
    resolution = str(resolution).split("（", 1)[0]
    args = [
        "--vidu-root", str(vidu_root),
        "--model-root", str(model_root),
        "--out-dir", str(job),
        "--image", str(image_path),
        "--audio", str(audio_path),
        "--prompt-file", str(prompt_path),
        "--duration", str(duration),
        "--seed", str(seed),
        "--resolution", str(resolution),
        "--quant-backend", "nvfp4",
        "--quant-cache-dir", str(model_root / "quant_cache"),
        "--no-save-quant-cache",
    ]
    args.extend(["--memory-mode", memory_mode])
    if kv_cache != "default":
        args.extend(["--kv-cache-max-frames", kv_cache])
    if cuda_graph and memory_mode != "low_vram":
        args.append("--cuda-graph")
    if memory_mode == "low_vram":
        args.append("--no-refiner-cuda-graph")
    if memory_mode == "performance":
        args.append("--overlap-pipeline")
    if use_refiner:
        args.extend(["--refiner-quant-backend", "nvfp4", "--no-also-no-refiner"])
        avatar_sizes = {"384": ("384", "640"), "416": ("416", "704"), "448": ("448", "736"), "480": ("480", "800"), "512": ("512", "864")}
        if str(resolution) in avatar_sizes:
            args.extend(["--avatar-size", *avatar_sizes[str(resolution)]])
    else:
        args.append("--skip-refiner")
    return args


def _generate(worker, args, job, duration, use_refiner):
    log_path = job / "run.log"
    backbone_chunks = round(2 * duration) + 1
    output_chunks = max(1, backbone_chunks - 2) if use_refiner else backbone_chunks
    bar = comfy.utils.ProgressBar(100)
    bar.update_absolute(0)

    def update(value, total, stage):
        bar.update_absolute(min(99.0, float(value)), 100)

    worker.request({
        "cmd": "generate",
        "args": args,
        "log": str(log_path),
        "backbone_chunks": backbone_chunks,
        "output_chunks": output_chunks,
    }, progress_callback=update)
    bar.update_absolute(100)
    return log_path


def _video_output(output_root, job, use_refiner):
    expected = job / ("avatar_mini_full.mp4" if use_refiner else "avatar_mini_no_refiner.mp4")
    if not expected.is_file():
        raise RuntimeError(f"Vidu S3 generation failed. Log: {job / 'run.log'}\n{_log_tail(job / 'run.log')}")
    video = InputImpl.VideoFromFile(str(expected))
    try:
        subfolder = expected.parent.relative_to(output_root).as_posix()
    except ValueError:
        subfolder = ""
    preview = ui.PreviewVideo([ui.SavedResult(expected.name, subfolder, io.FolderType.output)])
    return io.NodeOutput(video, ui=preview)


class ViduS3ModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ViduS3ModelLoader",
            display_name="Vidu S3 Model Loader",
            category="video/vidu",
            description="Start the persistent Vidu worker and preload the Avatar backbone, optionally the refiner.",
            inputs=[
                io.Boolean.Input("load_refiner", default=False, tooltip="Also preload the Avatar refiner."),
                io.Combo.Input("weight_source", options=WEIGHT_SOURCE_OPTIONS, default="loccraft_nvfp4_experimental", tooltip="official_cache: current stable converted cache. loccraft_nvfp4_experimental: lower VRAM/download experimental direct NVFP4 weights."),
            ],
            outputs=[VIDU_S3_MODEL.Output()],
        )

    @classmethod
    def execute(cls, load_refiner, weight_source="loccraft_nvfp4_experimental") -> io.NodeOutput:
        vidu_root, nvfp4_root, model_root = _paths()
        key, worker = _get_worker(vidu_root, nvfp4_root, model_root, weight_source)
        bar = comfy.utils.ProgressBar(100)
        bar.update_absolute(0)
        response = worker.request({
            "cmd": "preload",
            "model_root": str(model_root),
            "load_refiner": load_refiner,
        })
        bar.update_absolute(100)
        return io.NodeOutput({
            "key": key,
            "worker": worker,
            "vidu_root": vidu_root,
            "nvfp4_root": nvfp4_root,
            "model_root": model_root,
            "refiner_preloaded": load_refiner,
            "weight_source": weight_source,
            "preload": response,
        })


class ViduS3AvatarMiniSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ViduS3AvatarMiniSampler",
            display_name="Vidu S3 Avatar Mini Sampler",
            category="video/vidu",
            description="Generate a Vidu S3 Avatar Mini talking video using a loaded Vidu model worker.",
            inputs=[
                VIDU_S3_MODEL.Input("model"),
                io.Image.Input("image", tooltip="First-frame portrait"),
                io.Audio.Input("audio", tooltip="Driving audio"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=False, tooltip="Caption text or Avatar timeline JSON"),
                io.Float.Input("duration", default=4.0, min=1.0, max=300.0, step=0.5),
                io.Int.Input("seed", default=0, min=0, max=2**63 - 1),
                io.Combo.Input("resolution", options=["384（384×640）", "416（416×704）", "448（448×736）", "480（480×800）", "512（512×864）"], default="384（384×640）"),
                io.Boolean.Input("use_refiner", default=False, tooltip="Use the Avatar refiner. Much slower and uses substantially more VRAM."),
                io.Boolean.Input("cuda_graph", default=True, tooltip="Capture and replay backbone CUDA graphs after cache warm-up. Usually faster for longer generations."),
                io.Boolean.Input("unload_after_generate", default=False, tooltip="Stop the worker and release resident model VRAM after this generation."),
                io.Combo.Input("memory_mode", options=["performance", "balanced", "low_vram"], default="performance", tooltip="performance: fastest overlap. balanced: staged with CUDA graphs and lower peak. low_vram: staged without CUDA graphs, slowest but lowest peak."),
                io.Combo.Input("kv_cache", options=["default", "16", "13", "10", "7"], default="default", tooltip="Advanced: shorten backbone temporal KV cache to reduce VRAM. Lower values may reduce motion/context consistency."),
            ],
            outputs=[io.Video.Output()],
        )

    @classmethod
    def execute(cls, model, image, audio, prompt, duration, seed, resolution, use_refiner,
                cuda_graph, unload_after_generate, memory_mode="performance", kv_cache="default") -> io.NodeOutput:
        worker = model["worker"]
        key = model["key"]
        vidu_root = model["vidu_root"]
        model_root = model["model_root"]
        output_root, job, image_path, audio_path, prompt_path = _prepare_job(image, audio, prompt)
        args = _generation_args(vidu_root, model_root, job, image_path, audio_path, prompt_path,
                                duration, seed, resolution, use_refiner, cuda_graph, memory_mode, kv_cache)
        try:
            _generate(worker, args, job, duration, use_refiner)
        finally:
            if unload_after_generate:
                _shutdown_worker(key)
        return _video_output(output_root, job, use_refiner)


class ViduS3AvatarMini(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ViduS3AvatarMini",
            display_name="Vidu S3 Avatar Mini (All-in-One)",
            category="video/vidu",
            description="Generate a Vidu S3 Avatar Mini talking video with the local single-GPU NVFP4 pipeline.",
            inputs=[
                io.Image.Input("image", tooltip="First-frame portrait"),
                io.Audio.Input("audio", tooltip="Driving audio"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=False, tooltip="Caption text or Avatar timeline JSON"),
                io.Float.Input("duration", default=4.0, min=1.0, max=300.0, step=0.5),
                io.Int.Input("seed", default=0, min=0, max=2**63 - 1),
                io.Combo.Input("resolution", options=["384（384×640）", "416（416×704）", "448（448×736）", "480（480×800）", "512（512×864）"], default="384（384×640）"),
                io.Boolean.Input("use_refiner", default=False, tooltip="Use the Avatar refiner. Much slower and uses substantially more VRAM."),
                io.Boolean.Input("cuda_graph", default=True, tooltip="Capture and replay backbone CUDA graphs after cache warm-up. Usually faster for longer generations."),
                io.Boolean.Input("keep_models_loaded", default=True, tooltip="Keep the persistent Vidu worker and backbone/refiner weights resident after generation."),
                io.Combo.Input("memory_mode", options=["performance", "balanced", "low_vram"], default="performance", tooltip="performance: fastest overlap. balanced: staged with CUDA graphs and lower peak. low_vram: staged without CUDA graphs, slowest but lowest peak."),
                io.Combo.Input("kv_cache", options=["default", "16", "13", "10", "7"], default="default", tooltip="Advanced: shorten backbone temporal KV cache to reduce VRAM. Lower values may reduce motion/context consistency."),
                io.Combo.Input("weight_source", options=WEIGHT_SOURCE_OPTIONS, default="loccraft_nvfp4_experimental", tooltip="official_cache: current stable converted cache. loccraft_nvfp4_experimental: lower VRAM/download experimental direct NVFP4 weights."),
            ],
            outputs=[io.Video.Output()],
        )

    @classmethod
    def execute(cls, image, audio, prompt, duration, seed, resolution, use_refiner, cuda_graph, keep_models_loaded,
                memory_mode="performance", kv_cache="default", weight_source="loccraft_nvfp4_experimental") -> io.NodeOutput:
        vidu_root, nvfp4_root, model_root = _paths()
        output_root, job, image_path, audio_path, prompt_path = _prepare_job(image, audio, prompt)
        args = _generation_args(vidu_root, model_root, job, image_path, audio_path, prompt_path,
                                duration, seed, resolution, use_refiner, cuda_graph, memory_mode, kv_cache)
        key, worker = _get_worker(vidu_root, nvfp4_root, model_root, weight_source)
        try:
            _generate(worker, args, job, duration, use_refiner)
        finally:
            if not keep_models_loaded:
                _shutdown_worker(key)
        return _video_output(output_root, job, use_refiner)


class ViduS3UnloadModels(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ViduS3UnloadModels",
            display_name="Vidu S3 Unload Models",
            category="video/vidu",
            description="Stop persistent Vidu workers and release resident backbone/refiner VRAM.",
            is_output_node=True,
            inputs=[],
            outputs=[],
        )

    @classmethod
    def execute(cls) -> io.NodeOutput:
        with _WORKERS_LOCK:
            items = list(_WORKERS.items())
            _WORKERS.clear()
        for _, worker in items:
            worker.shutdown()
        return io.NodeOutput()


class ViduS3Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [ViduS3ModelLoader, ViduS3AvatarMiniSampler, ViduS3AvatarMini, ViduS3UnloadModels]


async def comfy_entrypoint() -> ViduS3Extension:
    return ViduS3Extension()
