import contextlib
from collections import OrderedDict
import gc
import hashlib
import os
import time
import threading
import json
import sys
import traceback
import types
from pathlib import Path

PROTOCOL = sys.stdout


def _cached_model_release(self):
    return None


def install_model_cache():
    import vidu_s3_nvfp4.quant_backends as quant_backends

    if getattr(quant_backends, "_vidu_worker_cache_installed", False):
        return
    quant_backends._vidu_worker_cache_installed = True
    cache = {}
    cache_state = {"enabled": True}
    offload_state = {"thread": None, "error": None}

    def freeze_value(value):
        if isinstance(value, (list, tuple)):
            return tuple(freeze_value(item) for item in value)
        if isinstance(value, dict):
            return tuple(sorted((key, freeze_value(item)) for key, item in value.items()))
        if isinstance(value, Path):
            return str(value)
        if type(value).__module__ == "torch" and type(value).__name__ == "device":
            return str(value)
        return value

    def freeze_kwargs(kwargs):
        return repr(sorted((key, repr(freeze_value(value))) for key, value in kwargs.items()))

    def cleanup_model_runtime(model):
        runner = getattr(model, "avatar_cuda_graph_runner", None)
        if runner is not None:
            runner.clear()
        if hasattr(model, "clear_cuda_graphs"):
            model.clear_cuda_graphs()
            model.graph_capture_stream = None
        for block in getattr(model, "vidu_blocks", ()) or ():
            attention = getattr(block, "self_attention", None)
            if attention is not None and hasattr(attention, "_packed_static_kv"):
                attention._packed_static_kv = None
        if hasattr(model, "reset"):
            model.reset()

    def wait_offload():
        thread = offload_state["thread"]
        if thread is not None:
            thread.join()
            offload_state["thread"] = None
        if offload_state["error"] is not None:
            error = offload_state["error"]
            offload_state["error"] = None
            raise RuntimeError(f"model offload failed: {type(error).__name__}: {error}")

    def move_weights(model, target):
        model.to(target)
        if hasattr(model, "device"):
            model.device = target

    def move_model(model, device):
        import torch
        wait_offload()
        target = torch.device(device)
        start = time.perf_counter()
        if hasattr(model, "reset"):
            model.reset()
        move_weights(model, target)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        else:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        elapsed = (time.perf_counter() - start) * 1000.0
        print(f"[worker] move_model {type(model).__name__} -> {target.type}: {elapsed:.1f} ms", file=sys.stderr, flush=True)

    def wrap(kind, original):
        def cached_loader(checkpoint_dir, **kwargs):
            key = (kind, str(checkpoint_dir), freeze_kwargs(kwargs))
            if not cache_state["enabled"]:
                return original(checkpoint_dir, **kwargs)
            entry = cache.get(key)
            if entry is None:
                model, info = original(checkpoint_dir, **kwargs)
                original_release = model.release
                model.release = types.MethodType(_cached_model_release, model)
                cache[key] = (model, info, original_release)
            else:
                model, loaded_info, _ = entry
                info = dict(loaded_info)
                info.update(cache_hit=True, cache_saved=False, load_ms=0.0, convert_ms=0.0,
                            cache_save_ms=0.0, model_reused=True)
            move_model(model, kwargs.get("device", "cuda:0"))
            return model, info
        return cached_loader

    def cleanup_runtime_state():
        for model, _, _ in cache.values():
            cleanup_model_runtime(model)

    def offload_models(wait=False):
        import torch
        wait_offload()
        models = []
        for model, _, _ in cache.values():
            cleanup_model_runtime(model)
            models.append(model)

        def offload_job():
            try:
                for model in models:
                    start = time.perf_counter()
                    move_weights(model, torch.device("cpu"))
                    elapsed = (time.perf_counter() - start) * 1000.0
                    print(f"[worker] move_model {type(model).__name__} -> cpu: {elapsed:.1f} ms", file=sys.stderr, flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except BaseException as error:
                offload_state["error"] = error
                traceback.print_exc()

        thread = threading.Thread(target=offload_job, daemon=True)
        offload_state["thread"] = thread
        thread.start()
        if wait:
            wait_offload()

    def unload():
        wait_offload()
        while cache:
            _, (_, _, original_release) = cache.popitem()
            original_release()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    quant_backends.load_or_convert_backbone = wrap("backbone", quant_backends.load_or_convert_backbone)
    quant_backends.load_or_convert_refiner = wrap("refiner", quant_backends.load_or_convert_refiner)
    quant_backends._vidu_worker_unload = unload
    quant_backends._vidu_worker_cleanup_runtime_state = cleanup_runtime_state
    quant_backends._vidu_worker_offload_models = offload_models
    quant_backends._vidu_worker_set_cache_enabled = lambda enabled: cache_state.update(enabled=bool(enabled))


def install_lazy_audio_models():
    import engine.audio_vae
    import engine.wav2vec

    def wrap(cls):
        class LazyAudioModel:
            def __init__(self, *args, **kwargs):
                self._lazy_args = args
                self._lazy_kwargs = kwargs
                self._lazy_model = None

            def _load(self):
                if self._lazy_model is None:
                    self._lazy_model = cls(*self._lazy_args, **self._lazy_kwargs)
                return self._lazy_model

            def __getattr__(self, name):
                return getattr(self._load(), name)

            def release(self):
                if self._lazy_model is not None:
                    self._lazy_model.release()

        return LazyAudioModel

    engine.audio_vae.DacAudioVAE = wrap(engine.audio_vae.DacAudioVAE)
    engine.wav2vec.Wav2Vec2Encoder = wrap(engine.wav2vec.Wav2Vec2Encoder)


def install_audio_feature_cache():
    from engine.apps import media
    original = media._build_avatar_audio
    cache = OrderedDict()

    def cached_build_avatar_audio(audio, duration, audio_vae, wav2vec, device):
        import torch
        audio_cpu = audio.detach().cpu().contiguous()
        digest = hashlib.sha256(audio_cpu.numpy().tobytes()).hexdigest()
        key = (float(duration), tuple(audio_cpu.shape), str(audio_cpu.dtype), digest)
        entry = cache.get(key)
        if entry is not None:
            cache.move_to_end(key)
            return entry.to(device).clone()
        features = original(audio, duration, audio_vae, wav2vec, device)
        cache[key] = features.detach().cpu().clone()
        cache.move_to_end(key)
        while len(cache) > 16:
            cache.popitem(last=False)
        return features

    media._build_avatar_audio = cached_build_avatar_audio


def install_reference_cache(runner):
    make_vae = runner.make_vae
    encode_reference = runner.encode_reference
    cache = OrderedDict()

    def image_key(image):
        image_cpu = image.detach().cpu().contiguous()
        digest = hashlib.sha256(image_cpu.numpy().tobytes()).hexdigest()
        return tuple(image_cpu.shape), str(image_cpu.dtype), digest

    def cached_encode_references(args, data, *, device=None, single_frame_conv2d=None):
        if device is None:
            device = runner.DEVICE
        missing = []
        references = {}

        def lookup(image):
            key = image_key(image)
            entry = cache.get(key)
            if entry is None:
                return key, None
            cache.move_to_end(key)
            return key, entry.clone()

        for pixels, name in (("pixels", "source_latent"), ("hr_pixels", "hr_reference")):
            if pixels not in data:
                continue
            image = data.pop(pixels)
            key, latent = lookup(image)
            if latent is None:
                missing.append((key, image, name, False))
            else:
                data[name] = latent

        for path, image in data.pop("reference_pixels").items():
            key, latent = lookup(image)
            if latent is None:
                missing.append((key, image, path, True))
            else:
                references[path] = latent

        if missing:
            with runner.releasing(make_vae(args.model_root, device=device, single_frame_conv2d=single_frame_conv2d)) as vae:
                for key, image, name, is_reference in missing:
                    latent = encode_reference(vae, image, name)
                    cache[key] = latent.clone()
                    cache.move_to_end(key)
                    if is_reference:
                        references[name] = latent
                    else:
                        data[name] = latent
            while len(cache) > 16:
                cache.popitem(last=False)
        data["reference_latents"] = references

    runner.encode_references = cached_encode_references


def install_caption_cache(runner):
    original = runner.encode_captions
    cache = OrderedDict()

    def cached_encode_captions(root, prompts, device):
        root_key = str(Path(root).resolve())
        device_key = str(device)
        results = {}
        missing = {}
        missing_keys = {}
        for index, prompt in prompts.items():
            key = (root_key, device_key, prompt)
            entry = cache.get(key)
            if entry is None:
                missing[index] = prompt
                missing_keys[index] = key
            else:
                cache.move_to_end(key)
                hidden, mask = entry
                results[index] = (hidden.clone(), mask.clone())
        if missing:
            encoded = original(root, missing, device)
            for index, value in encoded.items():
                key = missing_keys[index]
                hidden, mask = value
                cache[key] = (hidden.clone(), mask.clone())
                cache.move_to_end(key)
                results[index] = value
            while len(cache) > 32:
                cache.popitem(last=False)
        return results

    runner.encode_captions = cached_encode_captions


def respond(_event="result", **payload):
    PROTOCOL.write(json.dumps({"event": _event, **payload}) + "\n")
    PROTOCOL.flush()


def progress(value, stage):
    respond("progress", value=round(float(value), 2), total=100.0, stage=stage)


class ProgressStream:
    def __init__(self, log, backbone_chunks, output_chunks):
        self.log = log
        self.buffer = ""
        self.backbone_chunks = max(1, int(backbone_chunks))
        self.output_chunks = max(1, int(output_chunks))

    def write(self, data):
        self.log.write(data)
        self.buffer += data
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self.handle_line(line.strip())
        return len(data)

    def flush(self):
        self.log.flush()

    def isatty(self):
        return False

    def handle_line(self, line):
        if line.startswith("Starting cpu"):
            progress(2, "prepare")
            return
        if line.startswith("Starting reference_vae"):
            progress(8, "reference vae")
            return
        if line.startswith("Starting backbone"):
            progress(12, "backbone")
            return
        if line.startswith("Starting no_refiner") or line.startswith("Starting full"):
            progress(78, "decode")
            return
        if line.startswith("Starting mux"):
            progress(99, "mux")
            return
        if not line.startswith("{"):
            return
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            return
        index = row.get("index")
        if type(index) is not int:
            return
        if "backbone_index" in row and "window_index" in row:
            progress(15 + 82 * (index + 1) / self.output_chunks, f"overlap chunk {index + 1}/{self.output_chunks}")
        elif "mode" in row and "backbone_ms" in row:
            progress(15 + 60 * (index + 1) / self.backbone_chunks, f"backbone chunk {index + 1}/{self.backbone_chunks}")
        elif "latent_frames" in row and ("vae_decode_ms" in row or "refiner_ms" in row):
            progress(80 + 18 * (index + 1) / self.output_chunks, f"decode chunk {index + 1}/{self.output_chunks}")


def preload(message):
    import vidu_s3_nvfp4.quant_backends as quant_backends

    model_root = Path(message["model_root"])
    quant_cache = model_root / "quant_cache"
    options = dict(device="cuda:0", cache_dir=quant_cache, load_cache=True, save_cache=False)
    backbone, backbone_info = quant_backends.load_or_convert_backbone(
        model_root / "avatar-mini" / "backbone" / "quantized", backend="nvfp4",
        timesteps=None, **options,
    )
    result = {"backbone_reused": bool(backbone_info.get("model_reused")), "backbone_load_ms": backbone_info.get("load_ms", 0.0)}
    if message.get("load_refiner"):
        refiner, refiner_info = quant_backends.load_or_convert_refiner(
            model_root / "refiner" / "avatar" / "quantized", backend="nvfp4", **options,
        )
        result.update(refiner_reused=bool(refiner_info.get("model_reused")), refiner_load_ms=refiner_info.get("load_ms", 0.0))
    quant_backends._vidu_worker_offload_models(wait=True)
    return result


def main():
    nvfp4_root = Path(sys.argv[1])
    vidu_root = Path(sys.argv[2])
    sys.path.insert(0, str(vidu_root))
    sys.path.insert(0, str(nvfp4_root))

    install_model_cache()
    import importlib.util
    import vidu_s3_nvfp4.quant_backends as quant_backends
    runner_path = nvfp4_root / "scripts" / "run_avatar_mini.py"
    spec = importlib.util.spec_from_file_location("vidu_avatar_runner", runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    install_caption_cache(runner)
    install_reference_cache(runner)
    install_audio_feature_cache()
    install_lazy_audio_models()

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            respond(ok=False, error=f"invalid worker request: {error}")
            continue

        command = message.get("cmd")
        if command == "shutdown":
            quant_backends._vidu_worker_unload()
            respond(ok=True)
            break
        if command == "unload":
            quant_backends._vidu_worker_unload()
            respond(ok=True)
            continue
        if command == "preload":
            try:
                respond(ok=True, **preload(message))
            except BaseException as exc:
                respond(ok=False, error=f"{type(exc).__name__}: {exc}")
            continue
        if command != "generate":
            respond(ok=False, error=f"unknown worker command: {command}")
            continue

        log_path = Path(message["log"])
        ok = False
        error = None
        use_refiner = "--skip-refiner" not in message["args"]
        quant_backends._vidu_worker_set_cache_enabled(True)
        try:
            with log_path.open("w", encoding="utf-8") as log:
                stream = ProgressStream(log, message.get("backbone_chunks", 1), message.get("output_chunks", 1))
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    sys.argv = [str(Path(runner.__file__).resolve()), *message["args"]]
                    runner.main()
            if os.getenv("VIDU_WORKER_HOT_CACHE") != "1":
                quant_backends._vidu_worker_offload_models()
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            ok = True
            progress(100, "done")
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            try:
                quant_backends._vidu_worker_unload()
            except BaseException:
                traceback.print_exc()
            try:
                with log_path.open("a", encoding="utf-8") as log:
                    traceback.print_exc(file=log)
            except OSError:
                pass
        respond(ok=ok, error=error)


if __name__ == "__main__":
    main()
