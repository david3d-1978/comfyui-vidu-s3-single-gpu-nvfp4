# comfyui-vidu-s3-single-gpu-nvfp4

ComfyUI custom nodes for the local Vidu-S3 Avatar Mini single-GPU NVFP4 pipeline.

The runtime engine is **referenced, not vendored**. Use the companion project:

<https://github.com/david3d-1978/vidu-s3-single-gpu-nvfp4>

The companion runtime must be at or after commit `1aef70f` (`feat(download): add slim support-weight download mode`). Both projects are code-only: model weights, converted caches and example media are downloaded or generated locally and remain subject to their respective upstream licenses.

## Nodes

- **Vidu S3 Avatar Mini (All-in-One)**: simplest single-node generation workflow.
- **Vidu S3 Model Loader** + **Vidu S3 Avatar Mini Sampler**: persistent-worker workflow for repeated generations.
- **Vidu S3 Unload Models**: stops persistent workers and releases resident VRAM.

## Runtime install layout

Clone this custom node into `ComfyUI/custom_nodes`, then clone the companion runtime inside it:

```powershell
cd <ComfyUI>/custom_nodes
git clone https://github.com/david3d-1978/comfyui-vidu-s3-single-gpu-nvfp4.git
cd comfyui-vidu-s3-single-gpu-nvfp4
git clone https://github.com/david3d-1978/vidu-s3-single-gpu-nvfp4.git
```

Then follow the companion repository's Windows Python/setup instructions so its `vidu-s3-workspace/Vidu-S3` checkout and Python environment exist. Model files use the normal ComfyUI models directory rather than the runtime workspace:

```text
ComfyUI/
├── models/
│   └── vidu-s3-nvfp4/            # Vidu checkpoints, metadata, and loccraft weights
└── custom_nodes/
    └── comfyui-vidu-s3-single-gpu-nvfp4/
        ├── vidu-s3-single-gpu-nvfp4/
        │   ├── scripts/
        │   ├── vidu_s3_nvfp4/
        │   └── vidu-s3-workspace/
        │       └── Vidu-S3/      # upstream engine source checkout
        ├── nodes.py
        ├── worker.py
        └── workflows/
```

The nodes automatically derive:

```text
nvfp4_root = comfyui-vidu-s3-single-gpu-nvfp4/vidu-s3-single-gpu-nvfp4
vidu_root  = <nvfp4_root>/vidu-s3-workspace/Vidu-S3
model_root = <ComfyUI>/models/vidu-s3-nvfp4
```

For compatibility, existing development layouts that already have `<nvfp4_root>/vidu-s3-workspace/models` or an explicit `model_root` in `ComfyUI/user/vidu-s3.json` continue to work.

Advanced/local development installs may copy `config.example.json` to `ComfyUI/user/vidu-s3.json` and edit paths, or set `VIDU_S3_NVFP4_ROOT`, `VIDU_S3_VIDU_ROOT`, and `VIDU_S3_MODEL_ROOT`. Usually only `nvfp4_root` is needed.

## Model files

No model weights are bundled with this custom node.

The default workflow uses the slim loccraft weight set. First download the small support set with the companion runtime's `--slim` mode. This fetches the upstream diffusion config/manifest files, LightVAE, audio VAE, and wav2vec support files—about 1.1 GiB—while skipping the large official backbone/refiner INT8 shards, full Wan checkpoint, and BF16 T5Gemma encoder:

```powershell
cd <ComfyUI>/custom_nodes/comfyui-vidu-s3-single-gpu-nvfp4/vidu-s3-single-gpu-nvfp4
python scripts/download_avatar_mini.py --slim --model-root "<ComfyUI>/models/vidu-s3-nvfp4"
```

Use the same Python environment that the companion repository's Windows setup instructions create.

### Download the four loccraft model components

Download these four components from <https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4>:

1. Avatar Mini backbone NVFP4 — about 7.46 GiB
2. Avatar refiner NVFP4 — about 5.17 GiB
3. Wan2.2 encoder BF16 — about 299 MB
4. T5Gemma 9B INT4 encoder directory — about 5.71 GiB plus tokenizer/config files

PowerShell example:

```powershell
$Loccraft = "<ComfyUI>/models/vidu-s3-nvfp4/loccraft"

hf download locraftapp/vidu-s3-avatar-mini-int4 `
  diffusion_models/vidu_s3_avatar_mini_backbone_nvfp4.safetensors `
  diffusion_models/vidu_s3_avatar_refiner_nvfp4.safetensors `
  vae/vidu_s3_wan22_encoder_bf16.safetensors `
  --local-dir "$Loccraft"

hf download locraftapp/vidu-s3-avatar-mini-int4 `
  --include "text_encoders/vidu_s3_t5gemma_9b_int4/*" `
  --local-dir "$Loccraft"
```

This preserves the repository layout, which the nodes detect automatically:

```text
<model_root>/loccraft/
├── diffusion_models/
│   ├── vidu_s3_avatar_mini_backbone_nvfp4.safetensors
│   └── vidu_s3_avatar_refiner_nvfp4.safetensors
├── vae/
│   └── vidu_s3_wan22_encoder_bf16.safetensors
└── text_encoders/vidu_s3_t5gemma_9b_int4/
    ├── config.json
    ├── encoder-int4.json
    ├── model.safetensors.index.json
    ├── tokenizer files
    └── vidu_s3_t5gemma_9b_int4.safetensors
```

For compatibility, backbone/refiner/Wan files placed directly under `<model_root>/loccraft/` are also detected. Alternatively set `loccraft_backbone`, `loccraft_refiner`, `loccraft_wan_encoder`, and `loccraft_t5gemma_int4` in `ComfyUI/user/vidu-s3.json`.

### Weight-source behavior

`weight_source` supports:

- `loccraft_nvfp4_experimental` — current default; direct loading of the slim pre-quantized files.
- `official_cache` — fallback route using the official INT8-derived locally converted NVFP4 cache.

Validation status on the current Windows/RTX 5090 test system:

- Wan encoder-only is numerically bit-identical in the current BF16 pipeline and is low risk.
- T5Gemma INT4 reduces persistent text-encoder memory from roughly 17.2 GiB to 5.7 GiB and improves cold-start loading, but W4 quantization can change prompt conditioning and needs broader visual validation.
- Direct NVFP4 backbone/refiner reduces download/setup cost and can be substantially faster in memory-constrained 480×800 use, while low-resolution speed can vary with CUDA graph and allocator state.

## Workflows

Drag one of these JSON files from `workflows/` into ComfyUI:

- `vidu-s3-avatar-mini-24g-384p.json` — 384×640, `kv_cache=7`, performance mode, intended for approximately 24 GB peak VRAM on the validated system.
- `vidu-s3-avatar-mini-32g-480p.json` — 480×800, `kv_cache=13`, performance mode, intended for 32 GB class GPUs.
- `vidu-s3-avatar-mini-loader-sampler.json` — persistent loader + sampler workflow for repeated generation.

Both all-in-one presets default to `loccraft_nvfp4_experimental`, `use_refiner=true`, CUDA graphs enabled, `memory_mode=performance`, and the official 30-second Avatar example prompt timeline from `Vidu-S3/assets/avatar_example_prompt.json`. The 24 GB preset starts with a 20-second duration and the 32 GB preset with a 10-second duration; increase duration to 30 seconds if you want the complete timeline. Replace the placeholder `portrait.png` and `voice.wav` in `LoadImage`/`LoadAudio` with your own input files before running.

The published presets are starting points, not guarantees: actual peak VRAM depends on GPU driver, ComfyUI version, other resident models, CUDA graph variants, and allocator state.

## Notes

- RTX 5090/32 GB class GPUs are the currently validated target.
- For low-memory operation, start with the 24 GB 384p preset. For higher quality on a 32 GB card, use the 32 GB 480p preset.
- Lower KV cache values reduce VRAM but may reduce long-range motion/context consistency.
- Switching `weight_source` replaces the persistent worker for the same model root so official and experimental weight copies are not kept resident together.
- After updating node, worker, or companion-runtime code, fully restart ComfyUI; hot-reload does not restart an already running Vidu worker subprocess.
