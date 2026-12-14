# comfyui-vidu-s3-single-gpu-nvfp4

ComfyUI custom nodes for the local Vidu-S3 Avatar Mini single-GPU NVFP4 pipeline.

The runtime engine is **referenced, not vendored**. Use the companion project:

<https://github.com/david3d-1978/vidu-s3-single-gpu-nvfp4>

The companion runtime must be at or after commit `fea3132` (`feat: add experimental slim weight loaders and Windows runtime support`) once that commit is pushed. That project is code-only as well: model weights, converted caches and example media are downloaded or generated locally and remain subject to their respective upstream licenses.

## Nodes

- **Vidu S3 Avatar Mini (All-in-One)**: simplest single-node generation workflow.
- **Vidu S3 Model Loader** + **Vidu S3 Avatar Mini Sampler**: persistent-worker workflow for repeated generations.
- **Vidu S3 Unload Models**: stops persistent workers and releases resident VRAM.

## Runtime install layout

Clone the companion runtime inside this custom-node directory:

```powershell
cd <ComfyUI>/custom_nodes/comfyui-vidu-s3-single-gpu-nvfp4
git clone https://github.com/david3d-1978/vidu-s3-single-gpu-nvfp4.git
```

Then follow that repository's Windows setup instructions. The companion checkout must be new enough to provide the Avatar runner options `--memory-mode`, `--kv-cache-max-frames`, and exact output sizes `384×640` through `512×864`; older revisions only accept the upstream `384/512/768` presets. The zero-configuration layout detected by these nodes is:

```text
comfyui-vidu-s3-single-gpu-nvfp4/
├── vidu-s3-single-gpu-nvfp4/     # cloned companion project; not vendored here
│   ├── scripts/
│   ├── vidu_s3_nvfp4/
│   └── vidu-s3-workspace/
│       ├── Vidu-S3/              # upstream Vidu-S3 checkout
│       └── models/               # downloaded weights and generated caches
├── nodes.py
├── worker.py
└── workflows/
```

The nodes automatically derive:

```text
nvfp4_root = comfyui-vidu-s3-single-gpu-nvfp4/vidu-s3-single-gpu-nvfp4
vidu_root  = <nvfp4_root>/vidu-s3-workspace/Vidu-S3
model_root = <nvfp4_root>/vidu-s3-workspace/models
```

Advanced/local development installs may copy `config.example.json` to `ComfyUI/user/vidu-s3.json` and edit paths, or set `VIDU_S3_NVFP4_ROOT`, `VIDU_S3_VIDU_ROOT`, and `VIDU_S3_MODEL_ROOT`. Usually only `nvfp4_root` is needed; the other two are derived from the companion-project workspace. The legacy in-package `config.json` is also supported for debugging, but the user-directory file is preferred because it cannot accidentally be packaged.

## Model files

No model weights are bundled with this custom node. The companion project follows the same code-only rule:

| File/tree | Status | Source |
|---|---|---|
| Avatar backbone/refiner INT8 shards | unmodified publisher weights | downloaded from the Vidu weight publisher |
| LightVAE, audio VAE, Wan video VAE, wav2vec | unmodified upstream weights | downloaded by the companion project's downloader |
| `local/text_encoder/model-*.safetensors` | unmodified shards, encoder-only subset | selected from the publisher's T5Gemma shards |
| `local/text_encoder/model.safetensors.index.json` | generated index | created locally to expose only encoder tensors |
| `quant_cache/*.safetensors` | generated NVFP4 conversion cache | converted locally once from the published INT8 weights |

The generated T5 encoder index and NVFP4 cache do not need to be redistributed: the downloader/recipe recreates them locally. Quant-cache conversion is a one-time cost per model/options.

## Experimental loccraft NVFP4 weights

`weight_source` currently supports:

- `official_cache` — default stable route using the locally converted NVFP4 cache.
- `loccraft_nvfp4_experimental` — experimental direct loading of the pre-quantized NVFP4 files published in `locraftapp/vidu-s3-avatar-mini-int4`.

The experimental route is opt-in. In current 384×640 tests it used about 2 GiB less peak VRAM and loaded much faster, but was about 11% slower in steady generation and produced minor visual differences because its backbone quantization chain differs from the official INT8-derived cache.

Expected zero-configuration file layout:

```text
<model_root>/loccraft/
├── vidu_s3_avatar_mini_backbone_nvfp4.safetensors
├── vidu_s3_avatar_refiner_nvfp4.safetensors
├── vae/vidu_s3_wan22_encoder_bf16.safetensors
└── text_encoders/vidu_s3_t5gemma_9b_int4/
    ├── config.json
    ├── encoder-int4.json
    ├── tokenizer files
    └── vidu_s3_t5gemma_9b_int4.safetensors
```

Alternatively set `loccraft_backbone`, `loccraft_refiner`, `loccraft_wan_encoder`, and `loccraft_t5gemma_int4` in `ComfyUI/user/vidu-s3.json`. Do not use this experimental mode as the default until output quality has been reviewed on your own portrait/audio cases.

Validation status on the current Windows/RTX 5090 test system:

- Wan encoder-only is numerically bit-identical in the current BF16 pipeline and is low risk.
- T5Gemma INT4 reduces persistent text-encoder memory from roughly 17.2 GiB to 5.7 GiB and improves cold-start loading, but W4 quantization can change prompt conditioning and needs broader visual validation.
- Direct NVFP4 backbone/refiner reduces download/setup cost and can be substantially faster in memory-constrained 480×800 use, while low-resolution speed can vary with CUDA graph and allocator state.

## Workflows

Drag either JSON file from `workflows/` into ComfyUI:

- `vidu-s3-avatar-mini-single-node.json` — recommended first workflow; uses the all-in-one node.
- `vidu-s3-avatar-mini-loader-sampler.json` — persistent loader + sampler workflow for repeated generation.

Replace the placeholder portrait/audio in `LoadImage` and `LoadAudio` with your own input files before running.

## Notes

- RTX 5090/32 GB class GPUs are the currently validated target.
- Start with `384（384×640）`, `performance`, `kv_cache=default`.
- Higher resolutions substantially increase VRAM. `480（480×800）` should generally be paired with a reduced KV cache such as `10`.
- Switching `weight_source` replaces the persistent worker for the same model root so official and experimental weight copies are not kept resident together.
- After updating node, worker, or companion-runtime code, fully restart ComfyUI; hot-reload does not restart an already running Vidu worker subprocess.
