# Agent Notes

## Project role

This repository contains only the ComfyUI custom-node wrapper: node schemas, worker lifecycle management, workflows, and user-facing setup documentation. Runtime loaders and model logic belong in `vidu-s3-single-gpu-nvfp4`, not here.

## Model weight locations

For new public installations, the zero-configuration model root is:

```text
<ComfyUI>/models/vidu-s3-nvfp4
```

On the primary Windows validation machine, however, the active configured model root is:

```text
C:\ComfyUI_Data\models\vidu-s3
```

and the consolidated loccraft slim weights live at:

```text
C:\ComfyUI_Data\models\vidu-s3\loccraft
```

Expected layout:

```text
loccraft/
├── diffusion_models/
│   ├── vidu_s3_avatar_mini_backbone_nvfp4.safetensors
│   └── vidu_s3_avatar_refiner_nvfp4.safetensors
├── vae/
│   └── vidu_s3_wan22_encoder_bf16.safetensors
└── text_encoders/vidu_s3_t5gemma_9b_int4/
    ├── config/tokenizer/sidecar files
    └── vidu_s3_t5gemma_9b_int4.safetensors
```

The nodes auto-detect this layout through `_weight_env`; explicit `loccraft_*` paths are no longer needed in `ComfyUI/user/vidu-s3.json` when the files are in this location.

## Important distinctions

- Do not treat the primary validation machine's `C:\ComfyUI_Data` path as the public install default.
- Do not duplicate weights into the custom-node repository.
- The official NVFP4 `quant_cache`, BF16 T5Gemma encoder, and full Wan checkpoint were intentionally removed from the primary validation machine to save space. `official_cache` fallback may require re-downloading/re-converting those weights.
- The slim loccraft route is the default node configuration.
