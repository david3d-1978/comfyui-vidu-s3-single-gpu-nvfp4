# Vidu-S3 ComfyUI 排坑记录

本文记录 Vidu-S3 Avatar Mini NVFP4 pipeline 在 ComfyUI/Windows/RTX 5090 环境中实际遇到的问题、根因和修复方式。重点是那些表面错误具有误导性、但根因在 ComfyUI 运行环境或 worker 生命周期里的问题。

## 1. Triton 报 `cpu tensor?`，但实际不是 CPU tensor

### 典型症状

生成约 1–2 分钟后失败，ComfyUI 报：

```text
ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)
```

traceback 位于：

```text
dense_refiner.py -> forward_cuda_graph / capture_forward
refiner_affine.py -> refiner_affine_kernel
```

有时伴随：

- sampler 进度开始涨一点，然后长时间不动
- 显存接近满载
- `reference_vae` 异常耗时几十秒

### 误导点

这个错误不是说输入 tensor 真的是 CPU tensor。实际诊断显示，进入 Triton kernel 前 tensors 在 PyTorch 层面都是 CUDA tensor。

### 真正根因

ComfyUI 在新版 PyTorch 上默认启用 `cudaMallocAsync`。即使启动命令没有显式写 `--cuda-malloc`：

```bat
python main.py --listen 0.0.0.0 --cuda-device 0
```

ComfyUI 也会设置：

```text
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
```

这个环境变量会继承给 Vidu persistent worker subprocess。Vidu 的 Triton + CUDA graph capture 路径与 `cudaMallocAsync` 的 stream-ordered allocation 不兼容，Triton 在 launch 前用 CUDA driver API 校验 pointer 时失败，并抛出具有误导性的 `(cpu tensor?)` 错误。

### 如何确认的

做严格单变量实验，使用完全相同的 ComfyUI 节点 payload：

```text
无 PYTORCH_CUDA_ALLOC_CONF                    -> PASS
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync -> 必现同样 Triton 错误
```

因此可以排除输入图片/音频、prompt、offload、hot cache、refiner 本身和模型量化格式。

### 修复

`nodes.py` 在启动 Vidu worker 子进程时，只针对该子进程移除：

```text
PYTORCH_CUDA_ALLOC_CONF
PYTORCH_ALLOC_CONF
```

ComfyUI 主进程仍可使用 `cudaMallocAsync`，其他插件不受影响。用户不需要把 ComfyUI 全局改成 `--disable-cuda-malloc`。

### 关键经验

- Triton 的 `(cpu tensor?)` 不等于真的是 CPU tensor。
- ComfyUI 主进程环境会继承到 persistent worker。
- direct Python 复现通过而 ComfyUI 失败时，要优先比较两者环境变量，而不是只比较模型输入。
- 单变量环境实验比继续加 tensor device print 更有效。

## 2. 视频已经生成成功，但节点报 JSONDecodeError

### 典型症状

```text
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

但输出目录里实际已经存在：

```text
avatar_mini_full.mp4
benchmark.json
```

benchmark 甚至显示 `status: passed`。

### 根因

Vidu worker 使用 stdout 作为 JSON-RPC-like 协议通道。某些第三方库、native library、tqdm 或模型加载器可能绕过 Python logging，直接向 stdout 写非 JSON 内容。ComfyUI 父进程把这些杂散行当协议消息解析，于是提前报错；worker 本身仍在后台继续执行并完成了 generation。

### 修复

`nodes.py` 的 worker 协议 reader 现在会：

- 跳过非 JSON stdout 行
- 将其记录到 `worker.log`，前缀为 `[worker stdout]`
- 仍将 stdout EOF 视为 worker 异常退出

### 关键经验

如果输出文件已经生成但节点报通信解析错误，要先看：

```text
C:\ComfyUI\output\vidu-s3\worker.log
C:\ComfyUI\output\vidu-s3\2026.../avatar-...\benchmark.json
```

不要仅凭 ComfyUI 前端错误判断 generation 失败。

## 3. 修改节点代码后必须完全重启 ComfyUI

### 现象

磁盘上的 `nodes.py` / `worker.py` 已经是新版，但 traceback 行号仍是旧代码，或者行为没有变化。

### 根因

Vidu 使用 persistent worker subprocess。`nodes.py` 由 ComfyUI 父进程加载，`worker.py` 由子进程长期运行。只刷新浏览器、重新排队或中断任务不会重新加载代码。

### 正确做法

修改以下文件后必须完全重启 ComfyUI 后端：

```text
ComfyUI-Vidu-S3\nodes.py
ComfyUI-Vidu-S3\worker.py
```

确认显存降回低水位后再启动。

## 4. Loader preload 曾导致显存结构性冲突

### 典型症状

使用 Model Loader + Sampler 时：

- Loader 结束后显存常驻约 17–18GB
- Sampler text encoder preprocessing 又需要大量显存
- 总显存接近 32GB
- 进度看似卡住，`reference_vae` 异常缓慢

### 根因

Loader preload 后 backbone/refiner 被留在 GPU，而 Sampler preprocessing 仍要加载大型 text encoder。两者在 32GB 单卡上叠加，造成 memory thrashing。

### 修复

Loader preload 后将 backbone/refiner 同步 offload 到 CPU cache。验证结果：

```text
修复前 preload 后 VRAM: ~17.7GB
修复后 preload 后 VRAM: ~1.8GB
```

### 关键经验

preload 的意义是避免重复磁盘加载/量化转换，不等于必须让模型常驻 GPU。对 32GB 单卡，preload 后 CPU-resident 更安全。

## 5. preload cache key 曾因参数表示不同而失效

### 典型症状

明明 Loader 已 preload，Sampler 里 backbone 仍重新加载十多秒；refiner 却能命中 cache。

### 根因

worker cache key 直接序列化 loader kwargs。语义相同的参数因为表示不同而没有命中，例如：

```text
preload:    timesteps=(0.0, 0.75, ...)
generation: timesteps=None
```

或 tuple/list 表示差异。

### 修复

preload 和 generation 统一使用默认 `timesteps=None` 路径，使 cache key 一致。修复后：

```text
backbone load_ms = 0
refiner load_ms = 0
```

## 6. CUDA graph 不能简单跨 offload/onload 保留

### 根因

CUDA graph capture 记录的是具体 weight/storage pointer。模型 `.to("cpu")` 再 `.to("cuda")` 后，权重会分配到新地址。旧 graph 仍引用旧地址，可能导致：

```text
CUDA illegal memory access
```

另外 backbone/refiner 的 graph entries 有些是普通 Python attribute，不会随 `nn.Module.to()` 自动失效。

### 修复原则

模型 offload 前必须显式清理：

- backbone CUDA graph runner entries
- packed static KV runtime state
- refiner graph entries
- refiner graph capture stream

但 generation state reset 和 graph cleanup 不应混为一谈：hot-cache 场景需要 reset generation state，同时保留 graph entries。

## 7. 进度条短时间不涨不一定是卡死

首次 generation 包含：

- text encoder 加载和编码
- DAC/wav2vec 加载和音频特征提取
- reference VAE 编码
- backbone/refiner 加载
- Triton compile/autotune
- CUDA graph capture

因此开始阶段几十秒没有 chunk 进度是可能的。正常情况下 overlap peak 应接近：

```text
24–27GB
```

如果长期维持 `31GB+`，或 `reference_vae` 超过几十秒，才更可能是异常抖动或错误状态。

## 8. 当前已验证的健康状态

在 RTX 5090 32GB、Windows、torch 2.10/cu130 环境中，4s/10s refined 384p 已通过。一次成功的 4s refined 结果示例：

```text
benchmark status: passed
peak reserved VRAM: ~24.6GB
final steady row: ~222ms / 500ms
实时倍率: ~2.25x
```

重复输入时，caption/audio/reference cache 命中后 preprocessing 可降到约 `0.3s`。首次生成仍包含模型加载、编译和 graph capture，不能用首次 wall time 判断 steady-state 性能。

## 9. 推荐排查顺序

遇到 Vidu-S3 节点失败时按这个顺序看：

1. 最新 job 的 `run.log`
2. 同目录 `benchmark.json` 的 `status`、stage timings、peak memory
3. `C:\ComfyUI\output\vidu-s3\worker.log`
4. 是否刚刚改过 `nodes.py` / `worker.py` 但没完全重启 ComfyUI
5. direct payload 能否复现；若不能，优先比较 ComfyUI 父进程继承的环境变量

## 10. 30 秒多动作测试素材

原项目测试案例：

```text
image:  D:\dev\projects\vidu-s3-win\Vidu-S3\assets\avatar_example_image.png
audio:  D:\dev\projects\vidu-s3-win\Vidu-S3\assets\avatar_example_audio.wav
prompt: D:\dev\projects\vidu-s3-win\Vidu-S3\assets\avatar_example_prompt.json
```

prompt 是 10 段 × 3 秒的 timeline JSON。直接将完整 JSON 粘贴到节点 prompt 输入框即可。

## 11. Timeline JSON 粘贴进 prompt 后 `{}` 被破坏

### 典型症状

使用官方 `avatar_example_prompt.json` 或手动截取的 timeline JSON 时，preflight 报：

```text
ValueError: Preflight failed:
  media: prompt is not valid timeline JSON
```

即使原始 JSON 文件本身可以被 Python `json.loads()` 正常解析。

### 实际案例

写入 job 的 `prompt.txt` 开头从正常的：

```json
[
  {
    "time_range": [
```

变成：

```json
[

    "time_range": [
```

即 JSON object 的 `{` / `}` 被 ComfyUI 动态 prompt 语法处理掉，timeline JSON 被破坏。手动截取 JSON 时如果留下：

```json
  },
]
```

还会额外触发 trailing comma 语法错误；但即使去掉 trailing comma，只要 dynamic prompt 解析仍开启，官方 JSON 也会被破坏。

### 根因

节点 prompt input 之前设置为：

```python
dynamic_prompts=True
```

ComfyUI 会把 `{...}` 当作动态 prompt/wildcard 语法处理。timeline JSON 恰恰大量使用 JSON object braces，因此输入在进入节点前就被改写。

### 修复

`nodes.py` 中两个 prompt input 已改为：

```python
dynamic_prompts=False
```

### 使用注意

- 30 秒官方测试应粘贴 `avatar_example_prompt.json` 的完整原始内容，不要手动删改。
- 如果手动截取前 N 段，最后一个 object 后面的逗号也必须删掉。
- 修改 schema 后需要完全重启 ComfyUI 后端，前端才会拿到新的 input 配置。

## 12. memory_mode：性能与显存取舍

节点现在提供：

```text
performance / balanced / low_vram
```

### performance

```text
overlap pipeline
backbone CUDA graph 按 cuda_graph 选项启用
refiner CUDA graph 启用
```

这是最快的路径，也是当前 32GB 显卡上的推荐默认。384p refined 实测 overlap peak 约 `22.4GB allocated / 23.9GB reserved`。用 `VIDU_CUDA_MEMORY_FRACTION=0.70` 在 32GB 卡上模拟约 `22.4GB` 硬上限时，4s/384p refined 仍能通过，因此 24GB 显卡理论上接近可用，但余量很小。

### balanced

```text
staged/non-overlap
backbone CUDA graph 按 cuda_graph 选项启用
refiner CUDA graph 启用
backbone 生成结束后搬到 CPU，再加载/运行 refiner+VAE
```

这是推荐的中档模式。384p/4s refined 实测：

```text
backbone stage peak: ~14.8GB reserved
refiner/full stage peak: ~8.0GB reserved
backbone steady: ~270–290ms / 500ms chunk
```

注意 staged 模式不再 overlap，因此长视频总时长会慢于 performance，但显存余量大很多。24GB 显卡应优先尝试这个模式。

### low_vram

```text
staged/non-overlap
backbone CUDA graph 关闭
refiner CUDA graph 关闭
backbone 生成结束后搬到 CPU，再加载/运行 refiner+VAE
```

这是最保守模式。384p/4s refined 实测：

```text
backbone stage peak: ~14.3GB reserved
refiner/full stage peak: ~8.0GB reserved
```

它主要比 balanced 少约 0.5–1GB graph 内存，但 steady 会慢。通常先用 balanced；如果仍爆显存再用 low_vram。

### 512p 现状

512p/4s refined 的 `low_vram` 已在 32GB 卡上通过，但 peak 主要在 backbone 阶段：

```text
512p low_vram backbone peak: ~29GB
512p low_vram refiner/full peak: ~14GB
```

因此：

- 32GB：可尝试 `memory_mode=low_vram` 跑 512p
- 24GB：目前不建议期待 512p refined
- 24GB：优先使用 384p `balanced` 或 `low_vram`

512p 适配 24GB 需要进一步处理 backbone KV/cache/activation 本身，不是简单关闭 refiner 或 CUDA graph 能解决的。

### persistent worker 模式切换

已处理一个容易忽略的问题：如果前一次 generation 使用 performance 并安装了 backbone CUDA graph wrapper，后一次切换 balanced/low_vram 时必须显式禁用并清理旧 graph。现在 runner 每次 generation 都会根据当前 `--cuda-graph`/`memory_mode` 重新 configure，而不是只看命令行是否传入 `--cuda-graph`。

## 13. kv_cache：缩短 backbone 时间上下文

节点高级选项：

```text
kv_cache = default / 16 / 13 / 10 / 7
```

这不是按 3 秒硬切段，而是缩短 backbone 的 sliding KV cache。它保持连续生成，不重新 prefill，因此通常比硬分段更合理。

默认值是 `19` latent frames，约等于 3 秒级视频上下文。更小值会降低动作/上下文记忆，可能牺牲一致性，但能直接降低 backbone peak。

512p / 4s / refined / low_vram 实测：

```text
default(19): backbone ~27.37GB alloc / ~29.01GB reserved
16:          backbone ~26.13GB alloc / ~27.55GB reserved
13:          backbone ~24.90GB alloc / ~26.19GB reserved
10:          backbone ~23.65GB alloc / ~24.62GB reserved
7:           backbone ~22.42GB alloc / ~23.14GB reserved
```

结论：

- 512p + 24GB：只有 `kv_cache=7` 进入相对现实的 24GB 量级，但它属于实验/极端档位，必须检查画质和动作连续性
- `kv_cache=10` 非常接近 24GB，但 reserved 仍略高，适合 24GB 卡用户谨慎尝试
- `16/13` 更适合 28–32GB 显卡降低余量压力，不足以适配 24GB
- 384p 通常不需要缩短 KV cache；优先用 `balanced` 即可

实现上量化权重仍复用默认 cache，不会因 KV 长度变化重新转换/保存权重。每次 generation 前会按当前参数动态配置 runtime `sink_chunks/window_chunks`，因此 persistent worker 可以在不同 kv_cache 档位间切换。

## 14. 512p low_vram refiner 阶段 GPU utilization 锯齿

现象：512p low_vram 可正常生成，但 full/refiner 阶段 GPU utilization 呈明显锯齿，看起来算力没有吃满。

实测拆解（512p/30s refined）：

```text
backbone stage:     ~84.8s
full/refiner stage: ~152.9s
```

full 阶段稳定窗口中位数：

```text
refiner_ms:        ~676–692ms
vae_decode_ms:     ~133–138ms
feedback_encode:   ~18–19ms
offload_ms:        ~18–27ms
total per window:  ~862–863ms
```

这些子阶段加起来基本等于整个窗口耗时，因此大部分时间并不是 CPU/GPU 空等。锯齿主要来自官方串行反馈结构：

```text
refiner latent
→ VAE decode
→ encode 最后一帧作为下一窗口 feedback reference
→ 下一个 refiner 窗口
```

下一个 refiner 窗口强依赖上一窗口 feedback，所以不能简单流水化。不同阶段的 kernel 形态也不同，SM、memory、copy/DMA 交替会导致任务管理器 utilization 自然波动。

### 已验证但否定的优化

1. **512p low_vram 开启 refiner CUDA graph**
   - 结果：high-res graph capture 显存接近 32GB，不可行
   - 结论：low_vram 继续禁用 refiner graph

2. **去掉每个子阶段的 CUDA synchronize，改用 CUDA events**
   - 结果：full stage 约 `27.9s`，原路径约 `27.5s`；tail median 基本不变
   - 原因：`.cpu()` offload 和 feedback dependency 本身已经形成同步点
   - 结论：无实际收益，已回滚，不保留复杂度

### 后续可能的优化方向

- 增大 refiner window，减少串行边界，但会增加显存并可能改变官方画质语义
- 改造 feedback dependency 实现真正流水化，但偏离官方 pipeline，画质风险高
- 优化 first-window VAE warmup：第一个窗口 decode 可达十几秒，后续窗口只有约 0.14s

当前决策：**暂时不优化这一点**，优先保持 correct/stable 路径。

## 15. performance 模式分辨率峰值与 CUDA graph capture race

按精确输出尺寸 `384×640 / 480×800 / 512×864`、4 秒、refined、NVFP4、performance overlap + CUDA graph 实测：

```text
384×640: torch peak ~22.44GB allocated / ~23.87GB reserved; nvidia-smi external peak ~24.7GB
480×800: torch peak ~25.03GB allocated / ~27.27GB reserved; nvidia-smi external peak ~28.3GB
512×864: torch peak ~26.13GB allocated / ~28.76GB reserved; nvidia-smi external peak ~29.7GB
```

因此 performance 模式大致判断：

```text
384×640: 24GB 非常紧张/边界，32GB 稳妥
480×800: 需要 32GB 级别
512×864: 需要 32GB 级别，且余量只有约 2GB
```

测试中发现并修复一个真实问题：自定义分辨率下 overlap output 线程可能在 backbone CUDA graph capture 期间继续发起 CUDA work，导致 `cudaErrorStreamCaptureInvalidated`。runner 已有 `capture_gate`，但 output 线程之前没有 wait。现在 output job 会在 capture 期间等待 gate，capture 完成后再继续。

## 16. resolution 三档输出尺寸

节点 `resolution` 现在按精确输出尺寸映射：

```text
384 → 384×640
480 → 480×800
512 → 512×864
```

注意这与上游 `resolve_resolution()` 的面积 preset 不同；ComfyUI 节点为了保证一致、可预期的输出尺寸，统一使用 `--avatar-size` 显式指定。

## 17. SystemExit: 2 与 resolution choices

`SystemExit: 2` 通常表示 runner 的 argparse 在启动阶段拒绝了参数，而不是生成过程失败。新增 480 档后曾出现这个问题，因为节点传入了 `--resolution 480`，但 runner choices 仍只有 `384/512/768`。已在 runner 中加入 `480`。

## 18. 480p refiner CUDA graph capture race

480×800 performance 模式中仍可能出现：

```text
cudaErrorStreamCaptureInvalidated
```

 traceback 指向 `dense_refiner.py` 的 `capture_forward` 时，原因不是 backbone capture，而是相反的并发 race：backbone 线程在 refiner CUDA graph capture 期间继续发起 CUDA work。

修复方式是对称 gate：

- backbone capture 期间，output/refiner job 等待 `backbone.capture_gate`
- refiner capture 期间，backbone job 等待 `refiner.capture_gate`
- refiner capture 前先 `torch.cuda.synchronize(device)` drain 已在飞的 CUDA work
- capture 无论成功失败都恢复 gate

修复后 480×800 performance refined 已通过。注意 LG Hot Reload 只 reload 节点模块，不会可靠重启已经存在的 Vidu worker；此类 runner/worker 修复仍建议完全重启 ComfyUI 后端。

## 19. 416×704 与初始 CUDA graph capture 串行化

新增分辨率档：

```text
416（416×704）
```

为了解决自定义分辨率下仍偶发的 backbone/refiner CUDA graph capture race，overlap pipeline 现在在初始 capture 区域（backbone index ≤ 7）强制串行，并等待异步 CPU copy/spool 完成。初始 backbone/refiner graph capture 完成后恢复并发 overlap。

416×704 / performance / refined / 4s 实测：

```text
torch peak: ~23.16GB allocated / ~24.82GB reserved
status: passed
```

4 秒测试的大部分 chunk 都落在初始串行 capture 区域，因此 rows 不能代表长视频 steady 速度；长视频只有前几秒受串行 capture 影响。

## 20. 用户实测 384/448 performance 对比

ComfyUI performance/refined/30s 用户实测：

```text
384×640:
  hot 30s generation: ~31s
  cold start:          ~61s
  VRAM:                ~28.x GB
  quality:             基本清晰

448×736:
  hot 30s generation: ~55s
  cold start:          ~75s
  VRAM:                ~30.4GB，接近 32GB 极限
  quality:             清晰得多
```

解读：448×736 的画质收益明显，但显存余量很小，适合无其他 GPU 负载、worker 已热、allocator 状态干净时使用。若出现 shared-memory spill、卡顿或 OOM，应退到 416×704 或 384×640。416×704 是下一步最值得对比的均衡档。

### 416×704 用户实测补充

```text
416×704 / performance / 30s:
  hot generation: ~48s
  VRAM:           ~29.5GB
```

与 448×736 对比，416 快约 7s、显存低约 0.9GB，但收益不算巨大。448 若能稳定运行，画质收益可能更值得；若重视稳定性和显存余量，384 仍明显更稳。

### 480×800 + kv_cache=10 用户实测

```text
480×800 / performance / kv_cache=10 / 30s:
  generation: ~72s
  VRAM peak:  ~30.1GB
  quality:    相比 kv_cache=default(19) 无明显动作/质量区别
```

这说明 kv_cache=10 在该用户素材上是可用档位。峰值仍接近 32GB，但能稳定完成。若画质/动作在其他素材上也可接受，它比直接降低分辨率更值得优先尝试。
