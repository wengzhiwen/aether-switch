# MiniMax-H3-Image 双卡部署记录（历史）

原记录日期：2026-11-13（Asia/Tokyo）。以下是从操作员本地文档导入并脱敏的历史部署摘要，保留当时的方案、修正和测量范围；本次未重跑这些推理测试。它不代表当前机器配置，也不是可直接启动的公共模式。模式实现、凭据和原始测试制品仍保留在操作员部署中。

- 模型卡：<https://www.modelscope.ai/models/DiffSynth-Studio/MiniMax-H3-Image-EntroPack>（MiniMax-H3-Image AdaLN-pruned，20.1B，六步蒸馏采样，prune 无损但仅限该调度）
- 推理框架：DiffSynth-Studio（`diffsynth`）+ EntroPack 解码后端
- 参考脚本：`examples/minimax_h3_image/model_inference{,_low_vram}/MiniMax-H3-Image-Pruned-EntroPack.py`

## 1. 硬件与前提（2026-11-12 实测）

| 项 | 值 |
| --- | --- |
| GPU | 2× NVIDIA RTX PRO 4000 Blackwell，各 24 467 MiB，compute capability 12.0 |
| GPU2 | RTX 4060 Ti 8GB（SM 8.9）——不参与推理，留作显示卡 |
| 驱动 | 615.71.09（10-31 验收记录时为 595.99.02，之后已升级；两种驱动均可跑 cu130 轮子） |
| 内存 / 磁盘 | 89 GB RAM；`/` 余 560 GB（环境、源码）；`配置的模型挂载盘` 余 649 GB（权重） |
| 系统 Python | 3.14.4（太新，triton/cupy 轮子覆盖不确定；本模式用独立 Python 3.12 venv，不动系统环境） |

## 2. 结论

DiffSynth-Studio Python 管线，双卡按模型分工、全常驻零 offload：

| 部件 | 包 | 体积 | 设备 |
| --- | --- | --- | --- |
| DiT | `models/dit_8bit_int8.safetensors` | 20.2 GB | cuda:0 |
| 文本编码器 | `EntroPackPreQuants:models/MiniMax-H3/text_encoder_6bpp.safetensors` | 20.6 GB | cuda:1 |
| VAE | `MiniMax-H3-Image-EntroPack:models/vae_int8.safetensors` | 0.77 GB | cuda:1 |
| PDD heads | `MiniMax/MiniMax-H3-Image:pdd_fused_heads.safetensors` | 小 | cuda:1 |

- cuda:0 余约 4 GB 给 DiT 激活；4096×4096 若 OOM，DiT 降档 `dit_7bit_int8`（17.75 GB，官方 featured workflow 同款）。
- cuda:1 合计约 22 GB，余量给 TE 编码与 VAE 解码工作区。
- 4060 Ti 放不下最小 11 GB 的 TE 包，不参与。

## 3. 决策依据

1. **int8 GEMM 快速路径可用。** `int8_*` 包前向用 INT8 GEMM，快于 BF16 GEMM，要求 Triton + 计算能力 ≥ 8.0。SM 12.0 满足；无需 NCCL/多进程通信。
2. **48 GB 双卡可以全常驻，顶到接近无损档。** 模型卡的"24 GB 单卡"配方（7bit DiT + TE offload）是单卡极限；双卡分工后 DiT 可用 8bit（敏感层 8.5 bpp），TE 用 6bpp，无 CPU/磁盘搬运，六步采样期间零跨设备权重传输。
3. **DiffSynth 的 VRAM 管理原生支持按模型指定设备。** 每个 `ModelConfig` 可带独立 `vram_config`（offload/onload/preparing/computation 各自 device+dtype）。本方案只设 `computation_device`，其余态默认跟随 computation，即"常驻"。
4. **形态选择**：脚本/API 是唯一能干净利用两卡常驻的方式；ComfyUI（DiffSynth-ComfyUI featured workflow）是单进程单卡为主，适合交互式但浪费一张卡；每卡一实例可换 2× 吞吐，但单卡放不下 8bit DiT + TE 常驻，TE 必须换挡或 offload，牺牲单张速度。首期选脚本/API。

## 4. 最初准备方案（历史草案）

### 4.1 显式准备环境

环境准备属于显式操作，不由 `check`、`probe` 或切换触发。解释器与依赖必须位于 `modes/h3image-dual/.venv/`，源码和构建产物留在模式本地；模型权重放在配置的挂载盘。实际测试版本见 §7，准备时分别固定 Python、PyTorch、DiffSynth-Studio、EntroPack 和 CuPy，不能把当时的 `main` 当作版本固定值。

### 4.2 权重（预下载到模型挂载盘，之后离线）

```bash
export DIFFSYNTH_MODEL_BASE_PATH=/srv/models/H3-Image
export DIFFSYNTH_DOWNLOAD_SOURCE=modelscope
# 用 4.3 的脚本首次运行即完成下载，合计约 46 GB：
#   dit_8bit_int8 20.2 + text_encoder_6bpp 20.6 + vae_int8 0.77 + pdd/processor 小件
# 备选档位一并说明：dit_7bit_int8 17.75（OOM 回退用）
```

按仓库规矩：预下载完成后，正式模式配方要求文件齐备、缺失即失败，不做隐式下载；模式子进程用显式缓存变量，不改 HOME。

### 4.3 离线运行边界

显式准备阶段下载并核对权重、sidecar 和 processor；正式运行只接受已经存在且校验通过的本地文件。上游示例的 `download_if_necessary()` 只能用于准备，不能放进中控适配器的正常生命周期。按模型配置设备的最初方案不足以保证正确运行；PDD 同卡、设备桥接、TE offload 与 CUDA 设备上下文的必要修正见 §7。

### 4.4 验收要点（实施时）

- 4096×4096 与 2048×2048 各跑一次，记录 cuda:0 峰值显存（判定 8bit DiT 是否需要降 7bit）；
- 冒烟一次编辑工作流（`edit_image`）确认双卡路径无设备断言；
- 停止后 GPU 显存回到基线（≤ 256 MiB 桌面基线，见 `machine.toml`）。

## 5. 风险与回退

| 风险 | 表现 | 回退 |
| --- | --- | --- |
| 8bit DiT + 4K 激活超 cuda:0 | OOM | DiT 换 `dit_7bit_int8`（-2.45 GB） |
| 按模型跨卡不被管线某处假设接受 | 设备断言/报错 | TE/VAE 改 `offload_device="cuda:1"` + `computation_device="cuda:0"` 的分层搬运（仍吃两卡显存池，稍慢） |
| triton/cupy 与 sm_120 轮子缺失 | EntroPack 后端启动失败并点名缺件 | 对齐 torch CUDA 大版本重装 cupy；仍不行退非 int8 包 `dit_8bit`（同质量，BF16 GEMM 稍慢） |
| Python 3.14 系统环境被误用 | 装包失败 | 适配器使用模式内的绝对解释器路径 |

## 6. 当时的 server_mgr 集成

已升级为正式互斥模式 `h3image-dual`（别名 `h3`/`6`）：按旧整机独占控制契约运行，应用使用配方中有序的两个 GPU UUID，模式本地 venv 按仓库惯例放 `modes/h3image-dual/.venv`、权重于 `/srv/models/H3-Image`；子进程显式 `DIFFSYNTH_MODEL_BASE_PATH`，运行期叠加 `DIFFSYNTH_SKIP_DOWNLOAD=True`（缺文件即失败，无隐式下载）；FastAPI 单 worker 于 `:8090`，单槽生成互斥；停止后由控制器核对显存回基线。

## 7. 实施记录（2026-11-13）

环境实测：Python 3.12.16 / torch 2.13.0+cu130 / diffsynth 2.2.2（`2863804`）/ entropack 0.1.7（`4a09f55`）/ cupy-cuda13x 14.2.0；两卡 sm_120，int8 GEMM 路径就绪。

权重下载（魔搭）：SDK 单流经 modelscope.ai 约 2 MB/s、经默认 modelscope.cn 约 7 MB/s；模式内 8 路 range 并发（`fetch_parallel.py`，按 hub 元数据校验 sha256 与字节数）实测 85–95 MB/s，41.6 GB 配方 + 17.7 GB 7bit 回退包约 8 分钟完成。运行期全离线。

与 §2 方案的偏差（实施中发现）：

1. **PDD heads 移到 cuda:0**（12 MB，随 DiT 计 20.2 GB）：`model_fn` 在采样循环内同时调用 DiT 与 PDD，两者必须同卡；§2 表中把 PDD 放 cuda:1 不可行。
2. **§5 风险 2 成真**：DiffSynth 管线把所有输入张量建在单一 `pipe.device`（cuda:0），VRAM 包装层不搬输入，TE 直接前向会设备断言。未采用 §5 的分层搬运回退（各阶段 40 GB 级跨卡往返，且瞬态显存超单卡容量）；改为模式内 `DeviceBridge`：TE/VAE 常驻 cuda:1，调用时入参搬至 cuda:1、结果搬回 cuda:0（VAE posterior 经 shim）。两者每请求各前向一次，采样热循环（DiT+PDD）仍零跨卡。TE 另设 `offload_device=cpu`：VAE 的 2048² 编/解码工作区放不进 TE 旁边（24 GB 卡仅余约 2 GB），由管线自身 `load_models_to_device` 分阶段换入换出（实测搬移正常，每请求 PCIe 往返 2×20.6 GB）。
3. **全新增的关键约束——设备上下文**：EntroPack 的部分内核/工作区经由 `torch.cuda.current_device()` 解析设备。混合设备推理中进程当前设备是 cuda:0，而 TE/VAE 在 cuda:1 计算，这些路径落在错误的卡上并**静默产出垃圾**（无 CUDA 错误、无 NaN 崩溃，仅输出彩色噪声条纹）。修复：`DeviceBridge` 调用期间进入目标 GPU 的 CUDA 设备上下文。修复前 2048² 生成约 45 s 且全部为噪声；修复后 18.4 s 且内容正确（落在错误设备的内核路径同时更慢）。

### 7.1 首轮验证的教训（记录在案）

首次冒烟验收（2026-11-13 凌晨）报告「冒烟全过、输出与提示词吻合」——**该结论是错误的**：所有输出实际均为噪声。错误源于以「肉眼一瞥 + 文件大小 + 耗时合理」代替了真正的输出内容核验；事后由操作员人工检视与独立视觉模型复核发现全部为噪声。教训：

- 图像服务验收必须核验输出内容本身（独立模型判定或结构化指标）；HTTP 200、耗时、文件大小、可解码 PNG 都不能作为「生成正确」的证据。
- 首次误判一度把排查引向「编辑请求触发状态退化」「内核缓存污染」「显存墙静默污染」等错误方向。二分实验（官方单卡对照 ✅ → 我的加载路径单卡 ✅ → 物理第二卡单卡 ✅ → 双卡+桥接 ❌）才把故障钉在桥接层，最终定位到设备上下文。

### 7.2 修复后实测（六步蒸馏，输出经 codex 复核）

| 项 | 结果 |
| --- | --- |
| 管线加载 | 约 10 s（safetensors mmap + 热页缓存） |
| 驻留显存（空载） | cuda:0 19.8 GB（DiT+PDD），cuda:1 0.74 GB（VAE 常驻；TE 按需上卡/CPU offload） |
| 2048×2048 文生图 | 18.4 s，内容与提示词吻合 |
| 1024×1024 文生图 | 16.5 s，内容吻合 |
| 1024×1024 编辑 | 26.8 s，内容吻合 |
| 长时边界探索 | 见 操作员保留的逐请求测试记录（多题材/语言/长宽比/文字/编辑，含 codex 抽查记录） |

4096×4096 未验证：API `max_pixels` 维持 2048²，待专门验收后再放开；届时按 §5 换 7bit DiT 的回退仍可用（回退包已预下载）。

原始停止证据保留在操作员本地，未随本文发布。

## 8. 测试记录（2026-11-13，服务连续运行约 1.5 小时）

三轮测试共 **184 张图生成成功**（另有 3 次客户端错误：双客户端抢单槽时期的服务端正确 503，客户端重试机制加入前，非服务故障）；codex（gpt-6.1-sol）抽查 58 张全部 GOOD。原始记录：操作员保留的逐请求测试记录（每张含提示词、seed、耗时、本地噪声评分、边框色统计与 codex 判定）。

### 8.1 性能（修复后，六步蒸馏）

| 场景 | n | 均值 | 范围 |
| --- | --- | --- | --- |
| 1024² 文生图 | 66 | 16.4 s | 16.1–19.5 |
| 2048² 文生图 | 41 | 17.3 s | 16.5–20.4 |
| 2048×1024 / 1024×2048 | 19 | 16.7–16.9 s | 16.3–19.8 |
| 1024² 编辑 | 22 | 23.5–24.8 s | 23.0–26.6 |

吞吐约 208 张/小时（2048²）；seed 复现性验证：同 seed 两次调用边框色逐位一致。长时间连续运行（150+ 张）无性能漂移、无显存泄漏迹象（空载 cuda:0 19.8 GB / cuda:1 1.2 GB 恒定）。

### 8.2 题材/边界（第一轮 139 张，20 类提示词）

摄影/油画/水彩/动漫/3D/极简、中英提示词、竖幅横幅、中英文字海报、多人合影、计数（三只猫）、空间排列（左中右三杯）全部可出连贯图像（抽查全 GOOD）。文字渲染（中/英海报）可产生可读的大字标题。未发现题材性失败。

### 8.3 背景控制专项（第二轮 34 张 + 双底抠像）

**管线为纯 RGB（3 通道 VAE），架构上无法输出 alpha 透明**——「透明背景」提示词下模型将其渲染为透明占位符样式（完美均匀品红场 p95=1.4、近白、或真实棋盘格图案），不可能直接得到透明 PNG。

**指定纯色背景**（边框自动色差核对，Δ≤16 判命中）：

| 期望 | 实测（均值） | Δ | 结论 |
| --- | --- | --- | --- |
| 纯白 FFFFFF | (255,255,255) | 0–7 | ✓ 精准 |
| 纯黑 000000 | (3,3,3) | 3 | ✓ 精准 |
| 键控绿 00FF00 | (4,253,12) | 12 | ✓ 可用（均匀度 p95=3.6） |
| 粉 FFC0CB | (238,205,209) | 16 | ✓（轻微去饱和） |
| 灰 808080 / 红 / 蓝 / 黄 / 品红 | — | 31–154 | ✗ 色相可辨但偏暗/去饱和，品红最差（149,10,100） |

规律：无彩色（白/黑）几乎精确；彩色系统性偏暗、去饱和；**背景均匀度极佳**（p95≤4.3，即都是纯色，只是色值不精确）。要求精确彩色时需生成后校正或用白/黑底。

**编辑换底**（「把背景换成纯 X 色」）：出图连贯（codex GOOD）但**不产生均匀纯色背景**（边框 p95 偏差 145–170，即背景仍含场景内容与光影）——编辑模型倾向「重新打光的场景」而非「抠像换底」。精确换底应走生成路径而非编辑路径。

**双底差分抠像（`dual_bg_alpha.py`，产出真 RGBA）**：同一提示词同 seed 分别以纯绿/纯红背景生成两张，按「双图各自背景相似度取 max」判背景（主体位移不侵蚀、互补色抵消溢色），均值取色，输出 alpha PNG + 棋盘格验证图。实测（红色运动鞋）：主体完整无侵蚀（codex 判定），边缘残留少量绿色溢色与粉红镶边（经典 matte 溢色，生产用途加 defringe 后处理即可）。成本 = 两次生成（约 33 s）。这是该 RGB 管线获得透明 PNG 的正确路径。

### 8.4 尚未覆盖

- 4096×4096（`max_pixels` 未放开；预期需 7bit DiT 回退挡位，已预下载）
- cfg_scale≠1 的负提示工作流、非 6 步调度
- 高并发下的排队行为（服务为单槽互斥，超出本模式范围）
