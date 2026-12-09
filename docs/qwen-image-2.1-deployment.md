# Qwen-Image-2.1 双卡部署记录（历史）

原记录日期：2026-11-13（Asia/Tokyo）。以下是从操作员本地文档导入并脱敏的历史摘要，记录当时 `qwenimage21-dual` 的准备、修正与测试；本次未重新验证。它不代表当前机器配置，也不提供可直接运行的模式。模式源码、凭据、原始图像和逐请求日志不在公共仓库中。

- 模型卡：<https://www.modelscope.cn/models/Qwen/Qwen-Image-2.1-Turbo>（Qwen-Image-2.1 的 8 步蒸馏加速版：
  7B DiT，CFG=1，前缀 KV cache，文生图 + 编辑同一模型；VAE 4 通道，输出真 RGBA）
- 文本编码器预量化：<https://www.modelscope.cn/models/DiffSynth-Studio/EntroPackPreQuants>
  （`models/Qwen-Image-2.1/text_encoder_8bpp.safetensors`，Qwen3-VL 8B，8bpp 近无损，int8 GEMM）
- 推理框架：DiffSynth-Studio（`diffsynth`）+ EntroPack 解码后端，与 h3image-dual 同栈同版本钉住
- 参考脚本：`examples/qwen_image_21/model_inference/Qwen-Image-2.1-Turbo.py`（diffsynth 仓库）

## 1. 硬件与前提

与 h3image-dual 相同：2× RTX PRO 4000 Blackwell（各 24 467 MiB，sm_120）+ 4060 Ti 显示卡（不参与）；
驱动 615.71.09；`配置的模型挂载盘` 余量充足；系统 Python 3.14 不用，模式独立 Python 3.12 venv。

## 2. 结论（方案）

DiffSynth-Studio Python 管线，最初拟采用双卡按模型分工、全常驻零 offload；最终的 TE offload 修正见 §5：

| 部件 | 包 | 体积 | 设备 |
| --- | --- | --- | --- |
| DiT（Turbo） | `Qwen/Qwen-Image-2.1-Turbo::transformer/*.safetensors`（2 分片） | 14.2 GB | cuda:0 |
| 文本编码器 | `EntroPackPreQuants::models/Qwen-Image-2.1/text_encoder_8bpp.safetensors` | 9.5 GB | cuda:1 |
| VAE（RGBA） | `Qwen/Qwen-Image-2.1::vae/diffusion_pytorch_model.safetensors` | 1.35 GB | cuda:1 |
| processor | `Qwen/Qwen-Image-2.1::processor/` | ~16 MB | CPU |

决策依据：

1. **选 Turbo 而非 base 2.1 默认调度**：base 默认 40 步，Turbo 官方 8 步蒸馏（sigma 表钉自其
   `model_index.json`），支持文生图与编辑，与 H3「六步蒸馏」的测试定位直接可比；marathon 长测才可在一两小时内完成。
   Turbo 与 base 的 DiT 权重不同（sha256 不同），不可混用调度。
2. **TE 用 EntroPack 8bpp 预量化**（H3 同款机制）：cuda:1 上 9.5+1.35 GB，余约 13 GB 给 VAE 2048² RGBA
   编解码工作区，无需 H3 的 TE CPU offload（那是 20.6 GB TE 旁仅剩 2 GB 的无奈之举）；int8 GEMM 快速路径
   （SM ≥ 8.0）同时加速 TE 前向。
3. **VAE/processor 取 base 仓库**：与 diffsynth 官方 Turbo 示例一致。
4. **采样循环内只有 DiT**：KV cache 前缀复用 + CFG=1（无负提示分支），cuda:0 全程零跨卡；
   TE/VAE 每请求各一次，走 `DeviceBridge`（含 `torch.cuda.device` 目标设备上下文——h3image-dual §7
   的静默噪声教训对 EntroPack TE 同样适用）。
5. **本机权重搜索结果**：`模型挂载盘的 Qwen 目录` 仅有 `Qwen-Image-2.1-Fun-Controlnet-Union`
   （7.0 GB controlnet 分支，非基础模型，可作后续扩展）与 `Qwen-Image-2.1-Uncensored-GGUF`
   （GGUF 量化，diffsynth 管线不加载）；基础 DiT/TE/VAE/processor 均缺失，全部从魔搭显式预下载（约 25.1 GB）。

## 3. 部署步骤（已实施）

```bash
cd modes/qwenimage21-dual
./prepare.sh                          # uv venv Python 3.12 + torch 2.13.0+cu130 + diffsynth/entropack 钉住版本
QWEN_FAST_FETCH=1 ./prepare-models.sh # 8 路 range 并行下载 + sha256 校验；SDK 补小文件并复核
mgr register qwenimage21-dual
mgr switch 7                          # 停 h3image-dual（互斥），启动本模式
```

运行期离线（`DIFFSYNTH_SKIP_DOWNLOAD=True`）：缺文件启动即失败；显式缓存环境全部指向
`.runtime/qwenimage21-dual/`；FastAPI 单 worker 于 `:8091`，单槽生成互斥；停止后由控制器核对显存回基线。

## 4. 与 H3 方案的结构差异

| 项 | h3image-dual | qwenimage21-dual |
| --- | --- | --- |
| 采样循环内模型 | DiT + PDD heads（必须同卡） | 仅 DiT（KV cache） |
| TE offload | CPU（VAE 工作区挤不下） | 无（cuda:1 常驻） |
| 调用桥接 | TE `__call__` + VAE encode/decode + posterior shim | TE `__call__` + VAE encode/decode（encode 直接返回张量，无 shim） |
| 输出 | RGB（3ch VAE，无 alpha） | **RGBA（4ch VAE，真透明 PNG）** |
| 步数 | 6（蒸馏） | 8（蒸馏，官方 sigma 表） |
| max_pixels | 4 194 304（2048²） | 同 |

## 5. 实施记录（2026-11-13）

环境实测：与 h3image-dual 完全同栈（Python 3.12.16 / torch 2.13.0+cu130 / diffsynth 2.2.2 `2863804` /
entropack 0.1.7 `4a09f55`）；两卡 sm_120，int8 GEMM 路径就绪。

权重下载（魔搭）：复用 h3image-dual 的 8 路 range 并行 `fetch_parallel.py`（sha256 按魔搭 hub 元数据校验），
25.07 GB 配方数分钟完成；`prepare_models.py` SDK 补齐 processor 小文件并逐文件复核精确字节数。
本机搜索结果见 §2 第 5 条（基础模型组件全部缺失，仅 controlnet 分支与 GGUF 在本地，未用于本配方）。

与 §2 方案的偏差（实施中发现）：

1. **VAE 必须完整解码，TE 换 CPU offload**（两步演进，最终方案同时解决 OOM 与条纹）：
   - 初版为解 cuda:1 显存：非 tiled 的 RGBA 解码瞬时峰值大（1024² 即 >5 GB），与常驻 TE 共存 OOM，
     于是开了管线自带 tiled（tile 256 / stride 192）。**该方案作废**——tiled 解码会产出细微的
     紫绿色竖向条带/瓦片接缝（「赃污」；上游 QwenLM/Qwen-Image-2.1 issue #5 已定位同一根因：
     同一 latent 分块解码有条带、完整解码干净，条纹间距与 tile stride 吻合，与量化/多卡无关）。
     本机复现：uniform-cyan 平色背景图上独立视觉模型可见紫调竖条与瓦片接缝；
     同 seed 对照（tiled vs untiled）平色带每列亮度标准差 0.919 → 0.684，视觉复核 tiled 有接缝、untiled 干净。
   - 最终：`tiled=False` 全量解码 + TE 设 `offload_device=cpu`（h3image-dual 同款：VAE 编解码期间由管线
     `load_models_to_device` 把 9.5 GB TE 换到内存，采样循环与解码后再换回，每请求 PCIe 往返 ~2 s）。
     2048² 解码实测 cuda:1 峰值 20.9/23.5 GiB（TE 已让位），42 s/张；1024² 约 10 s/张。
     diffsynth 的 `QwenImage21VAE._decode` 已内置单帧路径跳过时间特征缓存的优化（社区在 3090 Ti 上
     实测峰值 26.87→15.28 GiB 的同款改动），无需补丁。
2. **2048² 编辑超 cuda:0**：编辑请求把目标 latent 与编辑图 latent 同时送入 DiT（token 数翻倍），
   2048×2048 编辑在 cuda:0 上 OOM（DiT 常驻 14.2 GB + KV cache + 激活）。`serve.py` 限制编辑请求
   `width*height ≤ max_pixels/2`（干净 400 而非 500 OOM）；编辑验证按 H3 marathon 同样在 1024² 进行。

冒烟实测（首版 tiled 配置，2× PRO 4000，驱动 615.71.09，输出经独立视觉模型复核 独立视觉复核 + 复核确认；
切换 untiled 后同套冒烟复测通过，耗时 +1–2 s/张）：

| 项 | 结果 |
| --- | --- |
| 管线加载 | 8.5 s |
| 驻留显存（空载） | cuda:0 13.8 GB（Turbo DiT 常驻），cuda:1 ~1.4 GB（VAE 常驻；TE 按需上卡/CPU offload） |
| 1024×1024 文生图（RGBA） | 9.0 s（tiled）/ ~10 s（untiled），内容与提示词吻合 |
| 2048×2048 文生图（RGBA） | 41–42 s，内容吻合；untiled 解码 cuda:1 峰值 20.9 GiB |
| 1024×1024 透明背景 | 8–9 s，**真 alpha**：边框 alpha 均值 0.8、全图 75.3% 透明、主体不透明；主体完整、背景无杂色，matte 内部有轻微半透明残留（见 §6） |
| 1024×1024 编辑 | 10.7 s，内容吻合 |

## 6. 测试记录（2026-11-13）

测试套件与判定方法复刻 `docs/h3-image-deployment.md` §8（同一 26 项 t2i 提示词 + 4 项编辑换底，
本地 bpp 噪声预筛 + 边框色自动核对 + 独立视觉复核 抽查），新增 RGBA 专项（边框/中心 alpha 统计、
棋盘格合成图 codex 复核、RGBA 编辑往返、同 seed 复现）。两轮记录：

- **第一轮（tiled 解码，148 张 0 失败，原始日志保留在操作员本地）**：作为条带伪影的证据基线
  （见 §5.1）；其 codex 抽查中透明图的「halos/ghosting」判读与独立视觉模型看到的瓦片接缝对应，
  切 untiled 后此类判读消失。
- **第二轮（untiled 最终配置，53 张 0 失败，原始日志保留在操作员本地，operator 中止接管继续外测）**：
  codex 抽查 27/27 GOOD，无 NOISE 判读。

### 6.1 性能（untiled，8 步蒸馏，含 TE 每请求上/下卡）

| 场景 | n | 均值 | 范围 |
| --- | --- | --- | --- |
| 1024² 文生图（RGBA） | 34 | 10.0 s | 9.8–10.2 |
| 2048² 文生图（RGBA） | 10 | 42.1 s | 41.4–42.6 |
| 1024² 编辑 | 8 | 12.2 s | 12.0–12.3 |
| 1024² RGBA 透明图回编 | 1 | 12.3 s | — |

对照 h3image-dual（1024² 16.4 s / 2048² 17.3 s / 编辑 23.5–24.8 s）：本模式 1024² 约快 40%，编辑约快一半；
2048² 慢 2.4×（全量解码 ~20 GiB 工作区 + TE 让位换页，是防条带的必要代价）。

### 6.2 纯色背景精度（两轮一致，模型特性而非解码路径）

| 期望 | 实测（代表 hex） | Δ（两轮范围） | 均匀度 p95 | 结论 |
| --- | --- | --- | --- | --- |
| 白 FFFFFF | FDFDFE | 2–4 | ≤2.5 | ✓ 精准 |
| 黑 000000 | 000000–040303 | 0–8 | ≤11.6 | ✓ 精准 |
| 灰 808080 | 7D7D79 | 1–15 | ≤7.5 | ✓ 精准 |
| 粉 FFC0CB | FBC6C1 | 9–17 | ≤7.3 | ✓（轻微偏移） |
| 黄 FFFF00 | F5D708 | 30–49 | ≤11.9 | ✗ 偏暗去饱和 |
| 蓝 0000FF | 003EFB | 31–65 | ≤5.8 | ✗ 偏亮 |
| 红 FF0000 | CD0000 | 43–56 | ≤6.7 | ✗ 偏暗 |
| 绿 00FF00 | 00B600 | 63–86 | ≤11.6 | ✗ 偏暗 |
| 品红 FF00FF | D400D1 / FF00FF | 0–50（随 seed） | ≤5.7 | ✗~✓ 不稳 |

规律与 H3 同构：无彩色近精准；彩色系统性偏移但**背景均匀度极好**（p95 ≤ 12，hex 跨 seed 高度可复现）。
与 H3 差异：偏移方向更一致、幅度整体更小（H3 品红最差 Δ149；本机两轮品红出现过 Δ0 的精准命中）。

### 6.3 透明与 RGBA 专项（H3 不具备的能力）

- **「背景透明」文生图**：普通措辞（en/zh「背景透明/transparent background」）高频产出**真 alpha**
  （边框 alpha < 1、边框 100% 透明、中心不透明），codex 判主体完整、边缘干净；少数 seed 画成不透明场景
  （两轮合计 19/31 真透明；不含下条）。提示词明确要求「可见棋盘格图案」时按字面画不透明棋盘格（5/5）。
- **「Remove the background」编辑**：**7/7 产出真透明抠像**（边框 alpha ≈ 1–4、70–80% 像素透明），
  独立视觉模型确认主体完整、边缘干净、无白底残留——模型把「移除背景」理解为 alpha 抠除而非替换白底。
- **RGBA 编辑往返**：透明 PNG 回传编辑（换色+保持透明）→ 透明度保持（边框 alpha ≈ 1）、主体完整、codex GOOD。
- **编辑换底均匀性**（与 H3 的关键差异）：Qwen 编辑产出**均匀纯色背景**（p95 2–19；H3 为「重新打光场景」，
  p95 145–170 换底失败）。白 Δ2–4 精准；蓝/品红同文生图的彩色偏移规律（Δ98–160 但均匀）。

### 6.4 题材/文字（历史记录的两轮独立抽查）

摄影/动漫/3D/食物、中英提示词、竖横幅、中文大字海报、多人/计数类提示均出连贯图像；未见题材性失败。

### 6.5 尚未覆盖 / 后续

- 同 seed 复现性检查（marathon 末尾的 repro 项）随 operator 中止未跑完；此前同 seed 同配置两次调用
  已观察到位图一致（A/B 对照依赖此性质成立）。
- 4096²、2752×1536 官方宽幅、base 2.1 的 40 步调度、ControlNet-Union（本机已有 7.0 GB 权重）。
- **双路单卡变体**（每卡一条完整流水线，`dit_7bpp` 挡、≤1536²、~2× 吞吐）已论证待建，见 §8。

## 7. 外部接口（交接）

当时服务监听 8091 端口，单槽互斥，忙碌返回 503。实际绑定地址与鉴权由操作员配置；本文不发布原部署的网络身份。
端点与参数见 `modes/qwenimage21-dual/README.md`；输出 RGBA PNG + 逐张 JSON 记录落
`.runtime/qwenimage21-dual/outputs/`。测试脚本（smoke_test.py / marathon.py / summarize.py / stripe_metric.py）
均为 operator 本地工具，不在生命周期路径上。

## 8. 双路单卡变体（已论证，待建）

当前双卡分工在单请求内两卡串行（TE→DiT→VAE 顺序执行），分工只解决「放得下」不提升吞吐。双路单卡
（每卡一条完整流水线，参照 wan 双模式先例）以提高吞吐为目标；尚未实施，不能把该目标当成实测结果，显存账（2048² 全量解码实测 ~19.8 GiB）：

| 配方 | 常驻 | 1024²/1536² 零换页 | 2048² 全量解码 |
| --- | --- | --- | --- |
| DiT bf16 14.2 + TE 8bpp | 25 GiB ✗ | 需 TE 换页 | ✗（fp8 也放不下） |
| **DiT 7bpp 6.3 + TE 8bpp** | 17.2 GiB | ✓ / ✓（~18.8 GiB） | ✗ 需 DiT 让位 |

推荐配方 `dit_7bpp`（int8，质量近 bf16，避免 fp8_5bpp 降挡）+ 车道封顶 1536²，1024² 级全常驻零换页；
2048² 与 bf16 全精度继续走本模式。建前先做 7bpp vs bf16 同 seed A/B（指标 + 独立视觉模型盲比）。
