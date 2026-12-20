# Strata RDNA3 · Windows 本地推理

本项目基于 [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) 的 [c5356df](https://github.com/nicejunjie/Strata-rdna3/commit/c5356df2b018e07b9f781d1c49bc72c9dac6182d) 开发，原始推理引擎来自 [Niko1221/Strata](https://github.com/Niko1221/Strata)。感谢两位作者和上游贡献者。

这个分支面向 **Windows 上的 AMD Radeon RX 7900 XT（20 GB，`gfx1100`）单卡用户**，用 HIP 在本地运行 Qwen4-35B-A3B 系列模型。提供 GGUF 导入、INT8 KV、DFlash2 推测解码、网页控制台、CPU 视觉识图及思考强度设置。以下测试使用已准备好的原生模型包，并不代表任意 GGUF 或 Vulkan 后端都能获得相同收益。

## 当前引擎与原部署版：同机直接对照

**改动长文末尾后再次提问，节省的等待时间最多。** GSQ 在 120K 输入下修改末尾，等到首个 token 的时间从 2.737 秒降到 1.502 秒。Swift 在 128K 输入下生成均速提高 8.11%，但算上读取时间，整次请求只缩短 1.45%。显存足以放下所有专家时，换引擎并不一定更快。

A 是原部署目录 `bin/strata.exe`（SHA-256 前缀 `9ca3d37e`），B 是[当前 HIP 源码](https://github.com/GrayWitch/strata-rdna3/commit/6df670da34a4a289644ab2b56143280ff446a490)的实验构建（`b4f528f9`），**显式开启候选策略**。不是两套默认配置的对照，也不表示已更新部署包。两边使用同一份模型和运行库，未修改权重或降低 KV 精度。

### Swift IQ3_S：首次读取并生成

| 实际输入 / 输出 token | 读取 tok/s，A → B | 生成 tok/s，A → B | 请求耗时，A → B |
|---|---:|---:|---:|
| 131072 / 1024 | 5140.35 → 5124.36（-0.31%） | 161.32 → 174.41（+8.11%） | 31.943 → 31.479 s（-1.45%） |
| 261632 / 256 | 4925.47 → 4939.55（+0.29%） | 171.49 → 164.24（-4.23%） | 54.656 → 54.568 s（-0.16%） |

B 启用 `STRATA_AUTO_RESIDENCY=1`，根据显存余量决定是否把初始显存 KV 从 64K 调至 32K，**最大窗口仍是 256K**。128K 输入时，原版三次有两次放下了全部专家，B 三次都放下了；第一对生成从 137.72 到 180.09 tok/s，后两对未见一致提升。接近 256K 的测试中，双方六次都放下全部专家，B 保留 64K 初始 KV。**生成均速下降 4.23%**，差异主要来自第一对（179.03 → 156.60 tok/s），整次请求耗时基本持平。两行输出长度不同，不能用来估算上下文增长带来的降速。

> 为什么之前有 **+26.67%**？那是[同一实验构建开关前后的对照](docs/hip-residency-validation.md)，关闭开关时三轮都只有部分专家驻留。本次直接运行原部署版，三轮中仅一轮出现这种情况，因此不能把 26.67% 当成升级后的普遍提升。

### GSQ IQ3_XXS：同一进程连续三次请求

| 请求 | A 首 token | B 首 token | 等待时间变化 | 重新读取 token，A → B |
|---|---:|---:|---:|---:|
| 首次提交 122880 tokens | 23.802 s | 23.827 s | +0.10% | 122880 → 122880 |
| 修改末尾的编号，重新提问 | 2.737 s | 1.502 s | -45.12% | 12311 → 6167 |
| 恢复原文，再次提问 | 2.651 s | 0.760 s | -71.33% | 12288 → 2816 |

B 在自动驻留之外启用 `--prompt-cache-tail` 和 `STRATA_KEEP_RECENT_TAIL=1`。两边都是 6 个检查点槽位。新策略优先保留末尾附近的共同前缀，减少重读；**不是生成速度提高 71%**。对更早位置的编辑，保留末尾可能挤掉更有用的旧检查点。

**测法与边界**：本机单卡、同一 262144 窗口、INT8 KV、DFlash2、预留 2048 MiB、关闭思考。按 AB / BA / AB 交错三轮，每次独立重启并预热，表中为算术平均；时间从发送已分词输入起算，不含启动、分词、HTTP 和界面。Swift 12 次与 GSQ 18 次编号检查全部正确，未评估长文全文质量。桌面显存占用有变化，样本只有三对。UD-Q4_K_XL 另一次候选测试因系统提交余量不足中止，无可靠增幅；GSQ Q4_K_S 未做本次直接对照。

[本次逐轮数据与完整哈希](docs/hip-deployment-comparison.json) · [五项实验与质量抽查](docs/hip-residency-validation.md) · [复测方法与独立审查清单](docs/hip-engine-review.md)

## 本机测试环境

| 项目 | 配置 |
|---|---|
| 显卡 | AMD Radeon RX 7900 XT · 20 GB · 单卡 · `gfx1100` |
| 处理器 | AMD Ryzen 7 9800X3D（AVX-512） |
| 内存 | 32 GB（2 × 16 GB，6400 MT/s） |
| 操作系统 | Windows 11 专业工作站版 · 10.0.26300 |
| 显卡驱动 | AMD 32.0.32029.2010 |
| 构建环境 | HIP · ROCm 工具链 10.2.0 · CMake + Ninja · Release |

## 引擎与控制台功能

- **统一 RDNA3 + AVX-512 引擎**（不再需要区分多套专用 `.exe`）：
  - **弹性 KV 与专家缓存**：显存足够时可使用全专家驻留的零门铃路径；请以引擎实际分配的槽位和 `zero-doorbell graph` 日志为准。
  - **减少 Windows WDDM 抖动**：Windows HIP 单卡自动启用 `--pcie-mode kernel` 与 `STRATA_PIN_BY_NEED=1`（非驻留专家 100% 按需锁页），关闭 Windows 侧 `STRATA_ADAPT_OVERLAP`。
  - **FP16 WMMA 融合预填充全格式扩展**：覆盖全部 9 种 256-superblock 格式（`IQ2_XXS/XS/S`、`IQ3_XXS/S`、`IQ4_XS`、`Q4_K`、`Q5_K`、`Q6_K`），实测 0 FP16 溢出。
  - **RDNA3 Wave32 解码 Kernel 与动态 CU Grid**：新增 16-lane 双行 `IQ4_XS` down、`Q4_K` `s27_down`、`IQ2_XS` 融合 gate/up 与 `4 * CU` 网格，6/6 GPU 对通过比特级校验。
  - **修复 Windows Ninja 下 `ggml-cpu` 纯标量编译**：显式指定 `CMAKE_SYSTEM_PROCESSOR=AMD64` 并启用 `-march=native`（9800X3D AVX-512），CPU 算子提速 **6.8×–13.9×**，`native_expert_parity` 归零 `0 failures`。
- **DFlash2 块级投机解码 + `--prefill 6144` + `--suffix-draft 3`**：
  - 集成 `RadixArk/Qwen4-35B-A3B-Dflash2`（Q8_0 约 539 MB）搭配原位全词表头（比传统 MTP 节省约 `150 MiB` 显存，为专家缓存留出空间），免去全上下文 MTP 预填充开销。
  - `--prefill 6144` 是本机测试参数。使用较大模型前请确认系统可提交内存余量，不能只看空闲显存。
- **常驻式统一网页控制台（Web Control Center）**：
  - 常驻 `http://127.0.0.1:18993/`，集 **模型控制中心（5 套小白一键场景模板 + 可折叠白话高级参数 + 术语百科 + 网页端导入 GGUF + 实时日志）**、**聊天**、**实时监控（含 RDNA3 引擎遥测）** 与 **关于** 于一体；切换或停止模型不中断网页访问。
- **CPU 零显存视觉识图（`strata-vision.exe` + `mmproj-BF16`）**：
  - 9800X3D AVX-512 + OpenMP 5.1 编码实测单张图片仅 **`190 ms`**，**0 专家显存占用**，开启 `--vision` 后 `10240` 全驻留零门铃与纯文本速度零回退。
- **`cc-switch` / Claude Code / Qwen API 思考强度自动识别**：
  - `/v1/models` 自动暴露标准别名 `qwen4-35b-a3b` / `qwen4` 与完整 `capabilities` / `supported_parameters`，兼容 Qwen 顶层 `enable_thinking` / `thinking_budget` 及 Anthropic `adaptive` / `output_config.effort` / 高预算→`xhigh`。

## 历史成绩：不同任务，不用于本次增幅计算

<details>
<summary>展开查看四款模型的 xhigh、代码、检索与质量记录</summary>

以下保留旧版 README 的成绩。原记录采用 `xhigh`、INT8 KV、单并发、独立重启、不复用提示缓存；速度取三轮中位数。它与上面的关闭思考、固定输出长度、算术均值不是同一测试。表中槽数只代表对应测试时的状态。

### 1. 128K 上下文

| Qwen4-35B-A3B 模型 | 128K 读取 PP (tok/s) | 128K 自由文本生成 (tok/s) | 代码生成 (tok/s) | 128K 检索汇总 (tok/s) | 端到端总耗时 (s) |
|---|---:|---:|---:|---:|---:|
| **GSQ IQ3_XXS** (`10240` 零门铃) | **5,061** | **240.0** | **254.5** | **423.7** | **28.62** |
| **Swift IQ3_S** (`10240` 零门铃) | **5,143** | **301.7** | **252.6** | **357.2** | **27.56** |
| **GSQ Q4_K_S** (`7682` 槽) | **4,708** | **210.2** | **173.5** | **272.1** | **30.90** |
| **UD-Q4_K_XL** (`6068` 槽) | **4,441** | **144.0** | **154.9** | **219.5** | **34.15** |

### 2. 256K 上下文

| Qwen4-35B-A3B 模型 | 256K 读取 PP (tok/s) | 256K 自由文本生成 (tok/s) | 首字延迟 TTFT (s) | 端到端总耗时 (s) | 最低空闲显存 |
|---|---:|---:|---:|---:|---:|
| **GSQ IQ3_XXS** (`10240` 零门铃) | **4,780** | **238.2** | **54.41** | **57.63** | 2,528 MiB |
| **Swift IQ3_S** (`10240` 零门铃) | **4,819** | **239.0** | **53.97** | **57.17** | 1,482 MiB |
| **GSQ Q4_K_S** (`7696` 槽) | **4,461** | **195.7** | **58.30** | **62.22** | 1,355 MiB |
| **UD-Q4_K_XL** (`6011` 槽) | **4,144** | **142.2** | **62.75** | **68.37** | 1,378 MiB |

### 3. 512K 极限上下文与 400 项客观质量验收

- **GSQ IQ3_XXS 512K 实测**（输入 `513,671` tokens + 20 项长文大海捞针检索综合）：读取 **`3,519.5 tok/s`**、生成 **`270.71 tok/s`**、TTFT `146.22 s`、**100% 零门铃**（最低空闲显存 `1,126 MiB`）、质量 **`20 / 20` 满分**。
- **400 项客观质量门禁**（四模型各 128K 长文 20 项检索 + 80 项数学/逻辑/短题，全程 `0` 崩溃、`0` `non-finite`）：

| 模型 | 128K 20 项检索综合 | 80 项数学/逻辑/短题 | 100 项总分 |
|---|---:|---:|---:|
| GSQ IQ3_XXS | **20 / 20** | 76 / 80 | **96 / 100** |
| Swift IQ3_S | **20 / 20** | **80 / 80** | **100 / 100** |
| GSQ Q4_K_S | **20 / 20** | 77 / 80 | **97 / 100** |
| UD-Q4_K_XL | **20 / 20** | 79 / 80 | **99 / 100** |
| **四模型合计** | **80 / 80 (100%)** | **312 / 320 (97.5%)** | **392 / 400 (98.0%)** |

> 历史基线记录仍归档于 [benchmarks/rx7900xt-20261216/final-speeds.csv](benchmarks/rx7900xt-20261216/final-speeds.csv)。说明：不同任务草稿命中率差异较大，自由文本/长思考约 `144–302 tok/s`，代码与结构化检索因命中率更高可达 `220–424 tok/s`。

</details>

## 测试模型与配套权重来源

| 组件 / 模型 | 实测版本 | Hugging Face 仓库 |
|---|---|---|
| GSQ | `IQ3_XXS`、`Q4_K_S` | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Swift | `IQ3_S` | [ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Unsloth | `UD-IQ4_XS`、`UD-Q4_K_XL`、`mmproj-BF16` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| DFlash2 草稿模型 | `Qwen4-35B-A3B-Dflash2`（打包为 Q8_0 `.pack`） | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |

GSQ 和 Swift 搭配 `Q8_0` 格式的 n-gram 表（PLE），两款 Unsloth 模型搭配 `IQ4_NL`；视觉识图共用 `mmproj-BF16.gguf`（放入部署目录 `vision/mmproj-Qwen4-35B-A3B-BF16.gguf`）。

## 构建与使用

这里提供源码和 Windows 本地部署脚本，不包含模型权重或完整安装包。

1. 按 [AMD HIP 构建说明](docs/AMD_HIP.md) 和 [RDNA3 构建说明](README.nicejunjie.md) 编译统一引擎 `strata.exe`（Windows Ninja + clang 请传 `-DCMAKE_SYSTEM_PROCESSOR=AMD64 -DSTRATA_PORTABLE=OFF` 以启用本机 AVX/AVX-512）；如需视觉识图，使用 `tools/vision` 编译 CPU 版 `strata-vision.exe` 并将 `libomp140.x86_64.dll` 放于同目录。
2. 按 [Windows 本地部署说明](tools/hip/windows_local/README.md) 准备运行库与 `tools/hip/windows_local/` 控制台脚本；可选使用 `tools/dflash2_pack.py` 打包 `dflash2/qwen4-35b-a3b-dflash2.pack`。
3. 运行 `Strata.exe`（或 `python web_hub.py --open`）自动打开网页控制台 `http://127.0.0.1:18993/`，直接选择场景模板并启动模型（设 `STRATA_CLASSIC_GUI=1` 可切回旧版 Tkinter 窗口）。
4. 外部客户端接入（`cc-switch` / Claude Code / OpenAI 客户端）：OpenAI Base URL `http://127.0.0.1:18993/v1`，Anthropic Base URL `http://127.0.0.1:18993`，推荐将模型名映射为 **`qwen4-35b-a3b`** 以自动启用思考强度调节与视觉识图。

[上游中文说明](README.zh-CN.md) · [测试方法](tools/hip/quality-ab.md) · [许可证](LICENSE)
