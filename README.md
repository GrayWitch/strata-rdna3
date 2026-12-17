# Strata RDNA3 · Windows 本地推理

本项目基于 [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) 的 [c5356df](https://github.com/nicejunjie/Strata-rdna3/commit/c5356df2b018e07b9f781d1c49bc72c9dac6182d) 开发，原始推理引擎来自 [Niko1221/Strata](https://github.com/Niko1221/Strata)。感谢两位作者和上游贡献者。

这个分支面向 **Windows 上的 AMD Radeon RX 7900 XT（20 GB，`gfx1100`）单卡用户**，通过 HIP 在本地运行 **Qwen4-35B-A3B** 系列原始 GGUF 模型，主打**不修改原始权重、保留完整 `xhigh` 思考、无损 INT8 KV、统一引擎自动调优**，并提供常驻式网页控制台、零显存 CPU 视觉识图及 `cc-switch` / Claude Code 思考强度自动识别支持。

## 核心优化与新特性（2026-12-17）

- **统一 RDNA3 + AVX-512 引擎**（不再需要区分多套专用 `.exe`）：
  - **100% 零门铃长上下文**：单卡弹性 KV 预留 `fresh_n` 块（保留 `1280 MiB` WDDM 裕量），`128K / 256K / 512K` 保持零门铃（`zero-doorbell`）。
  - **消除 Windows WDDM 双峰抖动**：Windows HIP 单卡自动启用 `--pcie-mode kernel` 与 `STRATA_PIN_BY_NEED=1`（非驻留专家 100% 按需锁页），关闭 Windows 侧 `STRATA_ADAPT_OVERLAP`。
  - **FP16 WMMA 融合预填充全格式扩展**：覆盖全部 9 种 256-superblock 格式（`IQ2_XXS/XS/S`、`IQ3_XXS/S`、`IQ4_XS`、`Q4_K`、`Q5_K`、`Q6_K`），实测 0 FP16 溢出。
  - **RDNA3 Wave32 解码 Kernel 与动态 CU Grid**：新增 16-lane 双行 `IQ4_XS` down、`Q4_K` `s27_down`、`IQ2_XS` 融合 gate/up 与 `4 * CU` 网格，6/6 GPU 对通过比特级校验。
  - **修复 Windows Ninja 下 `ggml-cpu` 纯标量编译**：显式指定 `CMAKE_SYSTEM_PROCESSOR=AMD64` 并启用 `-march=native`（9800X3D AVX-512），CPU 算子提速 **6.8×–13.9×**，`native_expert_parity` 归零 `0 failures`。
- **DFlash2 块级投机解码 + `--prefill 6144` + `--suffix-draft 3`**：
  - 集成 `RadixArk/Qwen4-35B-A3B-Dflash2`（Q8_0 约 539 MB）搭配原位全词表头（比传统 MTP 反省约 `150 MiB` 显存，助推 **Swift IQ3_S 在 256K 自动达成 10240 全驻留零门铃**），免去全上下文 MTP 预填充开销。
  - `--prefill 6144` 在 256K 全模型实测零 `#1630` 警告并保留充裕系统提交空间。
- **常驻式统一网页控制台（Web Control Center）**：
  - 常驻 `http://127.0.0.1:18993/`，集 **模型控制中心（5 套小白一键场景模板 + 可折叠白话高级参数 + 术语百科 + 网页端导入 GGUF + 实时日志）**、**聊天**、**实时监控（含 RDNA3 引擎遥测）** 与 **关于** 于一体；切换或停止模型不中断网页访问。
- **CPU 零显存视觉识图（`strata-vision.exe` + `mmproj-BF16`）**：
  - 9800X3D AVX-512 + OpenMP 5.1 编码实测单张图片仅 **`190 ms`**，**0 专家显存占用**，开启 `--vision` 后 `10240` 全驻留零门铃与纯文本速度零回退。
- **`cc-switch` / Claude Code / Qwen API 思考强度自动识别**：
  - `/v1/models` 自动暴露标准别名 `qwen4-35b-a3b` / `qwen4` 与完整 `capabilities` / `supported_parameters`，兼容 Qwen 顶层 `enable_thinking` / `thinking_budget` 及 Anthropic `adaptive` / `output_config.effort` / 高预算→`xhigh`。

## 本机测试环境

| 项目 | 配置 |
|---|---|
| 显卡 | AMD Radeon RX 7900 XT · 20 GB · 单卡 · `gfx1100` |
| 处理器 | AMD Ryzen 7 9800X3D（AVX-512） |
| 内存 | 32 GB（2 × 16 GB，6400 MT/s） |
| 操作系统 | Windows 11 专业工作站版 · 10.0.26300 |
| 显卡驱动 | AMD 32.0.32029.2010 |
| 构建环境 | HIP · ROCm 工具链 10.2.0 · CMake + Ninja · Release |

## 实测速度（三轮交错对照 `AB / BA / AB` 中位数）

2026 年 12 月 16–17 日本机实测。统一使用 **无损 INT8 KV**、`xhigh` 完整思考、单并发、独立重启服务、不复用提示缓存，**DFlash2 (`--spec 8 --draft-conf 0.35`) + `--prefill 6144` + `--suffix-draft 3`**。括号内为相对 12 月 16 日原始基线的提升幅度。

### 1. 128K 上下文

| Qwen4-35B-A3B 模型 | 128K 读取 PP (tok/s) | 128K 自由文本生成 (tok/s) | 代码生成 (tok/s) | 128K 检索汇总 (tok/s) | 端到端总耗时 (s) |
|---|---:|---:|---:|---:|---:|
| **GSQ IQ3_XXS** (`10240` 零门铃) | **5,061** (+62.4%) | **240.0** (+39.3%) | **254.5** | **423.7** | **28.62** (-37.4%) |
| **Swift IQ3_S** (`10240` 零门铃) | **5,143** (+79.2%) | **301.7** (+69.1%) | **252.6** | **357.2** | **27.56** (-43.9%) |
| **GSQ Q4_K_S** (`7682` 槽) | **4,708** (+156.3%) | **210.2** (+121.8%) | **173.5** | **272.1** | **30.90** (-60.4%) |
| **UD-Q4_K_XL** (`6068` 槽) | **4,441** (+211.7%) | **144.0** (+23.4%) | **154.9** | **219.5** | **34.15** (-64.7%) |

### 2. 256K 上下文

| Qwen4-35B-A3B 模型 | 256K 读取 PP (tok/s) | 256K 自由文本生成 (tok/s) | 首字延迟 TTFT (s) | 端到端总耗时 (s) | 最低空闲显存 |
|---|---:|---:|---:|---:|---:|
| **GSQ IQ3_XXS** (`10240` 零门铃) | **4,780** (+72.6%) | **238.2** (+49.6%) | **54.41** (-42.0%) | **57.63** (-41.6%) | 2,528 MiB |
| **Swift IQ3_S** (`10240` 零门铃) | **4,819** (+86.6%) | **239.0** (+42.7%) | **53.97** (-46.4%) | **57.17** (-45.7%) | 1,482 MiB |
| **GSQ Q4_K_S** (`7696` 槽) | **4,461** (+159.6%) | **195.7** (+129.6%) | **58.30** (-61.4%) | **62.22** (-61.1%) | 1,355 MiB |
| **UD-Q4_K_XL** (`6011` 槽) | **4,144** (+205.4%) | **142.2** (+18.3%) | **62.75** (-67.2%) | **68.37** (-65.4%) | 1,378 MiB |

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
