# Strata RDNA3 · RX 7900 XT / Windows

在 [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) 的基础上，为 **单张 RX 7900 XT 20 GB** 调整 Qwen4-35B-A3B 的 HIP 推理。基于 [上游提交 c5356df](https://github.com/nicejunjie/Strata-rdna3/commit/c5356df2b018e07b9f781d1c49bc72c9dac6182d)，原始项目是 [Niko1221/Strata](https://github.com/Niko1221/Strata)。感谢两位作者及所有贡献者。

[RDNA3 原作者说明（英文）](README.nicejunjie.md) · [Strata 中文说明](README.zh-CN.md) · [Windows 部署示例](tools/hip/windows_local/README.md) · [三轮实测明细](benchmarks/rx7900xt-20261215/README.md) · [许可证](LICENSE)

## Windows 本地管理器

日常只需打开 `Strata.exe`，在左侧模型库选择模型、右侧选择上下文。新增可选的**本机三轮校准**：导入后自动测，或在「高级设置」中对已有模型单独测。对比专家传输、实际缓存容量、长文分块和组合方案；启动时核验硬件、配置、可用资源和对照结果，不重复跑分。查看[界面与使用说明](tools/hip/windows_local/README.md)、[本机三轮报告](benchmarks/rx7900xt-20261216/local-tuning.md)、[历史候选质量复评](benchmarks/rx7900xt-20261216/quality-review.md)和[100 题三轮实测与启用结果](benchmarks/rx7900xt-20261216/quality-v1.md)。

## 测试模型与来源

| 模型 | 实测量化版本 | Hugging Face 仓库 |
|---|---|---|
| GSQ | `IQ3_XXS`、`Q4_K_S` | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Swift | `IQ3_S` | [ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Unsloth | `UD-IQ4_XS`、`UD-Q4_K_XL` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

复现下表时，GSQ 和 Swift 的主分片搭配 `Q8_0` 格式的 n-gram 表（PLE），两个 Unsloth 版本搭配 `IQ4_NL`。原始第二分片若是 `BF16`，导入器会保留它。即使使用相同的计算内核，不同 PLE 的输出和速度也可能不同。

## GSQ Q4_K_S 与 Q4 KV 缓存

GSQ `Q4_K_S` + `Q8_0` PLE 已接入[独立 Windows HIP 引擎](tools/hip/windows_local/README.md#配置如何选择)。Q4_K_S 指模型权重，不代表 KV 缓存也是 Q4。三轮对照中，改用 `q4_0` 后，256K 的 KV 容量从 3.26 降到 1.97 GiB，但固定长文任务平均多用 1.70 秒，生成速度波动较大。**默认仍用 INT8**。[128K / 256K 速度、质量和逐轮记录](benchmarks/rx7900xt-20261216/kv-q4.md)

## 长上下文实测

**GSQ 在 128K 下生成最快（207.71 tok/s），Swift 在接近 256K 下生成最快（185.68 tok/s）。** 主要收益来自生成阶段。输入很长、答案很短时，等待时间主要花在读入上：接近 256K 时 GSQ 与 Swift 的整题耗时反而分别增加了 0.39 和 0.40 秒。

| 模型 | 128K 生成：原部署 → 优化版（tok/s） | 变化 | ≈256K 生成：原部署 → 优化版（tok/s） | 变化 |
|---|---:|---:|---:|---:|
| GSQ IQ3_XXS | 195.26 → **207.71** | +6.38% | 164.77 → **174.02** | +5.62% |
| Swift IQ3_S | 192.86 → **201.26** | +4.35% | 178.78 → **185.68** | +3.86% |
| Unsloth UD-IQ4_XS | 127.05 → **129.11** | +1.62% | 122.73 → **126.32** | +2.93% |
| Unsloth UD-Q4_K_XL | 108.93 → **112.48** | +3.26% | 106.88 → **112.12** | +4.90% |

2026-12-15 本机实测，比较的是已有 AMD 调优的本地原部署和两套优化构建，不是与原作者最新版本直接对比。每侧每档三轮算术平均，不挑轮。实际输入 131,072 / 259,475 tokens；上限 262,144。题目要求从合成长文首、中、尾取回三条事实，输出 177–395 tokens，不能据此推断任意长篇写作的持续吞吐。

48 次长请求均取回全部三条事实，24 对输入、思考内容和答案的哈希及输出长度一致。**这只说明这组测试没有观察到输出变化**，不代表通过了上游完整评测或能保证所有任务的质量。部分对照复用同日同机记录，并非全部交错运行。

[吞吐、首 token 与端到端时间](benchmarks/rx7900xt-20261215/README.md) · [三轮均值 CSV](benchmarks/rx7900xt-20261215/summary.csv) · [逐轮记录 CSV](benchmarks/rx7900xt-20261215/rounds.csv)

### 可选：加快 GSQ 和 Swift 读取长文

Windows 管理器的[高级设置](tools/hip/windows_local/README.md)可以把预填充上限从 2048 调到 4096，保留内置 MTP 4 与原有 KV 精度。此处是单独的三轮对照，测的是读入提示词的速度，不能叠加到上面的生成速度上。

| 模型 | 131,072 token 首次响应（2048 → 4096） | 259,475 token 首次响应（2048 → 4096） | 259,475 token 预填充吞吐变化 |
|---|---:|---:|---:|
| GSQ IQ3_XXS | 43.18 → 34.91 秒 | 93.35 → 74.59 秒 | +25.20% |
| Swift IQ3_S | 46.47 → 36.26 秒 | 100.62 → 77.48 秒 | +29.92% |

同机、Q8_0 PLE、262,144 上限，首 token 时间不含服务加载。快速组 12 次长文检索均取回全部目标，但最终回答与常规组不逐字相同。仅凭这组旧测试不自动启用。新版还支持按模型和上下文分别核验[本机质量复评记录](benchmarks/rx7900xt-20261216/quality-v1.md)，合格且资源充足时可自动使用 4096。

### 可选：加快 UD-Q4_K_XL 读取长文

2026-12-16 同机三轮，实读 259,475 token。使用 [XL 256K 快速预填充入口](tools/hip/windows_local/README.md) 将分块上限从 2048 提到 8192，首 token 从 **190.42 秒降至 82.95 秒**，整题从 192.79 秒降至 86.68 秒。三轮都取回全部三条事实，答案和思考哈希一致。

**不是生成加速**：长文后这 262 个 token 的生成速度从 109.59 降到 69.36 tok/s；普通三题从 156.45 到 156.26 tok/s。常规入口保持不变。[测试口径、质量题与逐题数据](benchmarks/rx7900xt-20261216/README.md)

**同日追加：保留 8192 读入速度，恢复长文后的生成速度。** 新增独立的 [快速预填充 + 专家加速入口](tools/hip/windows_local/启动-Q4_K_XL-256K-快速预填充-专家加速.cmd)。在两边都用 8192 的新一组三轮对照中，改用 `--pcie-mode kernel` 后，259,475 token 输入的首 token 仍约 83 秒，随后 262 token 从 **69.22 提至 110.36 tok/s**，整题 86.66 → 85.28 秒。普通三题从 157.20 到 160.26 tok/s。默认入口不变。这里的增幅是相对原快速入口，不是相对常规 2048。[逐轮对照和限制](benchmarks/rx7900xt-20261216/xl-pcie.md)

### Windows：按本机三轮实测选择专家传输路径（可选）

[启用和校准](tools/hip/windows_local/README.md#专家传输自动选路)后，启动器按单卡设备、引擎、权重和实际参数匹配记录，不靠模型名或文件大小决定。没有记录就保留默认，不在启动时跑分。部署端可通过 `state/auto-pcie.txt` 让原管理器和单模型脚本直接使用本机结果，无须换入口。它复用已有的 `kernel` 路径，**不是在手动加速版上再次提速**。

在本机 XL 256K、8192 分块下，长文读入后生成 346 token，三轮平均 **76.53 → 123.83 tok/s**，引擎读入加生成时间约 **87.36 → 85.56 秒**。这次校准请求的输出长度与上表不同，不宜跨组比较。短文默认路径出现一轮慢值，见[三轮明细和限制](benchmarks/rx7900xt-20261216/auto-pcie.md)。

### GSQ IQ3_XXS：32K 与约 64K 历史记录

| 输入档位 | 实际输入（tokens） | 首 token 等待 | 生成速度 | 信息召回 |
|---|---:|---:|---:|---:|
| 32K | 32,768 | 9.34 秒 | 259.8 tok/s | 3/3 |
| ≈64K | 65,024 | 18.38 秒 | 240.6 tok/s | 3/3 |

这两档来自本机较早的 Windows HIP 构建，每档仅测一轮。使用 Q8 PLE、INT8 KV 和 MTP 4，关闭思考及提示缓存，固定生成 256 tokens。**不是当前优化版的三轮成绩**，不能与上面的 `xhigh` 数据直接比较或据此计算提速。

### 本机测试环境

| 项目 | 配置 |
|---|---|
| GPU | AMD Radeon RX 7900 XT，20 GB，单卡 gfx1100 |
| CPU / 内存 | AMD Ryzen 7 9800X3D，32 GB（2 × 16 GB，6400 MT/s） |
| 系统 / 显示驱动 | Windows 11 专业工作站版 10.0.26300，AMD 32.0.32029.2010 |
| 构建 | HIP，ROCm 工具链 10.2.0，CMake + Ninja，Release，`q4_lite` |
| 推理 | 单并发，MTP 4，`spec-min-p=0.5`，`suffix-draft=0`，INT8 KV 动态增长，prefill 2048，显存预留 2048 MiB |
| 测量 | 热身后请求，无提示缓存复用；`xhigh`、温度 0、top_p 1、seed 42003；不计模型加载 |

## 本分支改动与使用范围

- **GSQ / Swift**：按专家量化类型选择 IQ 计算路径。GSQ 开启融合 gate-up，Swift 使用专属预填充 tile；两者启用快速 KV 流式读取。
- **Unsloth**：IQ4_XS 使用 UD4 模式 2，Q4_K_XL 调整 Q4F 工作块数量。不同模型不共用同一套开关。
- **Windows**：增加 AMD 监控适配、中文界面、本地模型导入和启动示例。[Windows 启动器](tools/hip/windows_local/README.md) 按 HIP 设备、GGUF 结构和 40 层专家索引选择配置，不再要求特定模型名或目录名。未匹配则提示原因并使用通用配置。

这是源码仓库，不附带模型、安装包、个人配置或两套实测二进制。先看 [AMD HIP 构建说明](docs/AMD_HIP.md) 和 [RDNA3 构建与调优说明](README.nicejunjie.md)。[本地部署示例](tools/hip/windows_local/) 的 `core.py` 给出各模型的参数与引擎布局。`tools/hip/launch_*.py` 是开发时的实验脚本，带有固定路径及构建哈希检查，不是通用安装程序；不要将上游预编译发行包当作本分支的优化构建。

CPU 侧脚本测试（不加载模型）：

```powershell
python -B -X utf8 -m unittest discover -s tools/hip -p "test_*.py"
```
