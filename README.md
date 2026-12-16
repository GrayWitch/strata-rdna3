# Strata RDNA3 · Windows 本地推理

本项目基于 [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) 的 [c5356df](https://github.com/nicejunjie/Strata-rdna3/commit/c5356df2b018e07b9f781d1c49bc72c9dac6182d) 开发，原始推理引擎来自 [Niko1221/Strata](https://github.com/Niko1221/Strata)。感谢两位作者和上游贡献者。

这个分支面向 **Windows 上的 AMD Radeon RX 7900 XT 单卡用户**，通过 HIP 在本地运行 Qwen4-35B-A3B 系列 GGUF 模型。Windows 管理器可以导入模型、选择上下文长度、启动本地推理服务，并根据设备、模型结构和本机校准结果选择运行参数。

## 本机测试环境

| 项目 | 配置 |
|---|---|
| 显卡 | AMD Radeon RX 7900 XT · 20 GB · 单卡 · `gfx1100` |
| 处理器 | AMD Ryzen 7 9800X3D |
| 内存 | 32 GB（2 × 16 GB，6400 MT/s） |
| 操作系统 | Windows 11 专业工作站版 · 10.0.26300 |
| 显卡驱动 | AMD 32.0.32029.2010 |
| 构建环境 | HIP · ROCm 工具链 10.2.0 · CMake + Ninja · Release |

## 五款模型的长上下文速度

2026 年 12 月 15–16 日本机实测。下表使用各模型在本机采用的 **INT8 KV** 配置，单位为 **tokens/s**，每项取三轮算术平均。读取指处理输入文本，生成指读完后输出 token，含思考内容。

| Qwen4-35B-A3B 模型 | 128K 读取 | 128K 生成 | 256K 读取 | 256K 生成 |
|---|---:|---:|---:|---:|
| GSQ IQ3_XXS | 3,795.76 | 187.98 | 2,800.47 | 170.28 |
| Swift IQ3_S | 3,634.01 | 170.19 | 3,327.29 | 162.21 |
| GSQ Q4_K_S | 1,797.02 | 92.32 | 1,738.09 | 90.76 |
| UD-IQ4_XS | 1,842.16 | 129.11 | 1,720.49 | 126.32 |
| UD-Q4_K_XL | 1,438.23 | 119.96 | 3,135.19 | 123.83 |

[查看每轮成绩与实际输入、输出长度（CSV）](benchmarks/rx7900xt-20261216/final-speeds.csv)

测试使用单并发、`xhigh`、温度 0、MTP 4。模型热身后发起请求，不复用提示缓存，不计模型加载时间。每行的读取和生成来自同一组请求。128K 和 256K 表示输入长度档位，部分模型的任务和输出长度不同，不宜直接按速度排名。

<details>
<summary>各档实际输入与输出长度</summary>

| 模型 | 128K 输入 / 输出（tokens） | 256K 输入 / 输出（tokens） |
|---|---:|---:|
| GSQ IQ3_XXS、Swift IQ3_S、GSQ Q4_K_S | 128,308 / 768 | 259,410 / 768 |
| UD-IQ4_XS | 131,072 / 395 | 259,475 / 370 |
| UD-Q4_K_XL | 128,308 / 768 | 259,475 / 346 |

输出 768 tokens 的请求为定长写作测试，其余为长文检索。UD-IQ4_XS 使用 12 月 15 日的实测记录。不同机器的显存余量、专家缓存和本机校准结果会影响速度。

</details>

### 32K 与 64K 补充实测

**64K 长文检索**：UD-Q4_K_XL 输入 62,875 tokens，输出 245 tokens，三轮平均读取 **2,355.63 tokens/s**、生成 **133.94 tokens/s**。

**32K 同文追问**：先读入 30,099 tokens，再针对同一篇文档提问。追问复用 28,672 tokens，下表为三轮平均等待时间。

| 模型 | 首问首 token | 追问首 token | 追问完成 |
|---|---:|---:|---:|
| [GSQ IQ3_XXS](benchmarks/rx7900xt-20261216/gsq-tail-32k.json) | 8.827 秒 | 0.557 秒 | 1.644 秒 |
| [Swift IQ3_S](benchmarks/rx7900xt-20261216/swift-tail-32k.json) | 9.617 秒 | 0.606 秒 | 1.388 秒 |

另有 GSQ IQ3_XXS 早期单轮记录：输入 32,768 和 65,024 tokens 时，生成分别为 259.8 和 240.6 tokens/s。该测试关闭思考、固定输出 256 tokens，与上表条件不同。

## 测试模型与来源

| 模型 | 实测量化版本 | Hugging Face 仓库 |
|---|---|---|
| GSQ | `IQ3_XXS`、`Q4_K_S` | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Swift | `IQ3_S` | [ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| Unsloth | `UD-IQ4_XS`、`UD-Q4_K_XL` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

GSQ 和 Swift 搭配 `Q8_0` 格式的 n-gram 表（PLE），两款 Unsloth 模型搭配 `IQ4_NL`。模型名称中的 Q4 表示权重量化，和运行时的 KV 缓存精度是两个不同设置。

## 构建与使用

这里提供源码和 Windows 部署示例，不包含模型权重或完整安装包。

1. 按 [AMD HIP 构建说明](docs/AMD_HIP.md) 和 [RDNA3 构建说明](README.nicejunjie.md) 准备引擎。
2. 按 [Windows 本地部署说明](tools/hip/windows_local/README.md) 准备运行库和管理器。GSQ Q4_K_S 需要支持混合 Q2_K / Q3_K 专家的 `bin/kquants/strata.exe`。
3. 在已部署的管理器中导入 GGUF 主分片和配套 PLE，选择模型及上下文长度，启动服务。

[上游中文说明](README.zh-CN.md) · [测试方法](tools/hip/quality-ab.md) · [许可证](LICENSE)
