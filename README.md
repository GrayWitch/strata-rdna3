# Strata RDNA3 · Windows 本地推理（AMD RX 7900 XT / `gfx1100`）

本项目基于 [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)（[c5356df](https://github.com/nicejunjie/Strata-rdna3/commit/c5356df2b018e07b9f781d1c49bc72c9dac6182d)）开发，底层推理引擎来自 [Niko1221/Strata](https://github.com/Niko1221/Strata)。感谢两位作者与上游贡献者。

本项目专注于 **Windows 11 + AMD Radeon RX 7900 XT（20 GB，`gfx1100`）单卡** 本地部署 **Qwen4-35B-A3B** 系列原始 GGUF 模型，在**不修改原始权重、保留完整 `xhigh` 思考、无损 INT8 KV** 的前提下，围绕 RDNA3 零门铃显存驻留、WMMA 预填充、AVX-512 混合推理、DFlash2 块级投机解码与长对话多轮缓存完成了系统化优化。

> 详细技术报告、阶段性成果与后续演进路线见：[阶段性优化报告与未来展望（2026-12-20）](docs/optimization-report-20261220.md)。

---

## 核心优化测试成果

### 本机测试平台

| 项目 | 配置 |
|---|---|
| 显卡 | AMD Radeon RX 7900 XT · 20 GB · 单卡 · `gfx1100` |
| 处理器 | AMD Ryzen 7 9800X3D（8 核 AVX-512，96 MB 3D V-Cache） |
| 内存 | 32 GB（2 × 16 GB DDR5-6400） |
| 系统与驱动 | Windows 11 专业工作站版（26300）· AMD 驱动 32.0.32029.2010 |
| 构建环境 | HIP / ROCm 工具链 10.2.0 · CMake + Ninja · Release |

---

### 1. 128K 上下文实测吞吐

统一配置：**无损 INT8 KV**、`xhigh` 完整思考、单并发、独立重启服务、不复用提示缓存，启用 **DFlash2 (`--spec 8 --draft-conf 0.35`) + `--prefill 6144` + `--suffix-draft 3`**。括号内为相对 2026-12-16 初始基线的提升幅度。

| 模型 | 显存驻留 | 读取 PP (tok/s) | 自由文本 / 短题均速 (tok/s) | 代码生成 (tok/s) | 检索汇总 (tok/s) | 端到端耗时 (s) |
|---|---|---:|---:|---:|---:|---:|
| **`Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0`** | `10240` 全驻留零门铃 | **5,232** (+82.3%) | **301.7** (+69.1%) | **309.0** *(4K 代码)* | **357.2** | **27.56** (-43.9%) |
| **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0`** | `10240` 全驻留零门铃 | **5,061** (+62.4%) | **240.0** (+39.3%) | **254.5** | **423.7** | **28.62** (-37.4%) |
| **`Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-Q8_0`** | `7682` 槽混合驻留 | **4,708** (+156.3%) | **210.2** (+121.8%) | **173.5** | **272.1** | **30.90** (-60.4%) |
| **`ThinkingCap-Qwen4-35B-A3B-Q4_K_M-IQ4_NL`** | `6482` 槽混合驻留 | **4,861** | **190.0** *(`math20` 长思考)* | **200.4** *(4K 代码)* | **215.4** | — |
| **`Swift-Qwen4-35B-A3B-Q4_K_M-IQ4_NL`** | `6030` 槽混合驻留 | **4,288** | **181.4** *(80 短题均速)* | — | **207.3** | — |
| **`Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL`** | `6068` 槽混合驻留 | **4,441** (+211.7%) | **144.0** (+23.4%) | **154.9** | **219.5** | **34.15** (-64.7%) |

---

### 2. 256K 上下文实测吞吐

| 模型 | 显存驻留 | 读取 PP (tok/s) | 自由文本生成 (tok/s) | 首字延迟 TTFT (s) | 端到端耗时 (s) | 最低空闲显存 |
|---|---|---:|---:|---:|---:|---:|
| **`Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0`** | `10240` 全驻留零门铃 | **4,819** (+86.6%) | **239.0** (+42.7%) | **53.97** (-46.4%) | **57.17** (-45.7%) | 1,482 MiB |
| **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0`** | `10240` 全驻留零门铃 | **4,780** (+72.6%) | **238.2** (+49.6%) | **54.41** (-42.0%) | **57.63** (-41.6%) | 2,528 MiB |
| **`Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-Q8_0`** | `7696` 槽混合驻留 | **4,461** (+159.6%) | **195.7** (+129.6%) | **58.30** (-61.4%) | **62.22** (-61.1%) | 1,355 MiB |
| **`Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL`** | `6011` 槽混合驻留 | **4,144** (+205.4%) | **142.2** (+18.3%) | **62.75** (-67.2%) | **68.37** (-65.4%) | 1,378 MiB |

---

### 3. 512K 极限上下文实测（真·填满 ~511K tokens + 20 项大海捞针检索综合）

在 **32 GB 物理内存 + 20 GB 显存**单卡环境下，开启弹性流式 KV（**无损 INT8 KV**、DFlash2 `spec=8`、`xhigh` 思考），四款主力模型均跑通 **510,889 ~ 513,671 tokens** 满填实测，**全部 20/20 满分、0 `non-finite logits`**：

| 模型 | 显存驻留 | 512K 读取 PP (tok/s) | 512K 生成 TG (tok/s) | TTFT (s) | 检索综合 | 最低空闲显存 | 最低剩余物理内存 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0`** | `10240` **全驻留零门铃** | **4,423.3** | **300.2** | **115.76** | **20 / 20** | `1,218 MiB` | `6.43 GiB` |
| **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0`** | `10240` **全驻留零门铃** | **3,519.5** | **270.7** | **146.22** | **20 / 20** | `1,126 MiB` | `~5.8 GiB` |
| **`Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-Q8_0`** | `7,783` 槽混合驻留 | **4,084.8** | **243.6** | **125.34** | **20 / 20** | `987 MiB` | `2.82 GiB` |
| **`ThinkingCap-Qwen4-35B-A3B-Q4_K_M-IQ4_NL`** | `6,416` 槽混合驻留 | **3,900.7** | **205.8** | **131.24** | **20 / 20** | `1,064 MiB` | `0.52 GiB` |

> 说明：Qwen4 原生训练窗口为 256K，512K 属于超训练长度外推；实际处理复杂超长文档时推荐配合 `--rope-scaling yarn --rope-scale 2`。

---

### 4. 600 项客观质量门禁（六模型横向对齐）

每款模型统一测试 **128K 长文 20 项检索综合 + 80 项数学 / 逻辑 / 代码推演 / 中文理解 / 指令遵循**（`xhigh` 思考、无损 INT8 KV），全程 **`0` 崩溃、`0` `non-finite logits`**：

| 模型 | 128K 20 项检索综合 | 80 项数学/逻辑/代码/中文/指令 | 100 项严格总分 | 特点定位 |
|---|---:|---:|---:|---|
| **`Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0`** | **20 / 20** | **80 / 80** | **100 / 100** | 零门铃极速主力（128K–512K 综合最强） |
| **`ThinkingCap-Qwen4-35B-A3B-Q4_K_M-IQ4_NL`** | **20 / 20** | **80 / 80** | **100 / 100** | Q4 高精度主力（推理凝练、格式零失误） |
| `Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL` | **20 / 20** | 79 / 80 | **99 / 100** | 高精度 Q4 标杆 |
| `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-Q8_0` | **20 / 20** | 77 / 80 | **97 / 100** | Q4 速度折中档 |
| `Swift-Qwen4-35B-A3B-Q4_K_M-IQ4_NL` | **20 / 20** | 77 / 80 *(内容 79/80)* | **97 / 100** | 短题略快于 ThinkingCap，2 题带 Markdown 加粗 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0` | **20 / 20** | 76 / 80 | **96 / 100** | 显存余量最大，512K 稳妥零门铃 |
| **六模型合计** | **120 / 120 (100%)** | **469 / 480 (97.7%)** | **589 / 600 (98.2%)** | — |

---

### 5. 120K 多轮长对话尾缓存实测（`v20261220-stable`）

面向真实编程与长文档多轮交互场景，在 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0`（120K 上下文）上对比标准缓存与 **多轮尾缓存 v2**（`--prompt-cache-tail` + `STRATA_KEEP_RECENT_TAIL=1`，3 轮 × 15 场景 = 90 次配对实测）：

| 多轮编辑场景 | 标准缓存 TTFT (ms) | 尾缓存 v2 TTFT (ms) | 首字等待变化 | 命中复用 Token | 正确率 |
|---|---:|---:|---:|---|---:|
| `cold`（首次冷读 120K） | 24,184 | 24,197 | +0.05%（持平） | 0 → 0 | 3/3 |
| `tail_edit`（修改文末） | 2,794 | **1,551** | **−44.47%** | 110,592 → **116,736** | 3/3 |
| `restore`（撤销恢复） | 2,708 | **815** | **−69.90%** | 110,592 → **120,064** | 3/3 |
| `edit_again`（再次改尾） | 2,789 | **810** | **−70.96%** | 110,592 → **120,064** | 3/3 |
| `same_len`（等长改尾） | 2,790 | **801** | **−71.29%** | 110,592 → **120,064** | 3/3 |
| `early30`（30% 处大改） | 20,806 | 20,763 | −0.21%（零回退） | 18,432 → 18,432 | 3/3 |
| `early60`（60% 处中段大改） | 14,151 | **14,065** | **−0.61%（零回退）** | 53,760 → **53,760** | 3/3 |
| `append`（8 轮连续追问均值） | 3,568 | **1,124** | **−68.51%** | 106,752 → **118,528** | 24/24 |

> 90 次配对实测正确率 **100%（45/45 vs 45/45）**，全程 **0 次 `non-finite logits`**。

---

## 优化履历

### `v20261222-rdna3`（2026-12-22 · 上游精选合入：8 列 MMVQ 修复 + 虚拟槽零门铃保险）
- **合入 RDNA MMVQ 8 列 `unroll 1` 修复**（`nicejunjie/Strata-rdna3` `9c0811eeb`）：修复 8 列校验窗（直接对应 DFlash2 `spec=8`）编译器丢弃 `unroll 2` 导致的 2.5× 慢路径，输出 100% 比特级一致。实测 `Swift IQ3_S` 128K 读取 `5,169 → 5,232 t/s`、`math20` `251.1 → 258.3 t/s`（+2.9%）、`code4k` `306.0 → 309.0 t/s`；`ThinkingCap Q4_K_M` `math20` `170.0 → 190.0 t/s`（**+11.8%**）、`code4k` `186.1 → 200.4 t/s`（**+7.7%**）。
- **合入单卡缺 ≤64 专家虚拟槽保零门铃**（`nicejunjie/Strata-rdna3` `352ec7f29`）：单卡因桌面波动仅差 1–64 个专家塞不满时，用虚拟槽走 PCIe 读取缺失专家，整张图继续保持零门铃而不退回门铃图。
- **Web Hub 新增「一键自检推荐」按钮**（`model_probe.py`）：按 `512K → 256K → 128K → 64K` 自动安全探测本机实测上下文上限、驻留槽位与生成速度（带内存提交保护，全常驻 512K 约 19 秒秒停）。

### `v20261220-stable`（2026-12-20 ~ 2026-12-21 · 稳定性封板、512K 全系实测与 Q4_K_M 新模型验证）
- **根治 120K 长上下文 `non-finite logits`（`#879`）**：修复 K/V 切换时仅重抓短窗图导致长窗图丢失及 `ckpt=0` 缺少 prompt 尾部同步的问题；K/V 切换后 16 ms 内完成全部 16 张短+长图预抓，120K 长代码生成实测 0 次懒抓图、0 次 `non-finite logits`（读取 5,174 t/s、生成 290.6 t/s）。
- **修复长切短会话崩溃（`#35/#36`）**：在长上下文切回短上下文 trim 前安全停泊流式 KV，消除段错误。
- **多轮对话尾缓存升级至 `spread_recent_tail_victim_v2`**：采用归一化间隔淘汰与相邻尾锚点保护（`conv_cache.hpp`，59/59 单元测试通过），保留尾部改写与连续追问 **−44.5% ~ −71.3%** TTFT 提速的同时，彻底消除中段 60% 改写场景的缓存淘汰回归。
- **显存临界自适应驻留（`STRATA_AUTO_RESIDENCY=1`）**：当后台占用少量显存导致 10,240 全驻留受损时，自动将初始显存 KV 由 64K 收缩至 32K（最大窗口保持 256K）以保住零门铃路径（临界局实测提速 **+30.8% ~ +42.4%**），显存不足时自动安全回退。
- **全系列模型命名规范化与 512K / Q4_K_M 全面验收**：
  - 将历史简化目录 `GSQ` 规范为完整名称 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0` 并统一内部 pack 结构；
  - 新增验证 **`ThinkingCap-Qwen4-35B-A3B-Q4_K_M-IQ4_NL`（100/100 满分）** 与 **`Swift-Qwen4-35B-A3B-Q4_K_M-IQ4_NL`（97/100，内容 99/100）**；
  - 完成 **真·511K 满填实测**：`Swift IQ3_S`（300.2 t/s 零门铃）、`GSQ Q4_K_S`（243.6 t/s）、`ThinkingCap Q4_K_M`（205.8 t/s）均达成 **20/20** 满分。

### `v20261219-stable`（2026-12-17 ~ 2026-12-19 · 统一 RDNA3 + AVX-512 引擎与常驻控制台）
- **统一 RDNA3 + AVX-512 单一引擎**：
  - 单卡弹性 KV 预留 `fresh_n` 块（1280 MiB WDDM 裕量），达成 `128K / 256K / 512K` 全程零门铃（`zero-doorbell`）。
  - Windows HIP 自动启用 `--pcie-mode kernel` 与 `STRATA_PIN_BY_NEED=1`（非驻留专家 100% 按需锁页），消除 WDDM 双峰抖动。
  - **FP16 WMMA 融合预填充**扩展至全部 9 种 256-superblock 格式（`IQ2_XXS/XS/S`、`IQ3_XXS/S`、`IQ4_XS`、`Q4_K`、`Q5_K`、`Q6_K`），0 FP16 溢出。
  - 新增 RDNA3 Wave32 解码 Kernel（16-lane 双行 `IQ4_XS` down、`Q4_K` `s27_down`、`IQ2_XS` 融合 gate/up）与动态 `4 * CU` 网格。
  - 修复 Windows Ninja + clang 下 `ggml-cpu` 标量编译问题，启用 9800X3D AVX-512，CPU 算子提速 **6.8×–13.9×**。
- **DFlash2 块级投机解码 + `--prefill 6144` + `--suffix-draft 3`**：集成 `RadixArk/Qwen4-35B-A3B-Dflash2` 原位全词表头（比传统 MTP 省约 150 MiB 显存）。
- **CPU 零显存视觉识图**：`strata-vision.exe` + `mmproj-BF16` 依托 9800X3D AVX-512 单图编码 **190 ms**，0 专家显存占用。
- **常驻式统一网页控制台（Web Control Center）与原生托盘**：常驻 `http://127.0.0.1:18993/`，支持一键场景模板、网页端导入 GGUF、实时监控、INT8/Q4 KV 切换、自定义 API 别名及 `cc-switch` / Claude Code 思考强度自动识别。

### 初始基线（2026-12-16）
- 基于上游 Windows HIP 单卡版本建立本机基准测试集，原始记录归档于 [benchmarks/rx7900xt-20261216/final-speeds.csv](benchmarks/rx7900xt-20261216/final-speeds.csv)。

---

## 已验证模型与权重来源

| 模型完整名称 | 专家量化 | PLE 格式 | 7900 XT 驻留形态 | 推荐上下文 | 权重来源 |
|---|---|---|---|---|---|
| `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0` | `IQ3_S` | `Q8_0` | 10,240 全驻留零门铃 | **512K** | [ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0` | `IQ3_XXS` | `Q8_0` | 10,240 全驻留零门铃 | **512K** | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-Q8_0` | `Q4_K_S` | `Q8_0` | ~7,780 槽混合驻留 | **512K** | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| `ThinkingCap-Qwen4-35B-A3B-Q4_K_M-IQ4_NL` | `Q4_K / Q5_K / Q6_K / IQ4_XS` | `IQ4_NL` | ~6,170–6,420 槽混合驻留 | **256K–512K** | ThinkingCap Qwen4 Q4_K_M GGUF |
| `Swift-Qwen4-35B-A3B-Q4_K_M-IQ4_NL` | `Q4_K / Q5_K / Q6_K / IQ4_XS` | `IQ4_NL` | ~6,030 槽混合驻留 | **256K–512K** | Swift Qwen4 Q4_K_M GGUF |
| `Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL` | `UD-Q4_K_XL` | `IQ4_NL` | ~6,070 槽混合驻留 | **256K** | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| `Qwen4-35B-A3B-UD-IQ4_XS-IQ4_NL` | `UD-IQ4_XS` | `IQ4_NL` | ~7,690 槽混合驻留 | **256K–512K** | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| `Qwen4-35B-A3B-Dflash2`（草稿模型） | `Q8_0` `.pack` | — | 539 MB 显存，原位全词表头 | — | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| 视觉编码器 `mmproj-BF16` | `BF16` | — | CPU 零显存占用（190 ms/图） | — | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

---

## 构建与使用

本仓库仅提供源码与 Windows 本地部署脚本，不包含模型权重。

1. 按 [AMD HIP 构建说明](docs/AMD_HIP.md) 和 [RDNA3 构建说明](README.nicejunjie.md) 编译统一引擎 `strata.exe`（Windows Ninja + clang 请传 `-DCMAKE_SYSTEM_PROCESSOR=AMD64 -DSTRATA_PORTABLE=OFF` 启用 AVX/AVX-512）；如需视觉识图，使用 `tools/vision` 编译 CPU 版 `strata-vision.exe`。
2. 按 [Windows 本地部署说明](tools/hip/windows_local/README.md) 准备运行库与 `tools/hip/windows_local/` 控制台脚本；可选通过 `tools/dflash2_pack.py` 打包 `dflash2/qwen4-35b-a3b-dflash2.pack`。
3. 运行 `Strata.exe`（或 `python web_hub.py --open`）打开网页控制台 `http://127.0.0.1:18993/`，直接选择模型与场景模板启动（默认启用多轮尾缓存 v2 与显存临界自适应驻留）。
4. 外部客户端接入：OpenAI Base URL `http://127.0.0.1:18993/v1`，Anthropic Base URL `http://127.0.0.1:18993`。

[阶段性优化报告与未来展望](docs/optimization-report-20261220.md) · [上游中文说明](README.zh-CN.md) · [测试方法](tools/hip/quality-ab.md) · [许可证](LICENSE)
