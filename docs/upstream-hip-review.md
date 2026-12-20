# 单卡 HIP 上游合并与 NemoChonk 兼容性评估

**范围**：本机 Windows、RX 7900 XT 20 GB、Ryzen 7 9800X3D、32 GB RAM、HIP Clang 24。项目基于本地 `8f5583147` 和已有未提交工作。已拉取 `nicejunjie/Strata-rdna3` 的 `upstream/main` 到 `39f2e5d49`，选择性移植，不是全量合并。没有替换 D 盘部署、变更模型或打开新的默认加速项。[逐轮计时、哈希与复现参数](upstream-hip-results.json)

## 1. 单卡从长会话切回短会话

移植 `cdd3b97a0` 到 `src/program/generate.cpp`。流式 KV 切回显存前，先尝试保存旧会话，再丢弃已失效的现场与检查点。避免之后从已缩小的缓冲区读取旧会话。关闭缓存、预算不够、会话太短时，保存操作可能跳过，故本地日志只报告现场失效，不保证已保存。未用旧程序强制触发崩溃。

- MTP4、INT8 KV、128K 窗口。**为触发原问题**显式开启 2 个会话槽、2048 MiB 缓存；当前 Hub 原生启动默认是 0 槽。本次不是日用配置提速测试。
- Swift IQ3_S 和 GSQ IQ3_XXS 各三次独立启动，用 67,584 → 105 → 同一 67,584 个输入 ID，均成功完成，日志显示切换前保存、回访恢复 65,536 个 ID。只检查进程、复用与 8 个生成 ID，不评价答题能力。
- GSQ 3/3、Swift 2/3 回访输出一致。Swift 第三轮另做两次控制：把中间请求延长到 66,000，避免切回显存；或关闭会话缓存，回访从头读。两者均复现**同一组**变化。差异不需要这次切换或从缓存恢复才出现，具体数值原因未定位。不可据此宣称无损，或直接把 2 槽设为默认。

## 2. 读取阶段的矩阵运算

`8608ca0aa` 和 `39f2e5d49`：只在 `gfx1100`、指定模型几何、兼容 ggml 覆盖层都满足时，为 IQ3_S、IQ3_XXS、IQ4_XS、IQ4_NL、Q8_0 的目标循环禁用展开。`STRATA_HIP_MMQ_ROLLED_DOT=ON` 是 **CMake 构建选项**，默认 OFF。原始 ggml 文件、其他量化、指针表内核及 CUDA 不变。上游使用 Clang 22，本地是 24，不能直接套用其数字。

实测：128K 窗口，实际输入 **19,456 个合成 token**，生成 64 个；没有前缀命中，MTP4、INT8 KV、6144 预填充上限。每次独立启动，不同内容预热 1024+64，同题交错 AB / BA / AB。A、B 同含切换修复，只改矩阵开关。服务时间为引擎读取加生成，不计加载和预热。

| 模型 | A 读取 t/s（三轮） | B 读取 t/s（三轮） | A → B 均值 t/s | 服务均时 ms | 输出一致 |
|---|---|---|---:|---:|---:|
| Swift IQ3_S | 4122.99 / 4095.31 / 3964.95 | 4080.02 / 4020.08 / 3991.55 | 4061.08 → 4030.55 | 5119.43 → 5172.77 | 2/3 |
| GSQ IQ3_XXS | 4546.22 / 4459.62 / 4492.68 | 4570.35 / 4444.65 / 4453.70 | 4499.51 → 4489.57 | 4543.83 → 4553.93 | 3/3 |

两款均无稳定收益，**不启用、不部署**。Swift 的矩阵 A/B 第 3 轮从第 4 个输出 ID 开始分歧。这次输入与前述会话恢复对照不同，不把两者混作同一问题。只用短合成 ID 做筛查，不据此判断模型质量。重测条件：换编译器/驱动或确认实际热点有寄存器溢出。

初筛 IQ4_XS、IQ4_NL、Q8_0 的 12 组矩阵形状，A/B 每组各 3 次，结果逐字节相同，速度方向不一。没有以微基准推算整机收益。`c0f404abb` 的主要组合本分支已有 `STRATA_Q4F_EXT`，保留本地回退；`42b0d943b` 针对 9–16 行窗口，本分支捕获前拒绝超过 8 行。`8565bdd21` 的草稿头截断可用现有 `STRATA_DF2_HEAD_ROWS` 测试，未切换默认值，也未引入新词表环或多并发逻辑。

## 3. NemoChonk 不是 Qwen4 的同名替换程序

已核验 `Niko1221/Strata` 发布 `v0.2.35` 的 `strata-control-0.1.85-windows-x86_64.zip` 和 `strata-nemochonk-0.1.85-windows-x86_64-hip.tar.gz`。两份归档的 SHA-256 与发布元数据相同。核验引擎 manifest、gfx1100 配套文件、Control 入口和解释器。引擎 `--version` 自报 0.1.85，末尾写 CUDA；实际选包按已校验的 HIP manifest、BUILD 与 gfx1100 资源判断，而不是按版本字符串。

**可行路径**：独立 Control 子进程，自己的 Python、DLL 和工作目录。不要复用本分支 Qwen4 的 `serve`、草稿、参数和 tokenizer。Control 负责 Tekken 模板与分词，`strata-nemochonk.exe --serve` 读写 token 行协议，不应直接当 `llama-server`。独立 Control 参数解析已接受两种预览配置。以 `--engine mock --offline --parallel 1` 仅监听回环，测试了 Hub 当前的健康判据、无密钥访问聊天被拒（401）、带密钥列模型及聊天响应。**没有加载 NemoChonk，未做 Hub 真机切换，不向用户展示未验收的启动入口。**

本地缺少权重。优先候选为 `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` 的 `NemoChonk-Nano-95B-A7B-Compact.strata`（约 35.53 GiB），同级 `tokenizer/` 需要 `tekken.json`、`tokenizer.json`、`chat_template.jinja`、`generation_config.json`。Ultra 约 47.22 GiB。只评估官方 .strata 路径，不把普通 GGUF 当成同一套输入。

一次 Control 规划估算：按显存预算 19,652 MiB、可用 RAM 21.36 GiB、单槽、无图像/DMTP5、8K，Compact 预计 GPU 18.82 GiB、RAM 17.05 GiB；Ultra 约 9.38 GiB 专家数据需从 SSD 读取。预算随负载变化，不是吞吐、可启动或长上下文实测。

在 `source/` 下使用解压后的、已校验的官方包运行离线检查。省略 `--model` 只检查组件；传入则流式验证完整权重与分词文件，输出配置预览，不执行该配置，也不更改模型目录：

```powershell
python -B tools/hip/nemochonk_probe.py --control $ControlDir --engine $EngineDir --model $CompactPack --ctx 8192
```

真正接入前，需验证真实模型可加载、回答、停止、鉴权、切换失败恢复和显存回收。模板、工具调用、推理质量和真实长上下文须分开测。新版本需要重新核对 manifest 和 Control 契约，禁止仅修改版本号跳过校验。

## 4. 验收范围

- HIP 编译成功；最终启用滚动循环与指针表测试的构建，`hip_prefill_mmq_tab_test` 为 800 次比较、0 失败，分组顺序 12 次逐位相同。CMake 覆盖层测试通过。未构建 CUDA 或 SYCL。引擎对照计时之后只修正 KV 日志措辞，再次编译。算子通过不能代替整模型质量验证。
- `source/tools/hip` 下运行 `python -B -m unittest test_nemochonk_probe test_hub_auth test_hub_switch test_backend_driver test_windows_local_device`：60/60 通过。
- 另跑 `test_windows_local_profiles` 未通过。对干净的 `8f5583147` 和当前源码分别固定可用物理内存 8/22 GiB、可用提交 32 GiB，33 项测试中的失败（含子测试）分别都是 11/35 条，失败项逐一吻合。涉及旧的分引擎路径和 2048 预填充预期等，未改这些测试或对应默认策略。
- 本轮仅下载和校验官方引擎、Control，无 NemoChonk 权重。测试包、临时构建与合成输出清理后，保留校验脚本、精简结果与本记录。没有安装到 D 盘或提交远端。
