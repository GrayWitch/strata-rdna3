# 独立审查请求：Windows HIP 候选引擎能否替换现有部署？

请先独立阅读证据并复算结果，再判断哪些改动可以默认开启、哪些只能保留为实验、哪些应该撤销。**本次只审查，不要直接改代码、替换部署、下载模型或启动压力测试。** 希望兼顾单卡实用速度、推理质量和可迁移性，不预设一定要采用某条优化路线。

## 1. 定位代码和证据

- 仓库：[GrayWitch/strata-rdna3](https://github.com/GrayWitch/strata-rdna3)。源代码差异：[8f5583147 → 6df670da3](https://github.com/GrayWitch/strata-rdna3/compare/8f5583147...6df670da3)。若在本机工作，Git 根目录是 `source/`，先读 `AGENTS.md`，用 `git diff 8f5583147 6df670da3 -- src include cmake CMakeLists.txt tools/hip`，不要把其他未提交的 UI 工作混入。
- **Git 差异起点不等于部署二进制的构建来源证明。** 本次 A 直接运行 D 盘部署的 `bin/strata.exe`，SHA-256 `9ca3d37e58bed84cca365c45e2b857eac3fbfba1fed565a2b6870bf45b5cec6b`。B 实测构建为 `b4f528f90f5b5b5ab6a94bbb586274785187bcb0290da80fea65c88f5b183e63`。当前源码已提交，不含编译产物和模型文件。
- [README](../README.md) 是对外摘要；[本次新旧部署直接对照 JSON](hip-deployment-comparison.json) 是唯一用于计算本次增幅的数据。`swift128`、`swift256`、`gsq120` 各有 6 条 `runs`，按启动顺序保留。`A/B` 表示版本，数字是输入种子。`pre_dedicated_bytes` 是启动前整卡专用显存占用快照，不是预算；`min_host_commit_free_mib` 是本地监控采样的系统提交余量，不是显存。
- [前一轮五项验证](hip-residency-validation.md)（[质量与插桩](hip-residency-validation.json)、[其他候选](hip-residency-candidates.json)）与[早期自动驻留测试](hip-auto-residency.md)用于解释机制和反例。它们比较的是**同一实验构建的不同开关**，不是原部署 A 对当前 B。旧版 README 的 xhigh 中位数也不是本次基线。

## 2. 希望重点质疑的结果

| 问题 | 已观察到的现象 | 请独立判断 |
|---|---|---|
| Swift 128K 的提升是否稳健？ | 生成均速 +8.11%，请求用时 −1.45%。三对生成分别为 137.72→180.09、172.56→169.38、173.67→173.75 tok/s。第一对 A 仅 10019 槽，后两对 A 都有 10240 槽。B 三轮全驻留，但前两次用 32K，第三次用 64K。 | 后台占用变化、不同草稿接受率和输出分歧能解释多少？若只看已全驻留的两对，结论会变吗？请不要删除第一轮，也不要把它外推成普遍收益。 |
| 接近 256K 的负载是否回退？ | 实际 261632 输入、256 输出。两边六次均全驻留，初始 KV 均 64K；生成均速 171.49→164.24 tok/s（−4.23%），请求用时 54.656→54.568 秒。第一对从 179.03 降至 156.60 tok/s，同时接受草稿从 127/240 变为 108/254。 | 短回复的速度波动是否值得关注？应如何隔离生成路径与输入读取时间？ |
| GSQ 的复用收益能否迁移？ | 首读约 23.8 秒，改尾首 token 2.737→1.502 秒，还原 2.651→0.760 秒。18 次答案均正确。 | 这不是一般多轮聊天；是否只在特定分块边界占优？对编辑靠前、连续追加、多分支和共享系统提示词，有没有反向损失或错误复用风险？ |
| 质量证据够不够？ | 当前直接对照只检验编号。早期 Swift 同构建 xhigh 定向 23 项 × 3，旧策略 68/69、新策略 69/69；关思考的 100 项严格判分受格式和截断干扰。 | 请区分语义错误、格式、截断和正常措辞变化。给出在成本可接受的前提下足以拦住明显退化的发布标准。Swift 两种输入长度均是第一对输出哈希不同、后两对相同；不能把 69/69 当成全模型无损。 |

## 3. 源码审查路线

1. **显存规划与失败回退**：[驻留预算](../include/strata/core/residency_budget.hpp)、[生成入口](../src/program/generate.cpp)（搜索 `STRATA_AUTO_RESIDENCY`、`restore_kv`、`keep_compact_kv`）、[边界测试](../src/core/residency_budget_test.cpp)。核查实际对齐、固定映射、写后余量、64 MiB 容差和失败重试，是否存在重复分配、未清理状态或手动参数被覆盖。检查 32K–64K 区间提前读取 RAM 的代价；本次 Swift 128K 的平均 KV 读取量由 875.23 增到 1230.67 MiB。
2. **缓存正确性**：[淘汰规则](../include/strata/program/conv_cache.hpp)、[主机测试](../src/program/conv_cache_test.cpp)，在生成入口跟踪 `tail_ckpt_len`、`checkpoint_at`、`recent_tail_victim`、`pp_tail_saved`。重点检查根节点、用户固定前缀、同长度不同内容的分支、图像边界、缓存满时的淘汰顺序，以及流式 KV 切回显存时的旧状态失效。区分这次的 6 个提示检查点与关闭的跨会话缓存槽 `--conversation-cache-slots 0`。
3. **草稿与专家调度**：[成本策略](../include/strata/spec/priced_prefix.hpp)、[测试](../src/spec/draft_policy_test.cpp)、[专家计数解析](../tools/hip/residency_counters.py)。本次未启用 `STRATA_DF2_COST`，也未改 `--adapt-decay`。前一轮人为压缩 Swift 显存预算时，请求均值只省 1.49% 和 0.25%。请评估是否值得维护，以及有没有把 GPU 等待、CPU 等 GPU、PCIe 计算时间重复计入的问题。
4. **兼容性和工程风险**：同次源码还包含[上游 KV 修复](upstream-hip-review.md)、[MMQ 选项](hip-mmq-audit.md)、[直接读取实验](gfx1100-mmq-direct-experiment.md)和 QSA 参数化试验。实测 B 为 Windows 单卡 HIP、Release、`gfx1100`、`q4_lite`，`STRATA_MMQ_TAB=OFF`、`STRATA_HIP_MMQ_ROLLED_DOT=OFF`，未指定 `STRATA_PFSEL_*`。不要把未开启的选项算作加速来源。未在 CUDA、SYCL、Metal 或 Vulkan 上验证这些改动。判断哪些变化应该拆分，哪些规则还依赖特定模型结构。

## 4. 数据核对和复测方案

RX 7900 XT 20 GB、9800X3D、32 GB RAM、Windows 驱动 32.0.32029.2010、HIP Clang 24。使用相同的已准备原生模型、DFlash2 和运行库。独立进程、单并发、每进程预热 1024+64；顺序 A518、B518、B519、A519、A520、B520。两组用相同的 262144 窗口、INT8 KV、自动专家缓存、2048 MiB 预留、预填充参数 6144、spec 8、置信度 0.35、suffix 3、关思考。未固定桌面显存占用，不能把三对样本当成稳定总体均值。

- [长文工具](../tools/hip/long_decode_probe.py)：Swift 两组分别为 `--tokens 131072 --gen 1024`、`--tokens 261632 --gen 256`。两边均 `--drafter dflash2`，只有 B 加 `--auto-residency`。实际输入 128K 不等于在 Hub 选择 128K 档；旧版该档可能直接要求 10240 槽。
- [前缀工具](../tools/hip/residency_prefix_probe.py)：GSQ 两边 `--tokens 122880`。A 用 `--no-auto-residency`；B 用 `--tail --keep-recent-tail`，工具默认开启自动驻留。三次请求原文→更正编号→原文。每次核对 `reused ≤ common`、`fresh + reused = 实际输入` 和 `correct`。`ttft_ms` 从发送分词结果到首个 token，不是 UI 延迟。
- 两种工具共同参数为 `--engine <exe> --deployment <部署根目录> --model-dir <原生模型目录> --seed <种子> --output <全新目录>`。读取、生成速度可由 `done` 的输入、输出 token 和各自耗时复算。请求耗时另取 `measure_elapsed_s`。先对每个版本的三轮求算术平均，再算 `(B / A − 1) × 100%`，不是逐对百分比的平均。比较配对 `input_sha256`，不要把整段输出哈希变化直接当成质量变化。
- **安全边界**：复测脚本本身没有系统提交余量保护。此前 UD-Q4_K_XL 部分测试曾接近系统提交上限，不能用它补跑或推断本轮收益。若提出后续实机测试，请先说明启动前检查、运行中止条件与回退方式。不改模型、驱动、页面文件或部署配置。

## 5. 请按这个格式回复

1. **对 README 的核算**：列出可复算、被夸大、需补证据的结论，附字段或代码位置。
2. **问题列表**：按严重程度排序，给出触发条件、文件/函数、影响、最小修复和验收方法。区分实测问题与静态推测。
3. **独立决策**：分别对自动驻留、末尾复用、草稿成本判断给出「默认开启 / 仅可选 / 暂缓 / 撤销」，并说明是否支持替换旧部署。不要将三项捆绑投票。
4. **下一步最多三项实验**：优先能证伪当前结论、能跨模型复用的方案，写清对照组、指标、停止条件和资源需求。若认为没有继续投入价值，也请说明理由。
