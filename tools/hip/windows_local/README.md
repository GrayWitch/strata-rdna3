# Windows 本地部署示例

本目录是 Strata RDNA3 Windows 部署源码示例，**不是完整安装包**。请将本目录的 `.py` 文件（含 `manager_prefs.py`）复制到独立部署根目录，与 `bin`、`runtime` 和 `frontend` 同级。如果已有启动 `manager.py` 的 `Strata.exe`，无需复制 `.cmd`；否则日常只需 `启动-模型管理器.cmd`。不要在源码树内存放模型、密钥或运行数据。

## 依赖目录

请自行准备与当前 Strata 版本匹配的部署根目录及以下内容：

- `runtime/python`：包含 `python.exe`、Tk/Tcl 和带 `ImageTk` 的 Pillow。
- `runtime/rocm`、`bin`：HIP/ROCm 运行库与 Strata 执行文件；示例支持通用 `bin/strata.exe` 和 `bin/ud4/strata.exe` 引擎布局。
- `frontend`：服务端代码、GGUF 转换工具、分词器及 Qwen4 配套数据。
- `gguf-py`、模型文件和相应模型目录；导入脚本按双分片 Qwen4-35B-A3B 模型设计。

这些依赖不包含在本示例中。更新已有部署时，请一起复制 `core.py`、`model_profiles.py`、`hip_device.py`、`import_qwen4.py` 和全部 `manager*.py` 模块。已有标准导入目录和早期 GSQ 目录均可直接使用，不必重新制作权重包。

## 日常启动：一个管理器就够了

打开 `Strata.exe`（无启动器时打开 `启动-模型管理器.cmd`），在左侧模型库选模型，在右侧选上下文，点击「启动服务」。看到「已就绪」后即可打开聊天。要换模型或上下文，先停止服务。管理器只在服务就绪后记住这次选择，下次打开不会自行启动推理。删除 `state/manager-prefs.json` 可恢复初始选择，不会删除模型或校准数据。

MTP、思考强度和 GSQ / Swift 的可选快速预填充在「高级设置」里。专家传输是否使用加速路径仍由本机设置和已有校准记录决定，不会在管理器中自动跑分。下文专用脚本供手动对照，不是日常启动的前置步骤。

## 从原始 GGUF 导入

1. 打开管理器，点「导入 GGUF」，依次选择主分片和配套第二分片。也可以选明确与该模型配套的 n-gram 表。
2. 在左侧模型库选中导入的模型（「高级设置」可查看实际目录名），启动服务。右上角「运行日志」会显示设备、选中的配置及原因。旧的单模型启动脚本仍指向示例目录，改名后请用管理器。
3. 在 `logs/worker.log` 核对运行时标记。GSQ 和 Swift 都有 `gfx1100 IQ auto 16-lane down`；GSQ 还有 `gfx1100 IQ fused gate-up`，Swift 预填充可见 `gfx1100 IQ prefill tile 5`。长上下文触发快速 KV 读取时可见 `gfx1100 fast KV streaming`。配置命中并不代表每个请求都调用了所有内核。

在部署目录中也可以使用 PowerShell：

```powershell
# 常规分片名会自动寻找同名前缀的 00002；两个文件均改名时显式传入两条路径。
.\导入-Qwen4-GGUF.cmd 'G:\Models\main.gguf' 'G:\Models\table.gguf' --check
.\导入-Qwen4-GGUF.cmd 'G:\Models\main.gguf' 'G:\Models\table.gguf'
# 将示例目录名换成导入完成时显示的名称。仅检查配置，不启动服务、不读取 API 密钥。
.\runtime\python\python.exe -B -X utf8 .\core.py profile 'main-BF16'
```

默认保留指定的第二分片。`--original` 仍可用，但不再需要；不会因为机器上已安装 GSQ 就自动把 BF16 换成 Q8。要复现主 README 中两款 IQ3 的测试，请显式选择当时使用的配套 `Q8_0` 表。导入会另存主干、运行时权重包和 MTP 草稿，部分投影会做格式转换，不会重写原始 GGUF。结构检查不能证明两份权重相同，也不能代替核对分片来源。

## 可选：核对 Qwen4 的 1207 草稿层

通常直接使用 GGUF 内置的 MTP，**不必额外下载分片**。本机测试的 GSQ IQ3_XXS 和 Swift IQ3_S 的草稿运行包相同。按引擎的归一化约定换算后，7 个归一化张量和 2 个路由张量与官方 1207 完全一致。这个核对不适用于所有同名 GGUF，也不代表两种打包方法所得文件相同。

如需独立复现对照，从 `Qwen/Qwen4-35B-A3B` 的 ModelScope 提交 `3f89f3c485f3e34ba0a0f85c82df437190f9ab3d` 准备 `model-00031-of-00033.safetensors` 至 `model-00033-of-00033.safetensors` 三个完整分片（合计约 9.08 GiB）。以下命令从源码仓库根目录运行，要求 NumPy 和匹配的 `gguf-py`：

```powershell
python tools/hip/windows_local/make_mtp_1207.py --source D:\Models\Qwen4-1207 --out D:\Tests\mtp-1207 --gguf-py D:\Strata\gguf-py
python tools/hip/audit_mtp_runtime.py D:\Strata\models\GSQ\mtp-q4-from-gsq D:\Tests\mtp-1207
```

转换器校验三个分片的大小和 SHA-256，只输出到新目录，不改主模型和启动配置。只读取引擎所需的 MTP 张量（草稿层使用普通注意力，不读取 indexer）。对比工具可另加 `--left-vocab` 和 `--right-vocab` 指向实际使用的两份草稿词表。权重文件的哈希、张量布局、词表是否相同是三个不同的问题；文件名不能证明来源。

做对照时，仅在独立测试配置中把 `--mtp` 指向新目录，保持 `--mtp-draft-vocab`、`--mtp-q4 proj`、主模型、思考强度及其他参数不变。直接由 BF16 打包会跳过 GGUF 的一次量化。本机三轮测试中，不同任务的生成速度有升有降，思考和答案与内置版的哈希也不同，不作为默认升级。

## 配置如何选择

适用于本分支的 Windows HIP 部署入口，不改变其他启动器或裸 `strata.exe` 的默认行为。只对 HIP 报告单张 RX 7900 XT、总显存 19000–21504 MiB 的环境应用这四套实测参数。启动器核对主干、注意力布局、40 层专家类型和偏移、PLE 与 MTP 索引，不按名称猜测。

| 配置 ID | 匹配的专家布局示例 | PLE | 引擎 | 专家缓存请求值 |
|---|---|---|---|---:|
| `gsq` | GSQ IQ3_XXS | Q8_0 或 BF16 | `bin/strata.exe` | 10240 |
| `swift` | Swift IQ3_S | Q8_0 或 BF16 | `bin/strata.exe` | 9213 |
| `iq4` | UD-IQ4_XS | IQ4_NL | `bin/ud4/strata.exe` | 7000 |
| `xl` | UD-Q4_K_XL | IQ4_NL | `bin/ud4/strata.exe` | 4800 |

无法确认设备、结构不匹配或缺少 UD4 引擎时，使用通用引擎与 `auto` 缓存，不注入这些专属开关。缺失必要文件或通用引擎本身不支持的模型仍可能无法加载。缓存请求值不是实际驻留数；没有为其他 GPU 推算同样的性能。

## 可选：加快 GSQ / Swift 的长文读取

如果 `models` 下的文件夹名是 `GSQ` 或 `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0`，可直接双击 `启动-GSQ-256K-快速预填充.cmd` 或 `启动-Swift-256K-快速预填充.cmd`。这两个入口只监听 `127.0.0.1`，使用 256K、MTP 4 和 xhigh。一次只开一个服务。其他目录名请用下面的管理器方式。

默认预填充上限仍为 2048。要试用 4096，请在含新版启动脚本的部署目录打开 PowerShell，运行以下命令，并在管理器中选 **128K 或 256K、MTP 4**。把 `GSQ` 换成实际模型目录名。`profile` 只检查配置，不启动服务；最后一行会打开管理器。

```powershell
$env:STRATA_LOCAL_IQ3_PREFILL_4096 = '1'
.\runtime\python\python.exe -B -X utf8 .\core.py profile 'GSQ' 262144 4
.\启动-模型管理器.cmd
```

只有上表的 `gsq` 和 `swift` 硬件及模型配置、`Q8_0` PLE、指定的上下文上限和 MTP 4 同时满足时才启用。实际分块由引擎按输入长度决定。短输入可能不受影响。该选项不改模型、思考预算或 KV 精度，使用独立的 `cache-pf4096` 和 `pins-pf4096`，原缓存和固定前缀不会带入。它可能增加内存压力，也可能改变生成结果。要恢复原设置，先退出管理器，在该窗口运行 `Remove-Item Env:STRATA_LOCAL_IQ3_PREFILL_4096 -ErrorAction SilentlyContinue` 后重开管理器。

2026-12-15，Windows HIP、RX 7900 XT 20 GB、9800X3D、32 GB RAM。两组均为 262144 上限、内置 MTP 4、关闭后缀草稿、INT8 KV、xhigh、温度 0，无前缀命中。每组独立启动三轮，取算术平均。下表为当日长文对照，**不是输出生成速度**；128K 指实际输入，不是把启动上限改为 128K 的另一次测量。

| 模型 | 实际输入 token | 预填充 tok/s：2048 → 4096 | 首 token 等待秒数：2048 → 4096 |
|---|---:|---:|---:|
| GSQ | 131072 | 3041.60 → 3763.39 | 43.18 → 34.91 |
| Swift | 131072 | 2826.11 → 3623.40 | 46.47 → 36.26 |
| GSQ | 259475 | 2784.13 → 3485.60 | 93.35 → 74.59 |
| Swift | 259475 | 2582.63 → 3355.46 | 100.62 → 77.48 |

长文 4096 组的 12 次请求均找回 3 个目标，但最终答案都与 2048 组有文字差异。另测 5216–5679 token 的带干扰资料的糖果、算术、程序推演和排班题，两个模型在两种上限下各答对 12/12，日志显示主段从 3 块变为 2 块。这组小样本不能证明长文推理或所有任务无损。

## 可选：加快 UD-Q4_K_XL 读取长文

在单张 RX 7900 XT 上，若导入目录为 `Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL`，双击 `启动-Q4_K_XL-256K-快速预填充.cmd`。它只监听 `127.0.0.1`，使用 256K、MTP 4、xhigh。不要同时开启其他服务。退出后用原来的启动脚本即可恢复常规模式。

如果更改过目录名，可在部署目录的 PowerShell 中执行 `$env:STRATA_LOCAL_XL_PREFILL_8192 = '1'`，再从该窗口运行 `.\启动-模型管理器.cmd`，选择 256K 和 MTP 4。仅对已验证的 `xl` 配置、`IQ4_NL` PLE、262144 上限和 MTP 4 启用。快速入口使用独立的 `cache-pf8192` 和 `pins-pf8192`，不需要重新导入 GGUF。关闭该窗口后从普通入口启动，不会沿用此开关。

2026-12-16，Windows HIP、RX 7900 XT 20 GB、9800X3D、32 GB RAM。三轮实读 259475 token，分块上限 2048 → 8192，首 token 从 190.42 秒降至 82.95 秒，整题从 192.79 秒降至 86.68 秒。代价是长文后 262 个 token 的生成从 109.59 降至 69.36 tok/s。普通三题生成基本持平。建议读长文、短回答时用快速入口，长篇生成仍用常规入口。实测 24 对请求的思考和答案哈希一致，但不能保证其他输入都相同。

### XL 256K：快速预填充 + 专家加速

双击 `启动-Q4_K_XL-256K-快速预填充-专家加速.cmd`。沿用上面的模型目录、设备和参数限制，同时启用 `STRATA_LOCAL_XL_PREFILL_8192=1` 和 `STRATA_LOCAL_XL_PCIE_KERNEL=1`。如果用管理器，需要在同一个 PowerShell 窗口设置这两个环境变量再启动。第二个开关单独使用无效。检查 `logs/worker.log` 的启动命令应同时包含 `--prefill 8192` 和 `--pcie-mode kernel`。该入口用 `cache-pf8192-kernel` 和 `pins-pf8192-kernel`，不改 GGUF，无需重新导入。退出后可直接改用原入口。

同日重新交错测三轮，两边均为 8192。实读 259475 token 后，生成 262 token 从 69.22 提至 110.36 tok/s；首 token 约 83 秒，整题 86.66 → 85.28 秒。普通三题 157.20 → 160.26 tok/s。24 对输入、思考、答案哈希及输出长度一致。未测接近 256K 后持续长篇生成。两种 8192 入口对 Windows 可提交内存要求都较高，若不稳定请用常规 2048 入口。

### 专家传输自动选路

从源码部署时，把 `pcie_policy.py` 与 `core.py` 放在部署根目录；另将源码 `tools/hip` 中的 `win_pcie_tune.py`、`win_iq_long.py` 和 `win_swift_ab.py` 复制到部署目录的 `tools/hip`。只使用现有记录不需要这三个校准脚本。

**日常使用可以沿用原入口。** 部署者可在 `state/auto-pcie.txt` 写一行 ASCII 设置，让原模型管理器和所有调用 `core.py serve` 的脚本读取本机校准记录，无须新增快捷方式。未设置或内容无效时，普通入口与原版一致。可选值：

- `on`：只查询当前配置的专家传输记录，保持脚本指定的预填充分块。
- `prefer-8192`：先尝试已验证的 XL 256K、MTP 4、`xhigh` 快速组合。只有 8192 配置有匹配的 `kernel` 胜出记录，且启动时可用物理内存至少 22 GiB、可用提交额度至少 29.5 GiB，才同时采用 8192 和 `kernel`。否则按原分块查记录，不会只开 8192。内存门槛按本机长测余量设置，只是启动前检查，不保证运行期间的内存供应。GSQ、Swift 沿用各脚本原来的分块设置。

在部署根目录，可以用 `Set-Content .\state\auto-pcie.txt prefer-8192 -Encoding ascii` 启用，写入 `off` 恢复原行为。显式的自动选路或手动专家加速开关优先；显式指定 XL 分块时不会替换该分块。校准工具不读取此偏好。`core.py profile` 可预览启动配置，实际选择以启动日志为准。以下两个专用入口仍可用，显式选择优先于上述文件。

在部署根目录双击 `启动-自动专家选路.cmd`，或从 PowerShell 运行它打开管理器。此入口只根据当前模型配置选择专家传输路径，不改模型；它不会启用快速预填充或手动 kernel。通过同一 PowerShell 窗口启动时，会继承你已设置的快速预填充开关。没有匹配的校准记录、记录校验失败或上下文不匹配时保留默认路径，不会暗中测试，也不会按模型大小猜测。支持 64K、128K 和 256K 上下文；选择结果只适用于校准时匹配的模型配置和设备。

要同时使用已验证的快速预填充规则，请改双击 `启动-快速预填充-自动专家选路.cmd`。例如本次 XL 选 256K、MTP 4、`xhigh`，对应 8192 分块。此入口会同时请求已有的两条快速预填充规则，但各自仍须通过原有模型结构、上下文和 MTP 检查；未命中任何规则时保持 2048。专家选路只查询最终分块对应的校准记录，不跨分块套用。

以下命令在部署根目录的 PowerShell 中执行，先关闭服务，且校准前不要开启自动选路或手动 kernel：

```powershell
.\runtime\python\python.exe -B -X utf8 .\tools\hip\win_pcie_tune.py --deploy . --model-key '目录名' --ctx 262144
# 只查看计划、不启动服务时省略 --run；确认后才添加 --run 实际校准。
.\runtime\python\python.exe -B -X utf8 .\tools\hip\win_pcie_tune.py --deploy . --model-key '目录名' --ctx 262144 --run
```

`--model-key` 是 `models` 下的实际目录名；`--ctx` 支持 `65536`、`131072` 或 `262144`。实际校准按 AB、BA、AB 顺序运行三轮，每轮分别比较默认 `auto` 与 `kernel`，使用独立服务和临时缓存。每次先热身，再做短文检索和接近上限的长文检索。要求同轮输入、回答、思考摘要和 token 数一致，长文三条事实全部命中，且未复用提示缓存。只有长生成平均提升至少 3%、长生成至少两轮更快、短生成不低于 -2%，且长短预填充均不低于 -5% 时才记录采用 kernel；否则保留默认。指纹和上下文都匹配的记录才会生效，异常或失败会回退到默认路径，校准数据按配置隔离。校准会实际运行模型并占用 GPU、内存和时间；注意显存、系统内存及 Windows 可提交内存余量，避免与其他负载并行。

当前支持已识别的单张 RX 7900 XT，校准使用 MTP 4、`xhigh`。校准某个快速预填充配置时，需要在**校准前**启用对应的快速预填充开关，例如 XL 256K 的 `$env:STRATA_LOCAL_XL_PREFILL_8192='1'`。常规 2048 配置不共用该记录。重新校准会先撤销该配置的旧记录。`state/pcie-tuning` 只存配置指纹和脱敏结果，`logs` 下的测试目录含本机配置路径和日志，不要直接公开。更换驱动或系统后建议重测。

已校准的 XL 配置在 8192 快速预填充下，可在部署根 PowerShell 中这样启动：

```powershell
$env:STRATA_LOCAL_AUTO_PCIE='1'; .\启动-Q4_K_XL-256K-快速预填充.cmd
```

这会让快速预填充入口使用匹配的自动选路记录。可在同一环境下用 `core.py profile` 检查 `pcie_mode`，或在 `logs/worker.log` 中确认实际引擎命令是否包含 `--pcie-mode kernel`。开关只选择传输路径，不改变 GGUF、KV 精度或日常服务的思考预算。

## 本地配置

首次启动服务前，请在部署根目录自行创建 UTF-8 编码的 `api_key.txt`，写入一行本地 API 密钥。不要把密钥提交到源码仓库。`core.py` 会在未设置 `STRATA_HOST` 时仅监听 `127.0.0.1:18993`；如需局域网访问，应由用户自行评估并配置网络访问控制。

运行时会在部署根目录创建或使用 `models`、`logs`、`state`、`cache`、`pins` 等目录。

请根据本机 GPU、驱动、模型和上下文需求自行安装/配置两种 Strata 引擎（标准 `strata.exe` 与 UD4 `strata.exe`）及 Python、HIP/ROCm 环境。此示例不携带运行环境、模型、鉴权文件或用户数据。
