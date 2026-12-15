# Windows 本地部署示例

本目录是 Strata RDNA3 Windows 部署源码示例，**不是完整安装包**。请将本目录的 `.py` 和 `.cmd` 文件复制到独立部署根目录，与 `bin`、`runtime` 和 `frontend` 同级。不要在源码树内存放模型、密钥或运行数据。

## 依赖目录

请自行准备与当前 Strata 版本匹配的部署根目录及以下内容：

- `runtime/python`：包含 `python.exe` 及所需 Python 包。
- `runtime/rocm`、`bin`：HIP/ROCm 运行库与 Strata 执行文件；示例支持通用 `bin/strata.exe` 和 `bin/ud4/strata.exe` 引擎布局。
- `frontend`：服务端代码、GGUF 转换工具、分词器及 Qwen4 配套数据。
- `gguf-py`、模型文件和相应模型目录；导入脚本按双分片 Qwen4-35B-A3B 模型设计。

这些依赖不包含在本示例中。请按实际模型和引擎版本准备完整文件，并将模型放在部署根目录的 `models` 下。启动 CMD 保留了示例模型名称和上下文参数；按本地模型目录选择合适的启动项及参数。

## 本地配置

首次运行前，请在部署根目录自行创建 UTF-8 编码的 `api_key.txt`，写入一行本地 API 密钥。不要把密钥提交到源码仓库。`core.py` 会在未设置 `STRATA_HOST` 时仅监听 `127.0.0.1:18993`；如需局域网访问，应由用户自行评估并配置网络访问控制。

`导入-Qwen4-GGUF.cmd` 用于离线导入模型；启动脚本按各文件名对应的模型配置启动服务。运行时会在部署根目录创建或使用 `models`、`logs`、`state`、`cache`、`pins` 等目录。

请根据本机 GPU、驱动、模型和上下文需求自行安装/配置两种 Strata 引擎（标准 `strata.exe` 与 UD4 `strata.exe`）及 Python、HIP/ROCm 环境。此示例不携带运行环境、模型、鉴权文件或用户数据。
