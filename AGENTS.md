# AI Box Stream Pipeline

本仓库维护 C++17/GStreamer 视频推理 Pipeline、自定义插件、配置快照及独立的 SigLIP2 告警图片向量 Worker。微服务、云端和前端由配套项目实现，联调时核对对应版本和消息契约。 [系统架构](docs/architecture/README.md)

## 项目结构与导航

| 路径 | 职责 |
|---|---|
| `main.cpp`、`CMakeLists.txt` | 主进程入口、主程序及 Worker 构建 |
| `src/`、`include/aibox/` | 配置、规划、构图、事件、媒体、控制和 Worker 实现 |
| `plugins/` | 自定义 GStreamer 插件、共享 FrameMeta ABI 和后处理 |
| `config_snapshots/`、`data/` | 流、算法、模型和 Worker 配置及模型资源 |
| `contracts/imsdk/1.0/` | Protobuf 消息契约 |
| `scripts/` | 板端构建、Pipeline 启停和专项测试入口 |
| `docs/`、`tests/` | 架构与工程经验、回归、任务和验收记录 |
| `output/` | 本地生成结果，需保留的证据按任务目录归档 |

按任务查找开发、运行和测试入口。 [文档索引](docs/README.md) · [开发导航](docs/development/README.md) · [测试索引](tests/README.md)

## 开发

- 按需复用全局 Skill，视觉开发用 qualcomm-cv-gstreamer-cpp，部署参考 qimsdk-deploy。缺失时查项目文档。
- 主动拆分复杂任务，子代理并行处理独立项。单文件单人写，主代理集成。
- 核对缓冲区生命周期、模型和消息契约。
- 接入新模型或改造预处理、后处理时，必须保留 Pipeline 已实现的零拷贝路径，禁止静默引入逐帧 CPU 像素或张量复制。验收时在板端核对 DMA-BUF 的共享身份、偏移、步幅、生命周期及推理端的实际提交方式，并用连续多帧和实流验证帧配对、输出帧率与时序。 [MOT17 零拷贝边界和验收](docs/validation/2026-12-23-mot17-gpu-converter.md)
- 核对当前源码、配置快照和板端生效版本。运行板端脚本前确认其对进程、图形环境和 VPU 的操作。板端容量以对应版本和配置的实测为准。 [运行生命周期](docs/architecture/runtime_lifecycle.md) · [验收索引](docs/validation/README.md)

## Spark 与 165 板 SSH

165 板优先使用有线网口 `end0`，当前地址为 `192.168.50.112`（2026-12-24 实测）。表中 `192.168.50.165` 是同一块板的无线地址（`wlp1s0`）。本机 SSH 已用无线地址记录该板主机密钥，有线连接使用下方的 `HostKeyAlias` 复用校验。

| 设备 | 地址 | 端口 | 用户名 | 密码与认证方式 |
| --- | --- | --- | --- | --- |
| Spark 主机（SigmaAI / SigmaForge） | `192.168.50.65` | `22` | `visteon` | Local authentication only |
| 165 板（Pipeline 编译和验收） | `192.168.50.165` | `22` | `ubuntu` | Local authentication only |

```powershell
ssh -p 22 visteon@192.168.50.65
ssh -p 22 -o HostKeyAlias=192.168.50.165 -o BatchMode=yes ubuntu@192.168.50.112
```

Use the local SSH configuration for password authentication.

Do not commit credentials or deploy this file to the board.

## 验收

1. 在本地 `ai-box_stream_pipeline/` 修改源代码、脚本和配置，保存完整的变更。发现板端配置有差异时，先取回本地比对，再从本地修改并同步。
2. 在当前任务授权范围内，由一人协调板端操作。按板端实际编译和运行依赖核对 `scp` 清单、目标工作目录和相对路径，仅同步本次验收所需的源码、构建文件、运行脚本、配置、插件、模型等文件。Markdown 文档（`*.md`）一律留在本地。165 板正式运行目录是 `/opt/aibox/pipeline`，测试优先使用独立工作目录。确认现行正式实例和回退版本。
3. SSH 登录 165 板，在本次同步的目录编译。统一 RTSP 构建入口为 `bash scripts/board_build_unified.sh`。涉及独立测试目标时按 [tests/README.md](tests/README.md) 运行对应的 CMake / CTest 命令。构建成功后核对实际将要运行的程序、插件和配置路径。
4. 每次启动板端运行验证前，先检查是否已有 Pipeline 实例。已有实例必须先停止。正式实例通过 `sudo systemctl stop aibox-pipeline.service` 停止，脚本实例用原工作目录、配置和对应的停止入口停止。确认 Pipeline 及其 Worker 已退出，测试所需端口与硬件资源已释放，再启动测试。 [运行生命周期](docs/architecture/runtime_lifecycle.md#2-统一-rtsp-启停)
5. 从本次板端工作目录运行 `bash scripts/start_all/start_rtsp.sh --check`，然后按任务启动测试。统一 RTSP 实流验收检查 `PIPELINE_READY`、目标相机持续出帧、标注流实际可拉取及本次需要的联调结果。
6. 验收通过后停止测试实例，将通过验收的程序、插件和配套配置直接切换为 `/opt/aibox/pipeline` 的正式版本，执行 `sudo systemctl start aibox-pipeline.service`。核对正式服务加载的产物和配置，并复核就绪状态、目标相机出帧及标注流。
7. 正式服务复核通过后，删除板端本次替换前的旧 Pipeline 备份，核对释放的空间。清理时按备份清单确认实际路径，限于已被替换且无运行引用的旧产物。若测试或正式服务复核失败，保留旧备份并恢复原有部署和服务状态。
8. 按 [测试索引](tests/README.md) 归档同步清单、构建日志、配置、运行证据及正式切换结果，分别记录编译、实流和联调的通过、失败或未执行项。

## 复盘
重要任务结束前自动复盘。按授权更新项目文档或 Skill，区分实证与推测。无新经验不建文件。

既往跟踪改动及已知限制见 [Face 与 ReID 手册](docs/engineering-notes/08_face_reid_runbook.md#5-bytetrack-历史改动)。
