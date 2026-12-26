# 正式 systemd 配置同步与验收

每次正式版本验收都要把板端实际使用的服务单元和常驻覆盖文件同步回本地主工作区。源码、模型配置、运行开关要对应同一个验收版本。交接后应能从本项目目录重建该版本，无需访问其他 Git 工作树、临时实验目录或个人主目录。

## 165 板正式配置（含 GPU 稀疏光流）

本目录对应板端 `/etc/systemd/system/`。下表中六个编号文件均位于 `aibox-pipeline.service.d/`。2026-12-26 启用光流时沿用此前加载顺序，只更新 80 中的人脸处理开关。

| 文件 | 作用 |
|---|---|
| `aibox-pipeline.service` | 定义启动检查、工作目录、依赖、手动停机条件、重启策略和独立的 256 MiB 共享内存文件系统 |
| `aibox-weston.service` | 启动无头 Weston，提供 Wayland 运行目录和显示套接字 |
| `30-actor-slots.conf` | 保留既有人员特征库和预览选项，阶段 1～4 使用 60 清除相关变量 |
| `42-aiboxppetracker.conf` | 提供历史追踪插件路径，当前由 60 覆盖 |
| `50-qnn-sdk.conf` | 设置 QNN HTP Burst 模式。HTP 设备分配见各模型配置 |
| `60-ppe-light-privacy.conf` | 指定高通官方 ByteTrack 插件，清除身份显示、图库及预览节奏等遗留变量 |
| `70-phase4.conf` | 开启 SCRFD 共享输入与异步借用、GPU 渲染转发、人脸模糊缓冲区保留和快照共享。关闭高频复制统计与重复推理校验 |
| `80-face-atlas.conf` | 启用人体裁剪拼图、实测人脸位置的 GPU 稀疏光流补偿和 GPU 模糊。正式服务关闭逐帧坐标审计 |

原有 `aibox-pipeline.service.d/graphics.conf` 留作图形环境配置参考。该文件未出现在此次板端的 `DropInPaths` 中。部署上述基线时按清单选择文件，避免整目录通配复制。板端 `/run/systemd/system/aibox-pipeline.service.d/94-phase5-htp.conf` 只用于阶段 5 的模型配置挂载，未纳入本次同步。若检查时仍加载该文件，需注明当前运行的 HTP 分配受试验影响。

## 每次交付的核对步骤

1. 在获得授权的板端只读查询正式服务。分别记录主单元路径、实际加载的覆盖文件及是否需要重新加载。检查 `EnvironmentFile`、挂载路径和启动脚本，确认是否有未随源码交付的依赖。不要将密码、令牌或整份进程环境写入仓库。

   ```sh
   systemctl show aibox-pipeline.service aibox-weston.service \
     -p FragmentPath -p DropInPaths -p NeedDaemonReload -p ActiveState
   ```

2. 按验收版本区分正式配置和临时试验。将正式文件按相对路径同步到本地主工作区的 `scripts/systemd/`。若实验开关进入正式版，先将依赖改为可部署的正式路径，随对应源码核验后再纳入清单。新增、替换或停用覆盖文件时同步更新文档，记录旧文件的处理方式。

3. 分别在板端 `/etc/systemd/system/` 和本地 `scripts/systemd/` 运行以下命令，逐项比对摘要，保留原始换行。清单变化时一并更新命令。

   ```sh
   sha256sum aibox-pipeline.service aibox-weston.service \
     aibox-pipeline.service.d/30-actor-slots.conf \
     aibox-pipeline.service.d/42-aiboxppetracker.conf \
     aibox-pipeline.service.d/50-qnn-sdk.conf \
     aibox-pipeline.service.d/60-ppe-light-privacy.conf \
     aibox-pipeline.service.d/70-phase4.conf \
     aibox-pipeline.service.d/80-face-atlas.conf
   ```

4. 在批准的部署窗口内配套更新主程序、SigLIP2 场景程序、qtifaceinfer、faceblur、快照和服务文件。变更单元后执行 `systemctl daemon-reload`，在服务重新启动后检查实际生效值和加载的插件。仅复制文件不会更新已运行进程。回退时一并恢复对应版本的二进制、快照和单元文件。

5. 在验收记录中分别列出本地测试、板端构建和实流结果。检查官方 Tracker 两个库、SigLIP2 两个编码器和其他模型文件确实存在。部分运行资源受 Git 忽略规则影响，交付前需单独核对制品，不能仅凭 Git 状态判断完整性。

## 阶段 4 复核要点

阶段 4 使用两组共 12 路、`mixed_raw`、PPE HTP 1、Light HTP 0，保留 SCRFD 人脸模糊和三路 SigLIP2 场景。AdaFace、OSNet 和本地人脸裁剪均关闭。检查 `config_snapshots/unified_rtsp/` 下的相机地址和模型设置，以及服务最终的 `AIBOX_PPE_TRACKER_PLUGIN` 和 `AIBOX_QNN_HTP_SDK_MODE`。SCRFD 共享输入优先时，日志中 `memhandle=1` 与 `direct_input=0` 可以同时出现。

## 人脸拼图与光流复核要点

`80-face-atlas.conf` 需要配套部署 `runtime_plugins/libgstqtifaceinfer.so` 和 `build_unified/lib/libaibox_faceblur.so`。两者共享 `AiboxFacePrivacyV1` 动态元数据。仅关闭光流时保留拼图，将 `AIBOX_FLOW_MS=0`，再执行 `systemctl daemon-reload` 和 `systemctl restart aibox-pipeline`。切回全帧分支时同时关闭 `AIBOX_FACE_ATLAS` 和光流。

当前正式配置在 `config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt` 中将 `[tracking]` 的 `enabled` 设为 0。60 中的插件路径只供重新启用追踪时使用。验证时检查 CNN 进程未加载 objtracker 或 ByteTrack 库。每个实际送检样本使用全部有效 human 和 gesture 候选生成一张拼图，保留默认顶部 1/8 扩边。拼图模式下无候选时不提交 SCRFD，沿用已测人脸的原始时间戳和光流有效期。审计打开时可对照 `ATLAS_SKIP` 和 `ATDONE`，同机位同帧不能同时出现。额外整帧补检默认关闭。

正式配置为 `AIBOX_FLOW_MS=350`。异步 SCRFD 结果读取期限为 250 ms。模糊插件用相机、视频代次和来源帧号匹配亮度金字塔，按实测框的采样时间限制补偿期限。即使本帧没有新检测，仍可能延续有效的短时跟踪。切换相机、代次变化、时间断点或帧号回退时重建跟踪状态。光流仅修正渲染位置，不生成检测事件，不保留上游 DMA-BUF。GPU 运算及读回需同步完成，350 ms 是有效期上限。

启动后核对每路的 `FLOW_READY ttl_ms=350 levels=3`，以及每 500 个有效元数据帧的 `FLOW_STATS`。其中 `moved` 统计接受位移估计的输出框次，`rejected` 统计拒绝的候选次数，`no_source` 表示没有有效检测来源的帧数，耗时截至光流运算结束。计数不能代替实际漏遮复核。验收工具见 [GPU 稀疏光流实流回归](../../tests/face_flow/README.md)。

验收时核查两个 Worker 的 `SCRFD_ATLAS`、12 路 `PRIVACY_GPU` 的 `missing` 和实际 AI 码流。诊断可临时设置 `AIBOX_FACE_ATLAS_AUDIT=1`，用相机和帧号对照 `FACE_AUDIT` 的 det、mask、gesture 及 `ATLAS_SOURCE` 的来源帧与结果年龄。正式服务清除临时覆盖并关闭坐标日志。原始调试流不经过该模糊链路。
