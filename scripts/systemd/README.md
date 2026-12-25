# 正式 systemd 配置同步与验收

每次正式版本验收都要把板端实际使用的服务单元和常驻覆盖文件同步回本地主工作区。源码、模型配置、运行开关要对应同一个验收版本。交接后应能从本项目目录重建该版本，无需访问其他 Git 工作树、临时实验目录或个人主目录。

## 165 板阶段 1～4 正式配置

本目录对应板端 `/etc/systemd/system/`。下表中五个编号文件均位于 `aibox-pipeline.service.d/`。本次核对依据为板端持久化文件和阶段 4 验收记录。

| 文件 | 作用 |
|---|---|
| `aibox-pipeline.service` | 定义启动检查、工作目录、依赖、手动停机条件、重启策略和独立的 256 MiB 共享内存文件系统 |
| `aibox-weston.service` | 启动无头 Weston，提供 Wayland 运行目录和显示套接字 |
| `30-actor-slots.conf` | 保留既有人员特征库和预览选项，阶段 1～4 使用 60 清除相关变量 |
| `42-aiboxppetracker.conf` | 提供历史追踪插件路径，当前由 60 覆盖 |
| `50-qnn-sdk.conf` | 设置 QNN HTP Burst 模式。HTP 设备分配见各模型配置 |
| `60-ppe-light-privacy.conf` | 指定高通官方 ByteTrack 插件，清除身份显示、图库及预览节奏等遗留变量 |
| `70-phase4.conf` | 开启 SCRFD 共享输入与异步借用、GPU 渲染转发、人脸模糊缓冲区保留和快照共享。关闭高频复制统计与重复推理校验 |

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
     aibox-pipeline.service.d/70-phase4.conf
   ```

4. 在批准的部署窗口内配套更新主程序、SigLIP2 场景程序、qtifaceinfer、faceblur、快照和服务文件。变更单元后执行 `systemctl daemon-reload`，在服务重新启动后检查实际生效值和加载的插件。仅复制文件不会更新已运行进程。回退时一并恢复对应版本的二进制、快照和单元文件。

5. 在验收记录中分别列出本地测试、板端构建和实流结果。检查官方 Tracker 两个库、SigLIP2 两个编码器和其他模型文件确实存在。部分运行资源受 Git 忽略规则影响，交付前需单独核对制品，不能仅凭 Git 状态判断完整性。

## 阶段 4 复核要点

阶段 4 使用两组共 12 路、`mixed_raw`、PPE HTP 1、Light HTP 0，保留 SCRFD 人脸模糊和三路 SigLIP2 场景。AdaFace、OSNet 和本地人脸裁剪均关闭。检查 `config_snapshots/unified_rtsp/` 下的相机地址和模型设置，以及服务最终的 `AIBOX_PPE_TRACKER_PLUGIN` 和 `AIBOX_QNN_HTP_SDK_MODE`。SCRFD 共享输入优先时，日志中 `memhandle=1` 与 `direct_input=0` 可以同时出现。
