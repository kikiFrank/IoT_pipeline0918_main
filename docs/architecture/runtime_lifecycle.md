# 运行生命周期、进程与资源管理

> 2026-12-13 增量核对统一入口、Face 和 ReID，其余历史批次见 [验收索引](../validation/README.md)。

## 1. 主进程（verified）

[main.cpp](../../main.cpp) 完成参数/信号、文件描述符限制、GStreamer 初始化、快照加载、规划/导出、构图、运行模式与服务装配。`--dump-plan-only` 在构图前退出；`--build-only` 构图/导出后退出；实际运行由 run-seconds/run-forever 控制。

正常运行路径启动检测发布、帧缓存、抓拍服务和 Zone 配置订阅，确认 Pipeline PLAYING 后启动配置要求的 AnnotatedRtspServer。标注服务失败输出 `ANNOTATED_RTSP_DEGRADED` 并收尾退出 25。成功时依次输出 `ANNOTATED_RTSP_READY` 和 `PIPELINE_READY`，客户端拉流及业务依赖需单独检查。[抓拍 Zone](../engineering-notes/04_events_nats_media_andon.md#55-events-截图的-zone-热更新)

## 2. 统一 RTSP 启停

在 165 板运行验证前，先确认已有实例的管理方式。若由 `aibox-pipeline.service` 管理，使用 `sudo systemctl stop aibox-pipeline.service`。若由脚本启动，在该实例的工作目录使用匹配的配置和停止入口。待 Pipeline 及所属 Worker 退出、运行资源释放后启动测试。通过验收后切换到 `aibox-pipeline.service`，复核正式运行再清理旧备份。 [项目验收流程](../../AGENTS.md#验收) · [服务定义](../../scripts/systemd/aibox-pipeline.service)

在主工程根目录执行：

```bash
bash scripts/start_all/start_rtsp.sh --check
bash scripts/start_all/start_rtsp.sh --print-rules
bash scripts/start_all/start_rtsp.sh
bash scripts/start_all/stop_rtsp.sh
```

- `--check` 默认解析 `config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt` 和相对路径 `include`，并检查静态配置。`--print-rules` 从各场景的 `[rule]` 打印 SigLIP2 规则 TOML 片段。`--config` 可显式选择另一套 TXT 快照或兼容的 JSON。启停时使用同一配置，确保 `state_dir` 相同。
- 统一启动和独立 PPE／Light 启动共用 `_start_adreno_weston_forceon.sh`。该脚本仅在专用 `aibox-weston.service` 未运行时启动它。Weston 使用 headless/Pixman 和独立的 `/run/aibox-wayland/wayland-aibox` socket，GDM 继续负责实体桌面。环境脚本设置 Adreno EGL，图形检查校验服务、运行目录归属、五次 socket 连接、KGSL 权限和 Adreno ICD。
- Supervisor 预检模型及二进制路径、NATS TCP、标注 RTSP bind，以及运行中 Rule Engine 实际读取的 SigLIP2 TOML。PPE 配置由 Rule Engine 单独读取。Supervisor 为每次运行生成 config、`workers.json`、`policy.json`、`state.json`、独立 registry 和日志，记录在 `output/unified_rtsp/run-*`。
- 有共享帧的配置先启动 CNN，再启动一个 `aibox_siglip_scene`。本次运行的 `config/siglip2.json` 通过 `camera_configs` 引用各相机 JSON，场景进程日志为 `siglip2.log`。CNN 检查 PLAYING 和每相机 AGG 帧进展，Scene 检查文本编码就绪及各 `camera_id/scene` 的分数进展。独立 SigLIP2 场景脚本可继续使用单相机 JSON。
- 启动错误或工作进程退出触发本次 worker 清理。正常运行中，缺帧的 Scene 输入按路重试，supervisor 将停滞项写入 `state.json` 并把运行状态标记为 `degraded`。`bash scripts/start_all/start_rtsp.sh --verify-seconds 60` 在全体就绪后执行严格验收，发现停滞或重连即报失败，在验收结束时停止本次运行。上游 RTSP 自动恢复的实测范围见 [单 worker 验收](../validation/README.md#2026-11-30-siglip2-单-worker-验收)。
- 停止按 `current.json` 找本次 supervisor 和 worker，校验 PID、启动时刻、可执行路径与 boot ID，通过 pidfd 向匹配进程发送信号。先 TERM 后限时检查，工作进程需要强制退出时记录 `forced_pids` 并标记失败。状态文件保留停止证据。

源码：[启动入口](../../scripts/start_all/start_rtsp.sh) · [停止入口](../../scripts/start_all/stop_rtsp.sh) · [Supervisor](../../tools/rtsp_supervisor.py) · [Weston unit](../../scripts/systemd/aibox-weston.service) · [图形检查](../../scripts/aibox_graphics_gate.sh)

同步摄像头地址时，在 `config_snapshots/unified_rtsp/streams/` 按相机维护 `rtsp_url`。若使用 `setup_source_ip.sh` 更新微服务摄像头地址，统一部署应传入 `--skip-pipeline`，再单独更新上述相机文件。

### 2.1 人体跟踪与人脸运行条件

`--check` 做配置解析和校验。实际启动的 `preflight` 另校验资源、端口和人脸名单所需 BGR BIN 摘要。跟踪开启时，Supervisor 通过 CNN 环境传入开关、名单和帧率。人脸名单启用进程内 AdaFace，人体名单启用共享 OSNet Worker，未配置名单时跳过对应嵌入任务。[配置与日志](../engineering-notes/08_face_reid_runbook.md)

[main.cpp](../../main.cpp) 使用 `TrackingRun` 管理聚合器。正常停止时 `track_run.Stop()` 撤下活动实例，关闭各相机会话，发送线程处理待发项并尝试 Flush。突然断电、发布失败或进程被强杀时不保证收到 end 和 session_end。摄像头重置会切换会话，旧向量不跨会话复用。[消息语义](data_contracts.md#7-轨迹与最佳人脸)

### 2.2 QNN HTP SDK 性能档位

165 正式服务使用系统版 `qtimlqnn`。应用在 Pipeline 到达 `READY` 后、进入 `PLAYING` 前，通过 QNN SDK 为检测链路所用的 HTP 设备设置性能档位，同一设备只申请一次配置。Pipeline 退出时释放配置。[应用实现](../../src/pipeline/QnnHtpPerformance.cpp)

本地模板是 [50-qnn-sdk.conf](../../scripts/systemd/aibox-pipeline.service.d/50-qnn-sdk.conf)，板端实际读取 `/etc/systemd/system/aibox-pipeline.service.d/50-qnn-sdk.conf`。systemd 把该变量传给启动脚本和 Pipeline 进程。

```ini
[Service]
# 切回普通模式时，将下面的值改为 default。
Environment=AIBOX_QNN_HTP_SDK_MODE=burst
```

修改板端的 drop-in 后重载 systemd 并重启服务，切换期间标注流会短暂停顿。要同步以后部署的档位，也更新本地模板。

```bash
sudo systemctl daemon-reload
sudo systemctl restart aibox-pipeline.service
```

`burst` 生效时，在本轮 `output/unified_rtsp/run-*/cnn.log` 核对 `[QNN SDK HTP] mode=burst device=0 core=0 setPowerConfig rc=0`，再检查 `PIPELINE_READY` 和标注 RTSP 出帧。未配置变量或设为 `default` 时使用默认档。SDK 档位下发失败时记录 `burst unavailable, using default` 并继续使用默认档。[165 板十路验收](../validation/2026-12-23-qnn-sdk-burst.md)

## 3. 正常主进程收尾（verified）

控制 server 停止、移除主循环 watch/timer→标注 RTSP 服务 Stop→有录像时发送 EOS 并限时等待→batch teardown 准备→在 pads/probes 尚存时 SnapshotFrameCounters→设置 NULL 并最多等待 10 秒→停止图片/发布等服务并释放运行资源。

应以 main 的分支实现为准，错误提前退出路径不保证与正常路径完全一致。只有 `gst_element_get_state` 成功且 state==NULL 才打印 Pipeline reached NULL；超时/失败仅能报告不干净，不能据进程消失推断 VPU 已释放。

## 4. 现存场景脚本与告警图片 Worker

### 4.1 独立 CNN 启动链

备份提交 `5e40fe1` 中的旧组合启动先准备 Worker consumer，再启动 YOLO26 和 Worker。当前现场统一运行使用上文的启停入口。

独立 PPE 和 Light 的启动都调用 [公共运行脚本](../../scripts/webrtc_start_common.sh)。启动前检查现有 CNN、NATS、Weston、图形运行时和 VPU。发现已有 CNN 时提示先用其对应的停止入口。启动后使用本次子进程 PID，记录其启动时间，并等待本次日志出现 `PIPELINE_READY` 及所需的 AGG 行数。启动未达到就绪时，按进程身份发送 TERM 并限时等待。AGG 行数阈值仍按累计行数计算。

### 4.2 独立 CNN 与告警图片 Worker 的停止链

[PPE 停止入口](../../scripts/ppe_gesture/ppe_gesture_stop.sh) 和 [Light 停止入口](../../scripts/light/light_stop.sh) 各自读取对应运行目录的 PID 记录，校验启动时间、可执行文件和快照路径，再发 TERM，默认等待 30 秒。若超时报出该 PID 并返回失败。VPU 检查和恢复策略仍由独立启动前的检查处理。

[告警图片 Worker 停止入口](../../scripts/siglip/siglip_stop.sh) 校验 PID、启动时间、可执行文件与配置身份，TERM 后检查 `SIGLIP_SHUTDOWN_OK state=NULL`。

Worker 的 durable/本地提交/ACK 顺序见 [数据契约](data_contracts.md)；SIGLIP_READY 只代表 consumer/图就绪，SIGLIP_FIRST_INFERENCE_OK 才证明出现一次实际推理。

## 5. 165 板端微服务持久化部署

2026-11-26 修正了 Rule Engine、Data Manager 和 Rule Projector 的 systemd 启动路径。对应 unit 的 `99-persistent-runtime.conf` 位于 `/etc/systemd/system/<unit>.service.d/`，`ExecStart` 使用 `/usr/local/libexec/aibox/` 下的 `aibox-rule_engine`、`aibox-data_manager` 和 `aibox-rule-projector`。这些是 165 板端的实际部署路径。

Rule Engine 和 Rule Projector 使用 `/etc/aibox/rule_engine.runtime.toml`。当次部署含 5 个 SigLIP2 场景和 4 路 PPE 规则。微服务重启后可用服务健康检查、摄像头和 Zone 查询、JetStream Projector consumer 以及统一 Pipeline 预检验证依赖。[板端验收](../validation/README.md#2026-11-26--165-板端微服务重启)

## 6. 已有板端证据

2026-12-13 在独立工作目录和隔离端口验证了 12 路 Face 与人体 ReID，未替换正式服务。详见 [本轮记录](../validation/2026-12-13-face-reid.md)。

2026-11-30 使用同一部署目录验收新版。正常 12 路运行有一个 CNN 进程和一个 SigLIP2 Scene 进程，后者共用一个图像编码器。各相机持续出分、告警截图关联、断流隔离和内存记录见 [单 worker 验收](../validation/README.md#2026-11-30-siglip2-单-worker-验收)。

2026-11-26 在 `/mnt/workspace/1126/ai-box_stream_pipeline` 板端构建并执行统一启停。重试轮 Ready 后连续观察 60.9 秒，8 路 CNN 标注流可拉取，4 路 SigLIP2 的 5 个场景持续产出分数。停止后确认本次 supervisor 与 5 个工作进程退出、8555 释放。首轮断连、重试和微服务重启分别记录。[验收索引](../validation/README.md)
