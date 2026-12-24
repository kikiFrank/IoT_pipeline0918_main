# 正式验证与板端验收索引

本目录记录明确版本与环境的测试矩阵和验收摘要。[工程知识库](../engineering-notes/README.md) 保留不同版本的历史结果。

## 2026-12-23 · 方案 C 正式切换

[12 路复测和 10 路正式服务时延](2026-12-23-plan-c-release.md)

## 2026-12-23 · 四类 YOLOX 直连和 SigLIP2 图像输入

[查看 165 板隔离测试](2026-12-23-yolox-direct-siglip.md)，包括 Light、PPE 的同帧精度与十路实流，以及 SigLIP2 的 RGB 行步幅、向量一致性和耗时。

## 2026-12-23 · 12 路混合分辨率与双 HTP 隔离测试

对比直接连接与容量 1 的非丢帧队列，记录单、双 HTP 分配下的吞吐、时序、张量共享和异步人脸队列。[四轮对照结果](2026-12-23-queue-12ch-htp.md)

## 2026-12-23 · 十路混合分辨率验收

单组容纳十种原始分辨率，双组标注总帧率 107.58 FPS。记录逐路时序、主动跳帧、DMA-BUF 配对和正式切换结果。[165 板验收报告](2026-12-23-mixed-rtsp.md)

## 2026-12-23 · 165 板 MOT17 GPU 转换器正式验收

私有 GPU converter 去掉 MOT17 的 CPU probe，保持系统 `qtimlqnn` 的 `RAW` 提交和 `burst`。修复逐帧 `1/1` 后，正式十路合计 106.85 FPS，板内 P95 时延 517.9 ms，最长标注 RTSP 帧间隔 140.0 ms。记录张量逐元素比对、合帧超时复现、隔离 A/B 和回退文件。 [正式部署与逐路结果](2026-12-23-mot17-gpu-converter.md)

## 2026-12-23 · 165 板正式 Pipeline 启用 QNN SDK burst

正式服务沿用系统 `qtimlqnn`，由应用通过 QNN SDK 启用 `burst`。两个 MOT17 人体检测组使用 HTP 0。十路 WSL 输入下，正式服务预热 22 秒并连续采样 100 秒，标注 RTSP 合计 85.45 FPS，单路 8.45–8.60 FPS。[部署与逐路结果](2026-12-23-qnn-sdk-burst.md) · [档位切换](../architecture/runtime_lifecycle.md#22-qnn-htp-sdk-性能档位)

## 2026-12-22 · 165 板 MOT17 人体检测器接入

使用 Har8 原版 W8A16，核对输入张量及 HTP 输出解码，并对第 10 路交叉片段做 PPE1123 和 MOT17 抽样对照。隔离验收后切换正式服务，整轮十路人工精度复核留待后续。[模型接入与正式切换](2026-12-22-mot17-detector.md)

## 2026-12-20 · 165 板十路 ReID 固定槽位

初版在十路固定回放中核对三名演员的固定号、人脸优先绑定和标注输出。后续交叉复核版本 `run-qrntn7tb` 完成一轮十路回放，22 项回归通过。计分基于同一批视频的已标注片段，双方同时持有对方槽位的交换和第二轮普通号增长尚未复测。 [初版联调记录](../../tests/face_reid/20261220_actor_slots/REPORT.md) · [循环回放与计分](../../tests/face_reid/20261220_actor_slots/LOOP.md)

## 2026-12-20 · 165 板 PPE DMA-BUF 实验

- **Direct 直通。** 独立 GLES 转换测试通过，七路重连压测仍发生 GPU 页错误。该批次回退到原三槽方案。 [直通实验与回退](2026-12-20-ppe-direct.md)
- **Wrapper 封装。** 独立 GLES 转换测试通过，多路运行验收失败。该批次恢复原服务程序并移除临时 systemd 配置。 [Wrapper 实验与回退](2026-12-20-ppe-wrapper.md)

## 2026-12-19 · 七路 WILDTRACK 与共享图库

正式服务七路标注流完成短时复核，采样窗口观察到闲置身份过期。跨镜拆号规则仅在短片上试算。 [同镜冲突、图库容量和实流对照](2026-12-19-reid.md)

## 2026-12-19 · 165 板恢复 PPE GLES

为 PPE 预处理引入独立 DMA 输入池，复核 GLES 转换、跟踪标注与七路输出。该报告保留初次复测和 GPU 标注上线后的追加记录。 [DMA 输入池与七路时序](2026-12-19-gles.md)

## 2026-12-18 · 165 板 GPU 与进程内存

记录 GPU 页错误与 DataManager 内存增长的分别排查，验证了 FastCV 切换批次的七路实流与当次资源观察窗口。 [故障定位、部署依赖和七路时序](2026-12-18-gpu-memory.md)

## 2026-12-17 · 165 板七路 WILDTRACK 跨镜 ReID

在七路 WILDTRACK 固定片段上按标注比较跨镜关联，记录正确同号、误配和同镜换号。正式服务的短时拉流与编号覆盖率另有记录。 [回放计分、误配案例与时序](2026-12-17-wildtrack.md)

## 2026-12-14 · 165 板单盒 Face 与人体 ReID

正式服务 `run-v0y0l9g3` 启用单盒本地模式，Face 和 Body 名单各含 12 路，抽样检查标注流、跨轨复用、本地样本和位置消息。此前隔离批次使用 4 路 Face、12 路 Body，关闭 SigLIP2。 [正式服务复测与隔离测试](../../tests/face_reid/20261214_single_box/REPORT.md)

## 2026-12-13 · 165 板 Face 与人体 ReID 隔离验收

[验收摘要、计数口径和证据位置](2026-12-13-face-reid.md) · 12 路 1080p Mock 与单路放大回放分开运行。已验证标注流抽样、轨迹与最佳人脸消息、会话关闭。身份准确率、云端业务闭环及生产部署不在本次验证范围内。

## 2026-11-30 SigLIP2 单 worker 验收

在 165 板端 `/mnt/workspace/1126/ai-box_stream_pipeline` 构建并使用现有 `scripts/start_all/start_rtsp.sh`、`scripts/start_all/stop_rtsp.sh` 验收。默认快照中 `max_group_size=4`，验收计划为三个四路 CNN TimeMux 组，`cam-004`、`cam-007`、`cam-008`、`cam-011` 共用一个 SigLIP2 Scene 进程和一个图像编码器。[统一启停](../architecture/runtime_lifecycle.md#2-统一-rtsp-启停)

| 验收范围 | 实测结果 |
|---|---|
| 12 路混跑 | `run-d9zwh863` 通过 60 秒验证，12 路 CNN 和 5 个 SigLIP2 场景均持续出结果。运行状态记录一个 CNN 和一个 Scene 进程，Scene 日志记录一次图像编码器初始化 |
| 图像与文本配对 | 将四路各自的固定帧分别输入旧版单相机 worker 和新版共享 worker，5 个场景输出的正、负分数完全一致 |
| 告警与截图 | `run-up_27qy1` 共核对四路 16 条真实告警。规则、`camera_id`、推理 `frame_id` 与数据库关联的截图和缩略图匹配，图片文件存在 |
| 单路断流 | `run-52pmbnp1` 用临时 RTSP 代理切断 `cam-004` 约 19 秒。分数停止后其余三路各有 17 次更新，最大间隔约 1.01 秒，supervisor 标记 `degraded`。重新放开代理后的 12 秒内 `cam-004` 未恢复出分 |
| 内存复测与停止 | `run-1e3fjmak` 通过 75 秒验证。验收后执行停止入口，确认本次进程已退出、8555 释放 |

内存对比使用就绪后第 30、45、60 秒的合计 PSS 中位数。每个采样点只统计 CNN 主进程和本次统一入口启动的 SigLIP2 Scene worker。

| 板端与批次 | SigLIP2 worker 数 | Pipeline 合计 PSS |
|---|---:|---:|
| 57 旧版 `run-h60yozkq` | 4 | 3.98 GiB |
| 165 新版 `run-1e3fjmak` | 1 | 2.25 GiB |

跨板实测相差 1.73 GiB，约为旧版样本的 43.5%。差值包含两台设备的运行环境差异。本轮业务验收覆盖本地告警和图片关联，云端上传和长时间内存走势待分别验证。

165 的运行日志位于项目 `output/unified_rtsp/run-*/`。固定帧对照在 165 的 `/mnt/workspace/1126/siglip_shared_Pt2fHa/fixed_njP4GU/compare.log`。工作站的 `11-30/find_reason/_/` 目录下保存了 57 的 `memory_samples.jsonl` 和 165 的 `165-siglip-memory-ab/165-pipeline-memory.jsonl`。

## 2026-11-26 · 165 板端统一 RTSP 启停

验收目录为 `/mnt/workspace/1126/ai-box_stream_pipeline`，使用 `bash scripts/start_all/start_rtsp.sh` 正常启动，就绪后连续观测，再显式执行 `bash scripts/start_all/stop_rtsp.sh`。[启停入口与就绪判据](../architecture/runtime_lifecycle.md#2-统一-rtsp-启停)

| 范围 | 当次证据 |
|---|---|
| 板端构建 | 1126 目录构建完成，日志为 `/mnt/workspace/1126/build-1126.log` |
| 首轮 `run-e4_gyx7n` | 复用已有 unit，专用 headless/Pixman Weston 冷启动后通过 `GFX_GATE_OK`。GDM 和实体 X11 会话继续运行。期间短暂发生 SSH/Ping 断连，SigLIP2 的 `cam-007` 打不开源 RTSP，该轮未达到统一就绪，断连原因未确认 |
| 重试 `run-iueunxoh` | Ready 后连续观察 60.9 秒。8 路 CNN 有帧进展，4 路 SigLIP2 的 5 个场景有分数进展。8 路标注 RTSP 均实拉验证为 H.264、1920×1080。GDM 的 PID 保持一致，实体 X11 会话处于活动状态 |
| 停止 | 本次 supervisor、一个 CNN 与四个 SigLIP2 Scene 进程退出，标注 RTSP 端口 8555 释放 |

板端记录位于 `/mnt/workspace/1126/`，包括 `start-1126.log`、`acceptance-1126-retry.log`、`stop-1126-retry.log`。重试各进程日志位于 pipeline 目录下的 `output/unified_rtsp/run-iueunxoh/`。本轮验证短时运行、可拉流和停止收尾。长时间资源上限、反复启停、推理精度与完整业务告警链需分别验收。

## 2026-11-26 · 165 板端微服务重启

修正 systemd 启动路径后，9 个微服务处于运行状态，`/health` 返回正常，12 路摄像头和 4 个 Zone 的 ID 与重启前一致。JetStream Projector consumer 可用，1126 Pipeline 的 `--check` 通过。NATS、MediaMTX、GDM 和专用 Weston 在操作期间保持运行，Pipeline 在本次微服务重启时处于停止状态。[持久化部署说明](../architecture/runtime_lifecycle.md#5-165-板端微服务持久化部署)

## 2026-11-25 · 165 板端统一 RTSP 与 PPE 上报

验收从 `/mnt/workspace/1125test_simplify/ai-box_stream_pipeline` 运行当时的统一启动入口。启动日志给出的 run 为 `output/unified_rtsp/run-a59wc6ar`。此次使用板端最简 TXT 快照入口，在全部就绪后观察超过 120 秒。运行和停止证据属于当次板端版本，现行命令见[运行生命周期](../architecture/runtime_lifecycle.md)。

| 范围 | 当次证据 |
|---|---|
| 推理链进展 | 8 路 CNN 产生逐帧事件，4 路 SigLIP2 产生分数。观测结束时 supervisor 状态为 `ready` |
| PPE 业务事件 | 四路共 49 条规则事件，逐条对应 `alarm.event`、SQLite 告警行和 MQTT 客户端日志 |
| 推理帧关联 | 另一个采样窗口有 23 条 PPE 事件，人员检测 ID、类别和框均匹配对应源帧 |
| 本地图片、远端图片 | 40 条关联为 `ready`，9 条为 `ready_near`。当次图片上传状态尚为 `pending`，MQTT 客户端日志记录与远端图片回执分别核验 |
| 停止 | 通过当时的统一停止入口，本次 supervisor 和五个工作进程退出，检查时已无到 RTSP 源服务器的连接 |

规则验收未计算逐人识别精度。本次文档核对使用已有日志摘要。各条告警和上传证据口径见 [微服务端到端盘点](../../../IoT_edge/aibox/arch_docs/Detection_to_MediaUpload_E2E_Completeness.md)。

## 任务资料与正式摘要

当次脚本、每轮日志、原始结果和报告放在 `tests/<功能>/<日期_任务>/`，遵循 [任务目录规范](../../tests/README.md)。正式验证记录在这里概括范围、指标和结论，使用相对链接指向对应任务证据，不复制脚本/日志/截图或模型 BIN。

命名建议：`YYYYMMDD-feature-board.md`。不同运行批次分别标记，失败与未执行项也须保留，不以最后一次成功掩盖失败轮次。

## 最小记录模板

```markdown
# 日期 / 功能 / 验收场景

- Status: needs-confirmation
- 场景/功能与判据：
- 板卡/SoC、系统、驱动、SDK、GStreamer、插件身份：
- Git commit 及工作区差异：
- 配置快照、include、CLI 与环境：
- 模型文件 hash、输入输出契约：
- 测试命令、时间窗与每轮批次：
- 任务报告与原始证据链接：

## 测试矩阵、结果与指标
逐项注明通过 / 失败 / 未执行，采样数量、单位、测点和统计口径。

## 未覆盖范围与已知限制
拓扑、相机、负载、精度、资源、协议及跨服务边界。

## 结论与后续项
只有证据覆盖的板端范围才标 board-verified。
```

配置的 max_streams、历史 16 路或 Host CTest 不构成当前 HTP/VPU 容量验收。仅 plan 导出、进程存活、READY、一次 ffprobe 或 outbox 文件存在，也不能各自替代连续视频、精度和跨服务业务链的验证。
