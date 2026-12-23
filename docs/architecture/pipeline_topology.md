# Pipeline 拓扑与运行模式

> 2026-12-13 增量核对统一入口、Face 和 ReID，其余历史批次见 [验收索引](../validation/README.md)。

## 1. 构图入口与模式（verified）

[TxtSnapshotLoader](../../src/config/TxtSnapshotLoader.cpp) → [PipelineOrchestrator](../../src/orchestrator/PipelineOrchestrator.cpp) → ExecutionPlan → [GstPipelineBuilder](../../src/pipeline/GstPipelineBuilder.cpp)。实际拓扑依赖快照、stage 分组、execution mode、CLI 与环境变量。

Builder 结构体中 `enable_yolo_stages=false`、`enable_annotated_rtsp=false` 是接口默认值；[main.cpp](../../main.cpp) 明确打开 YOLO stages，并在 `plan.annotated_media_config.enabled` 时打开标注输出。`kMultistreamBatch` 与 annotated_media 的组合在 main 中直接报错退出，不是所有能力可同时启用。

## 2. Time-mux / serial 主干（verified：源码连接；板端图 needs-confirmation）

```mermaid
flowchart LR
    SRC[每相机 rtspsrc] --> DP[codec depay / parser]
    DP --> CC[可选 colorimetry capssetter]
    CC --> DEC[配置选择的 decoder / 转换 / ingress caps]
    DEC --> MUX[aiboxtimemux / mux 后 queue]
    MUX --> T[每 stage 的 tee]
    T --> INF[q_inf / converter / QNN或SNPE / postprocess]
    T --> BYP[q_byp / 原视频]
    INF --> TXT[q_text / metadata]
    TXT --> MM[qtimetamux sync]
    BYP --> MM
    MM --> NEXT[下一 stage 或 terminal]
    NEXT --> O[overlay / tee_post]
    O --> EV[queue / appsink / 聚合与事件]
    O --> SPLIT[每相机标注输出分支]
```

`Build()` 按 time_mux_group 选择 stage；每个 stage 的推理与原视频 bypass 经 `qtimetamux` 配对。`q_inf/q_byp` 当前设非 leaky，不能从全局 latest 策略推断每个 queue 都丢旧帧。ROI 分类等细节依 stage 配置与 converter/postprocess 实现。

## 3. mux 与 demux（verified）

- timemux sink 是 request pad；每 sink 保存 latest buffer；scheduler 在线程中轮询就绪 slot。释放后重申请从 `[0,max_sinks)` 环形寻找空闲 slot，会复用已释放 ID，不会分配仍在使用的 slot。
- `fifo` 枚举虽已注册，源码链路仍保存/覆盖 latest_buffer，未实现独立 FIFO 路径，不能作为可用 FIFO 策略描述。
- demux sink 常驻，`src_%u` 是 request pads；每输出有 bounded queue 和 GstTask。插件默认 output-fps=10，但标注输出分支显式设置 0 以传递原 PTS；默认 queue-size=2。
- 实际 max-sinks/max-srcs 由 Builder 显式设置。属性声明与实例初始化默认值的差异见 [审核报告](REVIEW.md)。

## 4. 标注 RTSP 分支（verified）

`tee_post → q_demux → aiboxstreamdemux → 每相机 pre-encoder queue → encoder → parser → tee_webrtc → fakesink`；[AnnotatedRtspServer](../../src/media/AnnotatedRtspServer.cpp) 从已存在的编码输出构建 RTSP 发布支路。

Builder 可按 `AIBOX_WEBRTC_SPLITTER=camsplit` 使用 appsink/appsrc 拷贝式 splitter；公共启动脚本当前强制设置 `demux`。每相机 encoder/parser/payloader 由该相机 `input.encoding` 的 codec profile 选择，支持 H.264/H.265，不是固定 H.264。

正常标注路径每相机固定建立 encoder；诊断环境 `AIBOX_CAMSPLIT_FAKESINK` 等可改变/禁用输出，所以“配置 enabled=1”不等于每种环境均有可拉取视频。当前样例 bind 127.0.0.1:8555、mount `/cam/`、pre_queue_buffers=30；这些值不代表硬编码容量或外部 WebRTC/WHEP 已就绪。

## 5. 其它路径（verified：实现入口；运行结果 needs-confirmation）

- batch 路径由 `ShouldDispatchBatch` / `BuildBatchPipeline` 分派，包含 decode、qtibatch、推理、拆批、每相机 metamux，以及 BuildBatchCascadeStage 的后续级联，不走相同 time-mux 主干。
- `--record` 打开独立 mosaic compositor/encoder/matroskamux/filesink；不等同于每相机标注输出。录像关闭前需 EOS 收尾。
- 无标注模式仍有 FPS 等终端路径；可选 qtifaceinfer/诊断 taps 会进一步改变图。具体条件在 Builder 内，不能仅凭插件目录判定每次启用。

## 6. 统一 RTSP 当前拓扑

当前本地 12 路统一快照使用单类人体检测 `human_mot17` 并关闭 Light。PPE 配置通过 `then=light1121` 和 Light 开关选择是否串接 Light。支持跟踪的检测阶段在合帧后挂接逐路跟踪探针。人脸启用时，全图隐私推理在终端绘制前完成，识别分支读取同帧人体 ROI。启用 SigLIP2 且列有场景的相机才生成对应 Scene 任务。 [本地快照](system_overview.md#3-本地统一快照) · [跟踪与人脸时序](face_reid.md)

MOT17 推理支路使用 `aiboxmot17converter → qtimlqnn → qtimlpostprocess_roi`，GPU 在 DMA-BUF 中生成 RGB U16 张量，系统 QNN 以 `RAW` 提交。MOT17 每帧提供 `1/1` 元数据，经 `qtimetamux` 和原视频配对后进入跟踪。 [GPU 输入与合帧验收](../validation/2026-12-23-mot17-gpu-converter.md)

```mermaid
flowchart LR
    I["多路源帧"] --> M["TimeMux · latest"]
    M --> D["所选检测模型 → qtimetamux"]
    D --> P["跟踪探针"]
    P -->|"PPE 配置串接 Light"| L["Light → qtimetamux"]
    P -->|"单级检测"| E["末级原帧"]
    L --> E
    P -. "启用聚合" .-> T["TrackManager"]
    E -. "场景开启" .-> S["Scene 共享帧"]
    E --> F["可选 qtifaceinfer"]
    F <-->|"按名单选 ROI 和回传"| T
    F --> O["绘制和逐路输出"]
```

PPE 算法文件里的 `then=light1121` 生成两级全帧串联，每级经 `tee`、有界 `queue` 和同步 `qtimetamux` 合并该帧的检测结果。串联组在 `tee` 前最多排队两帧，队列满时丢最旧帧。分叉后的推理、旁路和 metadata 队列保留帧配对。串联或启用人脸模糊的组最多绘制 50 个 ROI，超出的检测会在绘制后恢复到帧元数据，供检测事件和规则继续使用。[PPE 算法配置](../../config_snapshots/unified_rtsp/algorithms/ppe.txt) · [GStreamer 构图器](../../src/pipeline/GstPipelineBuilder.cpp)

Linux 跟踪组默认在 `tee_post` 前用 `qtivoverlay` 合成框和编号。人脸打码先完成。[写入前检查](../../plugins/trackidoverlay/overlay_memory.hpp) 位于人脸推理之前，若有共享读者会复制帧。没有人脸推理时在标注入口检查。每个标注器有独立的三槽 DMA 池，复制已打码的 NV12 像素与最多 50 条可显示的 ROI。临时显示元数据用 `human-123` 和 `human T-123` 区分正式与暂定身份，使用原生无符号 32 位字段。超出范围时仅显示类别。Cairo 生成图层，GLES 同步合成，再把像素写回原帧，保留原时间戳及业务元数据。可用 `AIBOX_TRACK_OVERLAY=cpu` 选择 CPU 标注插件。非跟踪组沿用原始 `qtivoverlay`。

同时配置 `algorithm` 与 `scenes` 的 TXT 相机，由 CNN 进程在最后一级 `qtimetamux` 后、绘制前复制 NV12，经各自的共享内存 socket 交给同一个 Scene 进程。每路接收队列保留最新帧，Scene 轮询各路，按目标频率每秒取一帧，每次向同一个 Image Encoder 提交一帧并等待对应 PTS 的结果。各相机独立维护 ROI、文本向量和取帧状态。`cam-004` 的两个场景复用同一帧的图像向量。[Supervisor](../../tools/rtsp_supervisor.py) · [场景主程序](../../src/siglip_worker/SceneMain.cpp) · [相机分配](system_overview.md)

TimeMux 使用 `max_group_size=6` 切分 CNN 输入，SigLIP2 进程由 supervisor 根据启用了场景的相机生成。TimeMux 的 `canonical_raw` 组 caps 为 1920×1080 NV12、progressive。插件比较可归一化差异时去掉 framerate 和 colorimetry，输出 canonical caps 声明可变帧率 `0/1`。这些协商规则允许同组输入的帧率不同，保留其他 caps 检查。输出吞吐与每路标注播放仍需用实际连接测量。[TimeMux 实现](../../plugins/aiboxtimemux/gstaiboxtimemux.cpp)

PPE1123 的 GLES 配置由 `qtimlvconverter` 执行缩放和颜色转换。12 月 20 日的 DMA-BUF 直通和 Wrapper 都是特定构建上的实验，分别验证了独立转换与多路压力场景。两批多路试验均有失败并记录了回退。核对当前运行路径时查看对应二进制、插件和运行配置。 [直通记录](../validation/2026-12-20-ppe-direct.md) · [Wrapper 记录](../validation/2026-12-20-ppe-wrapper.md)

## 7. 历史快照与运行证据

四路 enabled、`batch=1`、`max_group_size=6` 与 `max_streams=16` 各自描述不同的运行参数。旧四路配置可在简化前的提交查阅，现行统一配置见上节。[历史 PPE 快照](https://github.com/kikiFrank/IoT_pipeline0918_main/blob/5e40fe10b2d3057f59f3b40e2403f7e6680cfee3/config_snapshots/ppe_4cam/pipeline_ppe_4cam.txt) · [历史单阶段 Andon 快照](https://github.com/kikiFrank/IoT_pipeline0918_main/blob/5e40fe10b2d3057f59f3b40e2403f7e6680cfee3/config_snapshots/1stage_andon_4cam/pipeline_1stage_andon_4cam.txt)

下一次正式验证需记录源码、快照与 include 文件、CLI/env、插件/模型身份，保存对应 runtime DOT/structure/plan、关键 caps、各相机进展与输入输出，再对照本图。单个 `--dump-plan-only` 只是计划，不能替代实际运行图；每次产物按 tests 功能任务目录保存，由 [validation](../validation/README.md) 索引。
