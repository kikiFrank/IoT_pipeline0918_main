# 系统总览与微服务集成边界

> 源码核对日期 2026-11-30。基准为主工作区当前源码和配置。板端证据见 [验收索引](../validation/README.md)。

## 1. 可执行程序

| 程序 | 入口 | 职责 |
|---|---|---|
| `aibox_stream_pipeline_demo` | [main.cpp](../../main.cpp) | 将 TXT 快照编译为 ExecutionPlan 并构建 GStreamer 图。处理 CNN 推理、检测帧、标注 RTSP 和截图 |
| `aibox_siglip_scene` | [SceneMain.cpp](../../src/siglip_worker/SceneMain.cpp) | 接收多路本机共享帧或 RTSP。启动时编码各路候选词，随后共用一个图像编码器，按相机和场景发布分数 |
| `aibox_siglip_worker` | [Worker main.cpp](../../src/siglip_worker/main.cpp) | 运行独立的告警图片向量任务。消费 `alarm_ready`，读取告警与图片，生成本地 embedding outbox |

三个目标均由根 CMake 构建。默认统一 RTSP 配置启动一个 CNN 主进程和一个 SigLIP2 Scene 进程。CNN 负责 12 路解码与 PPE、Light 推理，Scene 进程为其中四路共用一个图像编码器。告警图片 Worker 有独立入口。[CMakeLists.txt](../../CMakeLists.txt) · [统一进程定义](../../tools/rtsp_supervisor.py)

## 2. 数据流

```mermaid
flowchart LR
    CFG["统一配置"] --> SUP["RTSP Supervisor"]
    SUP -->|"生成 TXT 快照"| CNN["CNN · PPE / Light"]
    SUP -->|"一份场景清单，引用各相机 JSON"| S["SigLIP2 Scene · 1 进程 / 1 图像编码器"]
    RTSP["RTSP 源"] --> CNN
    CNN -->|"4 路 Light 后的 NV12，各路独立共享内存 socket"| S
    CNN -->|"detection.frame · Protobuf"| RE["Rule Engine"]
    S -->|"scene.siglip2.score · JSON"| RE
    CNN --> ANN["标注 RTSP"]
    RE -->|"rule.*"| RP["Rule Projector"]
    RP -->|"alarm.event"| DM["data_manager"]
    DM -->|"抓图请求"| CACHE["CNN / SigLIP2 帧缓存和 JPEG"]
    CACHE -->|"media_ready"| DM
    DM -->|"alarm_ready"| UP["Media Upload"]
    DM -->|"alarm_ready"| W["独立 SigLIP2 Worker"]
    W --> OUT["本地 embedding outbox"]
```

CNN 发布模型检测，整帧 PPE 由 Rule Engine 独立按相机和运行分组评估；业务告警由 Rule Projector 生成。C++ 的帧缓存和 JPEG 事件提供媒体材料，data_manager 负责告警与媒体关联。SigLIP2 Scene 输出每个场景的正负分数，告警阈值、连续样本数、恢复和冷却由 Rust 场景规则计算。告警图片 Worker 的本地向量供其独立流程使用。[数据契约](data_contracts.md) · [微服务接口及告警链路](../../../IoT_edge/aibox/arch_docs/Detection_Alarm_MediaUpload_Chain.md)

## 3. 主工作区默认 12 路

| 分配 | 逻辑相机 ID | RTSP 路径尾号，顺序对应 | 模型或场景 |
|---|---|---|---|
| PPE → Light × 4 | cam-005、cam-006、cam-010、cam-012 | cam-049、cam-026、cam-032、cam-016 | YOLOX-S PPE 1123 与 YOLOX-S Light W8A16 |
| Light × 4 | cam-001、cam-002、cam-003、cam-009 | cam-022、cam-023、cam-024、cam-035 | YOLOX-S Light 1121 W8A16 |
| Light → SigLIP2 × 4 | cam-004、cam-007、cam-008、cam-011 | cam-021、cam-027、cam-048、cam-041 | Light 检测与 5 个场景分数 |

主工作区默认读取拆分的统一 RTSP 快照。同一配置中的 RTSP URL 必须唯一。相机文件同时填写 `algorithm` 和 `scenes` 时，由 CNN 进程解码，再将 Light 推理后的原始帧交给 Scene 进程。逻辑相机 `cam-004` 的推车和纸箱场景共用该路图像向量。12 路 CNN 使用 QNN/HTP、`batch=1` 和 `max_group_size=4`。标注 RTSP 地址为 `127.0.0.1:8555`，挂载前缀 `/cam/`。[统一配置](../../config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt) · [拓扑](pipeline_topology.md) · [验收索引](../validation/README.md)
