# 系统总览与微服务集成边界

> 2026-12-13 增量核对统一入口、Face 和 ReID，其余历史批次见 [验收索引](../validation/README.md)。

## 1. 可执行程序

| 程序 | 入口 | 职责 |
|---|---|---|
| `aibox_stream_pipeline_demo` | [main.cpp](../../main.cpp) | 将 TXT 快照编译为 ExecutionPlan 并构建 GStreamer 图。处理 CNN 推理、检测帧、标注 RTSP 和截图 |
| `aibox_siglip_scene` | [SceneMain.cpp](../../src/siglip_worker/SceneMain.cpp) | 接收多路本机共享帧或 RTSP。启动时编码各路候选词，随后共用一个图像编码器，按相机和场景发布分数 |
| `aibox_siglip_worker` | [Worker main.cpp](../../src/siglip_worker/main.cpp) | 运行独立的告警图片向量任务。消费 `alarm_ready`，读取告警与图片，生成本地 embedding outbox |
| `aibox_osnet_worker`、`aibox_adaface_worker` | [共享 Worker 入口](../../src/adaface_worker/main.cpp) | 不同编译目标。跟踪模式使用外部 OSNet 与进程内 AdaFace |

[根构建](../../CMakeLists.txt) 按依赖生成主程序、场景、告警和嵌入 Worker 等目标。统一入口按[运行配置](../../tools/rtsp_supervisor.py)选择所需进程。默认 AdaFace 在 CNN 进程内运行，OSNet 关闭。启用人体名单并配置 OSNet 后使用额外的 `aibox_osnet_worker`。旧模式仍保留外部 `aibox_adaface_worker` 的构建入口，跟踪模式下的人脸名单要求 `in_process`。告警图片 Worker 有独立入口。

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
    CNN -->|"跟踪模式"| T["TrackManager · 单镜轨迹"]
    T <-->|"人体名单"| B["OSNet Worker"]
    T <-->|"人脸名单"| F["进程内 ROI SCRFD、FIQA、AdaFace"]
    T -->|"Core NATS · tracks 与 best_face"| M["MQTT 客户端"]
    M -->|"两个独立上行开关"| X["站点 Broker"]
    RE -->|"rule.*"| RP["Rule Projector"]
    RP -->|"alarm.event"| DM["data_manager"]
    DM -->|"抓图请求"| CACHE["CNN / SigLIP2 帧缓存和 JPEG"]
    CACHE -->|"media_ready"| DM
    DM -->|"alarm_ready"| UP["Media Upload"]
    DM -->|"alarm_ready"| W["独立 SigLIP2 Worker"]
    W --> OUT["本地 embedding outbox"]
```

CNN 发布模型检测，PPE 由 Rule Engine 按配置和相机评估，业务告警由 Rule Projector 生成。C++ 的帧缓存和 JPEG 事件提供媒体材料，data_manager 负责告警与媒体关联。SigLIP2 Scene 输出每个场景的正负分数，告警阈值、连续样本数、恢复和冷却由 Rust 场景规则计算。告警图片 Worker 的本地向量供其独立流程使用。[数据契约](data_contracts.md) · [微服务接口及告警链路](../../../IoT_edge/aibox/arch_docs/Detection_Alarm_MediaUpload_Chain.md)

## 3. 主工作区默认 12 路

| 输入顺序 | 相机编号 | 默认执行内容 |
|---|---|---|
| 第 1 至 6 路 | cam-005、006、010、012、001、002 | PPE Head 1210 → Light 1121，启用 Face 和进程内 AdaFace |
| 第 7 至 12 路 | cam-003、009、004、007、008、011 | 同上。004、007、008、011 另交给一个共享 SigLIP2 Scene 进程，004 有两个场景 |

[统一快照](../../config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt) 按 `streams` 的 include 顺序读入逻辑相机，12 路都指定 `ppe_gesture1121`。这个算法代码实际引用五类 PPE 1210。`batch=1`，`max_group_size=6`，`max_streams=16` 是配置上限。标注 RTSP 默认绑定 `127.0.0.1:8555`，挂载前缀 `/cam/`。实际启用和分组以本次生成的计划为准。

默认 `tracking.enabled=0`。12 月 13 日隔离验收另开 tracking 和 OSNet，关闭 Light 与 SigLIP2 Scene。图中可选分支不代表同时满载通过。[跟踪专题](face_reid.md) · [拓扑](pipeline_topology.md) · [验收](../validation/2026-12-13-face-reid.md)
