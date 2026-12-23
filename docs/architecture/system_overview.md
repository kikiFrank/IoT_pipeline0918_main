# 系统总览与微服务集成边界

> 配置按当前本地工作区描述。板端部署与运行结果见 [验收索引](../validation/README.md)。

## 1. 可执行程序

| 程序 | 入口 | 职责 |
|---|---|---|
| `aibox_stream_pipeline_demo` | [main.cpp](../../main.cpp) | 将 TXT 快照编译为 ExecutionPlan 并构建 GStreamer 图。处理 CNN 推理、检测帧、标注 RTSP 和截图 |
| `aibox_siglip_scene` | [SceneMain.cpp](../../src/siglip_worker/SceneMain.cpp) | 接收多路本机共享帧或 RTSP。启动时编码各路候选词，随后共用一个图像编码器，按相机和场景发布分数 |
| `aibox_siglip_worker` | [Worker main.cpp](../../src/siglip_worker/main.cpp) | 运行独立的告警图片向量任务。消费 `alarm_ready`，读取告警与图片，生成本地 embedding outbox |
| `aibox_osnet_worker`、`aibox_adaface_worker` | [共享 Worker 入口](../../src/adaface_worker/main.cpp) | 不同编译目标。跟踪模式使用外部 OSNet 与进程内 AdaFace |

[根构建](../../CMakeLists.txt) 按依赖生成主程序、场景、告警和嵌入 Worker 等目标。当前统一快照启用进程内 AdaFace 和独立的 `aibox_osnet_worker`。Supervisor 按运行配置和两份相机名单装配人脸与人体分支。外部 `aibox_adaface_worker` 仍有独立构建目标，告警图片 Worker 有独立启动入口。 [Supervisor](../../tools/rtsp_supervisor.py) · [人脸与人体 ReID](face_reid.md)

## 2. 数据流

```mermaid
flowchart LR
    CFG["统一配置"] --> SUP["RTSP Supervisor"]
    SUP -->|"生成 TXT 快照"| CNN["CNN · 当前快照所选算法"]
    SUP -->|"一份场景清单，引用各相机 JSON"| S["SigLIP2 Scene · 1 进程 / 1 图像编码器"]
    RTSP["RTSP 源"] --> CNN
    CNN -->|"配置了场景的相机 · 各路共享 NV12"| S
    CNN -->|"detection.frame · Protobuf"| RE["Rule Engine"]
    S -->|"scene.siglip2.score · JSON"| RE
    CNN --> ANN["标注 RTSP"]
    CNN -->|"跟踪模式"| T["TrackManager · 单镜轨迹"]
    T <-->|"人体名单"| B["OSNet Worker"]
    T <-->|"人脸名单"| F["进程内 ROI SCRFD、FIQA、AdaFace"]
    T -->|"Core NATS · 按模式发布轨迹和样本"| M["配套 MQTT 客户端"]
    M -->|"按配套版本及上行配置"| X["站点 Broker"]
    RE -->|"rule.*"| RP["Rule Projector"]
    RP -->|"alarm.event"| DM["data_manager"]
    DM -->|"抓图请求"| CACHE["CNN / SigLIP2 帧缓存和 JPEG"]
    CACHE -->|"media_ready"| DM
    DM -->|"alarm_ready"| UP["Media Upload"]
    DM -->|"alarm_ready"| W["独立 SigLIP2 Worker"]
    W --> OUT["本地 embedding outbox"]
```

CNN 发布模型检测，PPE 由 Rule Engine 按配置和相机评估，业务告警由 Rule Projector 生成。C++ 的帧缓存和 JPEG 事件提供媒体材料，data_manager 负责告警与媒体关联。SigLIP2 Scene 输出每个场景的正负分数，告警阈值、连续样本数、恢复和冷却由 Rust 场景规则计算。告警图片 Worker 的本地向量供其独立流程使用。[数据契约](data_contracts.md) · [微服务接口及告警链路](../../../IoT_edge/aibox/arch_docs/Detection_Alarm_MediaUpload_Chain.md)

## 3. 本地统一快照

| 输入顺序 | 相机编号 | 所选算法与场景 |
|---|---|---|
| 第 1 至 6 路 | cam-005、006、010、012、001、002 | `human_mot17`，启用 Face、进程内 AdaFace 与 OSNet |
| 第 7 至 12 路 | cam-003、009、004、007、008、011 | 同上。004、007、008、011 配置了 SigLIP2 场景，其中 004 有两项 |

当前工作区的 12 路都选择单类人体检测 `human_mot17`，`light.enabled=0`，`siglip2.enabled=1`。统一快照声明 `batch=1`、TimeMux 每组上限 6、总流数上限 16，标注 RTSP 绑定 `127.0.0.1:8555`，挂载前缀 `/cam/`。相机分组以实际生成的执行计划为准。MOT17 的板端结果需引用对应版本的验收记录。 [统一快照](../../config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt) · [MOT17 算法](../../config_snapshots/unified_rtsp/algorithms/human.txt)

快照显式设置 `tracking.enabled=1`、`tracking.local_sample_output=1`，Face 和 Body 名单均包括 12 个相机槽位。此前统一 PPE 配置选用 `ppe_gesture1121`，其描述文件对应四类 PPE1123，可以在启用 Light 时串接 Light1121。五类 PPE1210 的测试和历史验收使用各自的模型配置。 [Tracking/ReID 模式](face_reid.md) · [模型契约](data_contracts.md) · [验收索引](../validation/README.md)
