# 数据契约与跨模块接口

> 2026-12-13 增量核对统一入口、Face 和 ReID，其余历史批次见 [验收索引](../validation/README.md)。

## 1. 配置与执行计划（verified）

[TxtSnapshotLoader](../../src/config/TxtSnapshotLoader.cpp) 读取 TXT 主文件及 streams/algorithms/models include。统一入口从拆分的 TXT 或兼容 JSON 加载配置，再渲染本次运行的 TXT 快照；[Plan](../../include/aibox/orchestrator/Plan.hpp) 定义规划数据，PipelineOrchestrator 生成，Builder 消费。字段改名/默认值变更需同时审查配置、loader、plan、builder 与启动包装。

## 2. FrameMeta：共享进程内 ABI（verified）

唯一现役结构定义为 [gstaiboxframemeta.h](../../plugins/aiboxframemeta_common/gstaiboxframemeta.h)，生命周期由 [common 实现](../../plugins/aiboxframemeta_common/gstaiboxframemeta.cpp) 注册到 GstMeta。按声明顺序：

| 字段 | C 类型 / 语义 |
|---|---|
| meta | GstMeta 基部 |
| camera_id / algorithm_group_id / time_mux_group_id | gchar*；由 meta 自身持有的字符串 |
| mux_slot_id / frame_id / pts | guint / guint64 / GstClockTime；路由 slot、帧身份、PTS |
| global_cam_index | guint；跨 mux group 相机索引 |
| batch_group_id / batch_stream_id | gchar* / guint；batch 身份，未设置 stream ID 为 0xFFFFFFFF |
| source_raw_caps | GstCaps*；源 raw caps，持有引用 |

init 将字符串/caps 置 null、pts=GST_CLOCK_TIME_NONE、batch ID 置无效 sentinel；free 释放字符串并 unref caps；transform 复制标识、batch 字段，并对 caps 引用计数。不得复制结构到其它插件形成第二份 ABI。头文件要求追加字段且保持旧偏移，但实际 sizeof/offset 依编译器/架构，需全部依赖共同重编译和板端验证，不宣称跨版本自动二进制兼容。

主要读写路径为 timemux/camsplit/streamdemux、Builder probes/appsink、qtifaceinfer；跨硬件 buffer 的 metadata 传播尚需当前板端证据。

## 3. 模型 Tensor：配置声明与实际边界分开（verified / needs-confirmation）

| 模型配置 | 已核对的配置事实 | 尚不能作出的结论 |
|---|---|---|
| [本地统一快照 MOT17](../../config_snapshots/unified_rtsp/models/human.txt) | `human_mot17` 引用 YOLOX-S MOT17 W8A16。`aiboxmot17converter` 生成 RGB NHWC U16 DMA 张量，宽 1088、高 608、左上角 letterbox。每帧 `sequence-index=1`、`sequence-num-entries=1`，供 `qtimetamux` 按时间戳合帧。输出 Float32 `[1,13566,6]`，模块 `yolox-s-tracker-mot17` 解码网格，唯一类别 `human`。公开阈值 0.30，NMS 0.45，results 50 | [板端张量与时序验收](../validation/2026-12-23-mot17-gpu-converter.md)。识别精度按对应标注批次评估 |
| [PPE1123](../../config_snapshots/unified_rtsp/models/ppe.txt) | 算法 `ppe_gesture1121`，W8A16，640×640 NHWC U16，左上角 letterbox。输出 U16 `[1,8400,9]`，[标签](../../config_snapshots/unified_rtsp/labels/ppe.txt) 依次为 human、white_hat、white_cloth、gesture。模块 `yolox-ppe-gesture1121`，公开阈值 0.70，NMS 0.45，results 50 | 读取选用 PPE 的实际快照确认后端、标签与模块身份 |
| [PPE Head 1210 历史实现](../../tests/postprocess/ppe_head_postprocess_test.cpp) | 五类版本在前四类后增加 head，W8A16，640×640 NHWC U16，居中 letterbox，输出 `[1,8400,10]`，模块 `yolox-ppe-head1210` | 历史联合验收和后处理回归按各自输入解释 |
| [SCRFD M](../../config_snapshots/unified_rtsp/models/scrfd_m_w16a16.txt) | W16A16，HTP 1。全帧用于打码，选中的原帧人体区域独立检测并还原关键点 | 放大回放不能证明远距小脸召回 |
| [人脸质量与嵌入](../../plugins/adaface/InlineAdaFace.cpp) | eDifFIQA-T W16A16 与 AdaFace IR50 W8A16 共用 BGR、NHWC、U16、112×112×3。分别输出单个质量分和 512 维向量 | 归一化前的模型质量分可小于零，与身份匹配阈值分开 |
| [人体](../../plugins/osnet/OsNetProducer.cpp) | OSNet x1.0 W8A16，RGB，输入高 256、宽 128，输出 512 维 | 不与 AdaFace 512 维或 SigLIP2 768 维共用匹配空间 |
| [Light 1121](../../config_snapshots/unified_rtsp/models/light.txt) | YOLOX-S W8A16，标签顺序 red/yellow/green/none，配置 output 1,8400,9，confidence=0.25，NMS=0.65，results=50，模块 `yolox-light1121`。框颜色对应红、黄、绿、灰 | 启用 Light 的配置才产生该模型检测。规则单独配置灯色持续时长及触发行为 |
| [历史 PPE descriptor](https://github.com/kikiFrank/IoT_pipeline0918_main/blob/5e40fe10b2d3057f59f3b40e2403f7e6680cfee3/config_snapshots/ppe_4cam/models/yolox_ppe_w8a16.txt) | `images`，NHWC，640×640×3，uint16。输出 `[1,8400,8]`，uint16。配置为 centre/reverse、GLES、confidence=0.05、NMS=0.45 | 历史工程记录的 QNN 下游 dtype 为 FLOAT32，具体转换位置和量化参数需按当时版本验证 |
| [历史八类 Andon descriptor](https://github.com/kikiFrank/IoT_pipeline0918_main/blob/5e40fe10b2d3057f59f3b40e2403f7e6680cfee3/config_snapshots/1stage_andon_4cam/models/yolox_s_color8_640_w8a16.txt) | `images`，NHWC，640×640×3，uint16。输出 `[1,8400,13]`，uint16。8 类，confidence=0.25、NMS=0.65 | 运行期 Tensor 契约与精度按具体模型和后端验证 |
| [Worker config](../../config_snapshots/siglip_worker/worker.txt) | 模型预期 SHA 已配置；uint16 NHWC 1,224,224,3；expected_embedding_dim=768；HTP device=1 | 配置 SHA 不等于本次核验了真实 BIN；模型 raw output 量化须以运行时 tensor meta/实际模型核对 |

每个模型完整记录应有不可变文件身份、SDK/后端、输入/输出名称/shape/layout/dtype/scale/offset、预处理几何/颜色/mean/sigma、后处理类别/阈值/NMS及实际样本。历史量化数字保留在 [工程经验](../engineering-notes/01_models_preprocess_qnn.md)，不提升为当前板端 verified。

Worker [ImagePreprocess](../../src/siglip_worker/ImagePreprocess.cpp) 用 libjpeg 解码 RGB，双线性缩放的最后一遍直接写入 224×224 RGB DMA-BUF。每行 672 字节有效像素，实际步幅 768 字节，用 GstVideoMeta 传递。告警的 `image_sha256` 仍取原始 JPEG，`inference_input_sha256` 取按行拼接的 150528 字节有效 RGB，排除行尾对齐区。旧版本该字段取中间 PNG 的哈希，跨版本对比请核对源图和向量。

[SiglipPipelineBuilder](../../src/siglip_worker/SiglipPipelineBuilder.cpp) 的图像链路为 appsrc → queue → qtimlvconverter → qtimlqnn → qtimlpostprocess_roi → text/appsink。后处理 image 模块按实际 tensor meta 反量化并 L2 归一化，EmbeddingJson 校验 768 个有限值及归一化边界。场景任务共用此链路，仍单独保存 NV12 快照。

## 4. NATS 主题、载荷与 Rust 对端

| 方向（以本仓库为准） | 主题 / 调用 | 载荷与交付边界 |
|---|---|---|
| CNN 发布 | detection.frame | FrameEvent Protobuf v2；Core NATS，有界 pending 与 latest-per-camera 重发，不是持久 exactly-once |
| TrackManager 发布 | `aibox.pipeline.tracks` | JSON 位置与稀疏 OSNet 向量，Core NATS，见第 7 节 |
| TrackManager 发布 | `aibox.pipeline.best_face` | JSON 同帧人脸与 AdaFace 向量，Core NATS，见第 7 节 |
| SigLIP2 Scene 发布 | `scene.siglip2.score` | Core JSON，包含相机、场景、帧、采集时间、stream_epoch、sample_sequence、monotonic_ms、prompt_version 和正负分数 |
| SigLIP2 Scene 订阅 | `event.pipeline.snapshot.request.siglip2` | 一个订阅处理本 worker 负责的相机，按 `camera_id` 和 `frame_id` 精确匹配缓存。该 subject 关闭时间回退 |
| CNN 订阅 | event.pipeline.snapshot.request | JSON，必填 alarm_id/camera_id；可选 frame_id/source_event_id/occurred_at_ms；回调解析并入队 |
| CNN 发布 | event.pipeline.snapshot.failed | JSON alarm_id/reason；无法解析并提取身份的非法请求只计数/日志，不保证发失败事件 |
| CNN 发布 | event.stream.media_ready | JSON，见 MediaReadyEvent；不得与 datamgr alarm_ready 混同 |
| CNN、SigLIP2 Scene 订阅 | `event.cloud.zones` | 接收版本化 Zone 全量快照，按相机更新抓拍绘制配置 |
| CNN、SigLIP2 Scene RPC 请求 | `rpc.datamgr.zone.list` | 启动时拉取 Zone 全量快照，此后每 5 秒尝试刷新，用于补齐漏收的更新 |
| CNN RPC 接收/回复 | rpc.pipeline.control / rpc.pipeline.control_state | Protobuf；支持 PAUSE/RESUME/状态，RELOAD_MODEL 明确拒绝 |
| Worker 拉取消费 | event.datamgr.alarm_ready | JetStream 专属 durable；必填 alarm_id、event_id、timestamp_ms，source_event_id 可选 |
| Worker RPC 请求 | rpc.datamgr.alarm.list / rpc.datamgr.media.get_meta | 本仓库按 JSON 请求/读取；对端类型和实现见 IoT_edge 的告警与媒体 RPC |

来源：[Frame transport](../../include/aibox/detection/NatsFrameTransport.hpp)、[media transport](../../include/aibox/media/NatsMediaReadyTransport.hpp)、[snapshot subscriber](../../src/media/SnapshotRequestSubscriber.cpp)、[control server](../../src/control/PipelineControlServer.cpp)、[AlarmTaskConsumer](../../src/siglip_worker/AlarmTaskConsumer.cpp)。

[aibox_contracts.proto](../../contracts/imsdk/1.0/aibox_contracts.proto) 定义 FrameEvent tag：camera_id=1、timestamp_ms=2、detections=3、algorithm_code=4（string）、coordinate_space=5、frame_width=6、frame_height=7、frame_id=8（string）、schema_version=10、source_profile_code=11、snapshot_cached=12（optional bool）；tag 9 按注释为 Rust 侧空位。源码只写注释，未用 proto reserved 语法，不能误称编译器已强制 reserved。Detection normalized_bbox=8。

[FrameEventBuilder](../../src/detection/FrameEventBuilder.cpp) 当前写 schema_version=2/NORMALIZED，归一化裁剪到 [0,1]，丢弃无效面积；confidence 从百分比转 0..1。算法分组 ID 写入 `algorithm_code`，终端按相机和分组从执行计划查找稳定的 profile code。缓存成功时写入 `snapshot_cached`。PPE 规则以本次实际加载的配置为准，检查 [object_monitor](../../../IoT_edge/aibox/crates/aibox-rule_engine/src/rule/object_monitor.rs) 与 `execution_plan.json`。空 proto3 ControlReq 可合法表示 enum=0 的 PAUSE，不能按空 payload 一概拒绝。

[MediaReadyEvent](../../include/aibox/media/MediaReadyEvent.hpp) JSON 含 event_id/file_path/size_bytes/thumbnail_path/camera_id/timestamp_ms/alarm_id/frame_id；thumbnail_path 始终写出，未知或旧触发路径的若干标识可为空。C++ 以 Core 发布，data_manager 用 MEDIA_READY_PIPELINE 的 durable 消费。媒体关联按 alarm_id，物理素材可共享；普通 CNN 允许就近绑定。上节的 FrameEvent、规则和媒体链路独立于第 7 节的轨迹与最佳人脸消息。[微服务告警链路](../../../IoT_edge/aibox/arch_docs/Detection_Alarm_MediaUpload_Chain.md)

Zone 快照包含非负整数 `config_version` 和 `zones` 列表。启用的条目包含 `camera_id`、`enabled` 和至少三个 `points`，顶点接受 `{x,y}` 或 `[x,y]`，坐标范围为 `[0,1]`。按相机保留启用条目的快照顺序。收到旧版本、同版本或无效快照时保留当前有效配置。现有 `MediaReadyEvent` 仍按原格式发送，Zone 随 JPEG 和缩略图交付。[Zone 解析和更新实现](../../src/media/SnapshotZoneOverlay.cpp) · [截图绘制说明](../engineering-notes/04_events_nats_media_andon.md#55-events-截图的-zone-热更新)

## 5. SigLIP2 实时场景的正负分数

每相机 JSON 写入各场景的正负文本、各 64 个预分词 token 和 `prompt_version`。同相机的场景使用同一 ROI。统一入口生成一份 `siglip2.json`，通过 `camera_configs` 加载各相机 JSON。Scene 进程在同一个 HTP 用一个 Text Encoder 一次性计算全部候选向量，释放后启动四路共用的 Image Encoder。优先使用 `/dev/fastrpc-cdsp1` 对应的 HTP 1，存在 `/dev/fastrpc-cdsp` 时可回退到 HTP 0。候选向量按相机和场景保存在进程内，取帧源重连后继续复用。

Scene 按该相机的 ROI 预处理输入，通过 PTS 校验将图像向量与已提交的帧对应，随后只与该相机配置的各场景向量计算分数。分数发布前，原始截图帧以同一 `camera_id` 和 `frame_id` 写入缓存。Rule Engine、截图请求和媒体消息沿用既有字段。

SceneMain 使用两种 L2 归一化向量的点积为 cosine，以 `100 / (1 + exp(-(112.66890226978423 * cosine - 16.771724700927734)))` 分别计算正负分数。Wire 字段沿用 `clutter_score`（正）和 `clean_score`（负）。Rust 按两分之差和对应场景的阈值、连续样本、恢复与冷却判定。阈值见 [各场景配置](../../config_snapshots/unified_rtsp/scenes/)，行为见 [C++ 场景主程序](../../src/siglip_worker/SceneMain.cpp) 与 [Rust 场景监测](../../../IoT_edge/aibox/crates/aibox-rule_engine/src/rule/workstation_organization_monitor.rs)。

## 6. 告警图片 Worker 的 durable、outbox 与 ACK（verified）

[SiglipNatsClient](../../src/siglip_worker/SiglipNatsClient.cpp) 要求 stream 已存在并包含 subject，拒绝 WorkQueue retention。新建专属 consumer 为 DeliverNew/AckExplicit/MaxDeliver=-1/MaxAckPending=1；已有 consumer 校验契约后绑定，不自动 reset。InProgress、NakWithDelay、Term、AckSync 分别有明确调用路径；服务端无限投递配置与应用 max_processing_attempts=10 是不同层次。

[EmbeddingOutbox](../../src/siglip_worker/EmbeddingOutbox.cpp) 提交为 O_EXCL 临时文件→write/fsync→同目录 link 创建最终文件且拒绝覆盖→unlink 临时文件→fsync 目录，不是 rename 覆盖。[SiglipWorker](../../src/siglip_worker/SiglipWorker.cpp) 在成功提交后 AckSync，已存在的幂等记录可直接确认；失败归档后 Term，写盘失败抛出不确认消息；停止/可重试错误 Nak。不同 alarm_id 分别落盘，同图缓存不合并业务记录。

当前 output.mode=local_outbox，无云端 embedding 上传器；outbox 落盘成功也不能证明外部平台消费完成。业务真实事件到页面展示的兼容性和当前板端结果均为 needs-confirmation。

## 7. 轨迹与最佳人脸

下文两路上行记录对应 2026-12-13 联调版本。单盒本地采样模式继续发布位置，人体向量与最佳人脸样本留在盒内。后续联调应核对 Pipeline 的实际运行模式和相邻仓库所用版本，当前相邻工作区的轨迹桥接入口可从 `tracklets.rs` 定位。 [轨迹序列化](../../src/pipeline/TrackManager.cpp) · [相邻版本轨迹桥接](../../../IoT_edge/aibox/crates/aibox-mqtt-client/src/tracklets.rs) · [12 月 13 日验收](../validation/2026-12-13-face-reid.md)

当次沿用设备已有 MQTT 连接，每条消息对应一个 UTF-8 JSON 对象。两路使用 `retain=false`，由各自的默认关闭开关控制。

```mermaid
flowchart LR
    T["TrackManager"] -->|"aibox.pipeline.tracks"| N["本地 Core NATS · 4222"]
    T -->|"aibox.pipeline.best_face"| N
    N --> C["MQTT 客户端 · 注入 device_id"]
    C -->|"tracks · QoS 0"| B["站点 MQTT · mTLS 8883"]
    C -->|"objects · QoS 1"| B
    B -. "站点配置映射时" .-> S["服务端 NATS TLS · 4222"]
```

| 开关 | MQTT Topic | 订阅过滤器 | 已配置映射时的 Server NATS |
|---|---|---|---|
| `tracks_uplink_enabled` | `{sn}/telemetry/tracks` | `+/telemetry/tracks` | `*.telemetry.tracks` |
| `best_face_uplink_enabled` | `{sn}/telemetry/objects` | `+/telemetry/objects` | `*.telemetry.objects` |

`{sn}` 来自微服务配置，按字符串保留前导零。微服务用它写入或覆盖 `device_id`。本地与服务器端 NATS 属于不同连接。站点端口及映射属于对接约定，165 板实测仅使用回环 14222 和 11883。

### 7.1 轨迹

- 顶层 `schema_version=1`、`camera_id`、`session_id`、`timestamp_ms`、`frame_id`、`frame_width`、`frame_height` 和 `objects`。会话结束时省略帧号、宽和高，使用顶层 `event=session_end`、`objects=[]`。
- 每行 `type=person`，字符串 `id`，`event=start/update/end`，`bbox` 为原图像素 `[x1,y1,x2,y2]`，`bbox_center` 为框中心，`info.frame_size=[宽,高]`，`confidence` 为检测置信度。脚点通常取底边中点，在人脸名单内或下沿到达画面高度的 95% 时为 `null`。当前名单没有独立机位角色。服务端不可把空脚点直接还原成实测地面点。
- 有新样本时同一行增加 `embedding_model=osnet_x1_0_w8a16_rgb_v1`、`sample_frame_id`、`sample_timestamp_ms` 和 `embedding`。向量为 512 个有限 JSON 数值且经 L2 归一化。位置帧和采样帧可不同。更新不带向量时保留历史向量。无头像、无人体图也能有位置。
- 接收建议按设备、相机、会话、轨迹及事件帧去重，允许首条收到 update。end 携带末次观测的帧时间，可能与最后一次 update 相同。会话终止与单轨结束要分开处理。

### 7.2 最佳人脸

- 顶层 `camera_id`、`frame_size=[宽,高]` 和 `objects`。本发布者每条只发一个 `kind=face`、`class=face` 的对象，`object_id` 是重试幂等键，`track_id` 对应上面的 `id`。共享 objects 通道的消费者需要先分类型。
- `ts` 为 ISO 8601 UTC 毫秒时间。`attributes` 内的 `session_id`、`frame_id`、`timestamp_ms` 和 `fiqa_raw` 保留同一入选帧的会话、编号、采集时间和原始评分。人脸消息的 `bbox` 与 `face.bbox` 均为相对整幅原图的归一化 `[x,y,w,h]`。例如，1920×1080 上的 `[0.5,0.25,0.125,0.25]` 还原为像素范围 (960,270) 至 (1200,540)。
- `score` 是检测置信度，`face.quality` 限制在 0 到 1，择优使用原始分。`face.embedding.id=adaface_ir50_w8a16_bgr112_v2`，`dim=512`，`vector` 为 L2 单位向量。`crop.encoding=jpeg_base64`，`crop.data` 解码为对齐后的 112×112 JPEG。应按对象 ID 去重，允许先后乱序，保留原始抓拍时间。

### 7.3 容量与可靠性

C++ 端每条轨迹消息至多附 8 条新向量。发送队列上限 256 条，满时优先移除首行事件为 update 的消息，找不到则放弃新项。编码后超过 126 KiB 不发送。非人脸消息在队列中到达 2 秒也会丢弃，含 end 和 session_end。

Rust 端在注入设备号前后限制 JSON 为 128 KiB。位置在离线或队列忙时直接丢弃。人脸进 MQTT 队列前最多暂存 32 条、30 秒，待发项按 object_id 去重，满时移走最早一条。成功交给 rumqttc 后由 QoS 1 负责向 Broker 投递。PUBACK 只确认 Broker 接收。进程退出、断电、过期或本地无订阅均可能造成缺失。与第 6 节 SigLIP2 的持久 outbox 语义独立。
