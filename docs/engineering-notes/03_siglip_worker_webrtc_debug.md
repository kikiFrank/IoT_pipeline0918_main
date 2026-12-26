# SigLIP2 Worker、WebRTC / RTSP 冻结与图形环境排障

> 本仓库历史资料来自 2026-10-28/29 的 SigLIP2 Worker Runbook / Model Notes 和 2026-11 的故障记录，原文已在整理后删除，运行说明已迁入本文；旧 WebRTC/Face/Weston 部分来自旧仓库 2026-08/09。**新 Worker 与旧 Face Worker 不是同一套实现**。

本文的告警图片 Worker Runbook 使用 `aibox_siglip_worker`。当前实时场景使用 `aibox_siglip_scene`，统一启动入口、同一 HTP 的编码顺序及分数契约分别见 [运行生命周期](../architecture/runtime_lifecycle.md) 和 [数据契约](../architecture/data_contracts.md)。

## 1. SigLIP2 Worker 当前的真实职责与运行边界

业务入口：`event.datamgr.alarm_ready`，使用专属 durable `siglip-worker-alarm-ready-v1`；通过只读 `alarm.list` 获取业务时间/相机，通过 `media.get_meta` 获取原始 JPEG；对**每个 alarm_id** 写出 768 维向量，本地输出 `output/siglip_worker/outbox/`，失败另写 `failures/`。

告警图片 Worker 的独立启停：

```bash
# 在实际运行根目录（AIBOX_ROOT）下执行；先确认端口/设备资源、当前运行状态
bash scripts/siglip/siglip_start.sh
bash scripts/siglip/siglip_stop.sh
```

**就绪状态不可混淆**：`SIGLIP_READY state=PLAYING consumer=READY model=AWAITING_FIRST_INFERENCE` 只证明 Pipeline 及 Consumer 已连接；第一次真实任务推理成功才标 `SIGLIP_FIRST_INFERENCE_OK`。标注 RTSP 服务失败时，应保留 `ANNOTATED_RTSP_DEGRADED` 并阻止虚假 `PIPELINE_READY`。

## 2. 输入预处理与量化：真实测试结果

- Image encoder：UINT16、NHWC `[1,224,224,3]`，输入 scale `0.000015259021893143655`、offset `0`；输出 `image_embeds` UINT16 `[1,768]`，scale `0.0000111501485662302`、offset `-15780`。
- 当前 Worker 使用 libjpeg 解码 RGB，双线性缩放直接写 224×224 RGB DMA-BUF，通过 GstVideoMeta 传递步幅。`appsrc → queue → qtimlvconverter → qtimlqnn → qtimlpostprocess_roi → appsink` 输出 L2 归一化向量。见[直连验收](../validation/2026-12-23-yolox-direct-siglip.md)。
- 旧五图比对：RGB 逐通道最大差 1、native U16 最大差 257、向量最小余弦 **0.999876**；其对应的参考集在板端独立路径，不包含在本资料包。**缺失参考数据不能算验证通过。**
- 历史 CNN 12 路并行环境：HTP 0/1 各 60 次 SigLIP2 推理，P95 约 **43.9 / 43.3ms**；CNN 约 30 分钟运行、Worker 空闲约 10 分钟未见致命错误。不是生产负载的性能保证。
- 之前启动自检使用固定照片，2026-10-29 已从生产启动移除；不要为恢复旧测试而重新把 `selfcheck.jpg/preprocess_manifest.json` 变成生产依赖。

### 文本输入与参考向量

历史双塔验证使用 `google/siglip2-base-patch16-224` tokenizer，revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`。小写化，右侧补齐或截断至 64。用真实语句和变化 token 冒烟，全零只测边界。文件模式按工具版本指定 `--native_input_tensor_names=<实际图名>:input_ids`。

`filesrc + capsfilter` 曾协商成功但因缺失 GstMLTensorMeta 在 qtimlqnn 崩溃。[文本推送实现](../../src/siglip_worker/SiglipPipelineBuilder.cpp) 在启用 `AIBOX_SIGLIP_QTI_METADATA` 时为 appsrc 缓冲区添加元数据，核对 INT32、形状和 256 字节长度。

```cpp
const guint dims[GST_ML_TENSOR_MAX_DIMS] = {1, 64};
auto* meta = gst_buffer_add_ml_tensor_meta(buffer, GST_ML_TYPE_INT32, 2, dims);
if (!meta || gst_buffer_get_size(buffer) != 64 * sizeof(std::int32_t))
    throw std::runtime_error("invalid text encoder input tensor");
meta->name = g_quark_from_static_string("input_ids");
```

用同图或同 token 对照 qnn-net-run，先查 768 维、有限值及非零范数。两边统一归一化，或用 `embedding × raw_l2_norm` 复原后与浮点参考比较。语义验收另做双向检索。

### GPU 兼容性历史记录

QCS9075 / Adreno 663 / QAIRT 2.46 上，该 W8A16 DLC 的 U16 激活未通过 GPU 算子类型检查，指定 FP16 也未进入执行。两塔改用 float DLC 后，GPU 直接加载和 GPU Context BIN 均执行成功。BIN 在生成时、DLC 在建图时指定精度，核对 `Graph precision mode is FP16` 和实际执行事件。单图、单条 64-token 输入各路径仅跑 10 次，同精度 DLC 与 BIN 稳态差异小于 0.21%，显式 FP16 BIN 相对默认模式体积约减半、执行耗时降低约两成。启动、稳态和任务精度须分开复测。

## 3. Worker 的可复用正确性契约

| 流程 | 必须保证 | 失败情形的检查 |
|---|---|---|
| 接收 alarm_ready | 专属 durable，按业务 ID 查图片，正确保留拍摄/告警时间 | 消息积压/停机重启能恢复消费 |
| 解码与推理 | 图片有效、PTS/序号可配对、输出为 768 个有限数字、L2≈1 | 坏 JPEG、超时、额外/迟到输出、bus ERROR 绝不当成功 |
| 幂等提交 | 临时写入 + fsync → 同目录原子提交（拒绝覆盖）→ fsync 目录 → AckSync | 一次告警重投不重复覆盖，成功后原图已清理仍能确认 |
| 失败处理 | 失败归档成功后才终止该消息；落盘失败时中止消费，避免无声丢失 | 权限失败、目录失效、磁盘空间不足与进程崩溃 |
| 多事件同图 | JPEG 可共享向量计算缓存，但**每个 alarm_id 必须有各自结果记录** | 两个告警共用照片仍分别可追溯 |

这里保留的不是旧 Shell 脚本全文，而是隔离 NATS + mock RPC 对上述场景的断言。不应把孤立成功的 `SIGLIP_READY` 当作“模型数值执行验证完成”。

当前**未通过完整业务验收**：当时没有新的生产 `alarm_ready`，原始图片也已清理；因此“真实工厂事件→微服务图片 ready→Worker outbox→云端展示”尚不能宣称闭环通过。现役版也未接入云端 embedding 上传；LanceDB 的未来业务设计不在此版本验收内。

### 当前保留的测试依赖

开启 `BUILD_TESTING=ON` 构建 Worker 核心测试、预处理探针、JetStream 支撑程序和硬件 benchmark。板端入口接收参考数据集及 JPEG。文件名、目标与运行方法见 [测试索引](../../tests/README.md)。

## 4. 旧 WebRTC Face 6 路失败：对照而不是杜撰根因

旧 `test/face_accept/results/faceon_6cam_p4/p6_demo.log` 明确报：

```text
[ERROR] Preview gate3 all-live stall 6/6 — circuit-breaker open
[ERROR] Encoder circuit-breaker tripped; quitting main loop for runner retry
```

该轮是**确定的失败样本**，不能合并到其它 `faceon_6cam_*` 或 `noface_6cam_*` 已正常走到 `Pipeline reached NULL` 的样本中。其他轮次存在 `MESA-LOADER`、`MapGbmBufInfoAddress: Mmap failed` 或 `NatsAdapter ... TIMEOUT`，它们是需要归属的告警，但并不能单凭日志一行确认与 p4 全路停滞有因果关系。

旧日志 `Frame Count Summary OUT=0` 同时 NATS FrameEvent 已发布上千帧：OUT 和 NATS 是**不同测点**，不能把某个 OUT=0 定义为完全没推理。WebRTC 端看不到画框要分别核对模型结果、FrameMeta 传播、overlay/encoder、RTSP/WHEP 客户端。

## 5. 断流、冻结、Weston 与 GPU 的排查顺序

1. 记录源码/插件摘要、驱动、SDK、GStreamer factory、`GST_PLUGIN_PATH`/registry、环境变量及 Weston 实际进程所有权；不要仅根据有 `wayland-0` socket 判为 ready。
2. 区分**上游源断开、VPU decoder 无帧、timemux 仍出帧、QNN 处理变慢、编码器停止、MediaMTX/客户端拉流失败**：每段采 `last_frame_ts/frames_in/out`。
3. 用可控隔离源做断流复现，不直接杀真实工厂 RTSP/生产服务；已退役的历史脚本 `controlled_rtsp_disconnect.py` 的方法是创建本地多路 fixture、停止两路发行者，再检查 Pipeline 生命周期，方法已收入 [实验逻辑归档](../../tests/EXPERIMENTS_ARCHIVE.md)。
4. 如果业务允许短暂暂停，在确定目标进程身份后做 3 次 GDB `thread apply all bt`（间隔约 2 秒）并 detach，配合 `wchan`、fd、dmesg、GStreamer tracers。重复相同栈仅能证明采样窗口内阻塞，不能单独证明死锁。
5. 已退役的历史工具 `gst_rootcause_trace.cpp` 曾捕获 pad push 耗时/错误、EOS/FLUSH 与 RTSP Timeout，方法已归档。后续需要同类追踪时，在对应功能任务目录构建诊断工具，不混入正式 Runtime 插件目录。
6. 任何建议重启 Weston/重载 iris_vpu 都需检查是否影响在线业务。过去有 root Weston 使用普通用户 `/run/user/<uid>` 的权限坑；临时 socket 出现不等于 EGL/DRM 稳定。

**关键区别**：本仓库仍保留 `qtifaceinfer` 的 Face Worker 代码，Builder 在 `plan.face_plan.enabled` 时可条件接线；仅凭仓库源码不能断言现场正在启用该分支。SigLIP2 是独立的 `alarm_ready` 消息驱动进程，不应把 Face Worker 的 latest-only mailbox、SlotPool 或 GStreamer FLUSH/EOS 语义搬到 JetStream 告警消费路径。

<a id="media-memory"></a>
### 多路运行时区分切页开销和媒体清理峰值

观察到侧栏切换后视频停滞、SSH 无响应或进程以 `-9` 退出时，先按板端时间对齐以下证据。[57 板现场及 165 板对照](../../tests/memory_pressure/20261130_eviction/REPORT.md) 提供可复算样本。

1. 分批记录 Boot ID、运行编号、PID、PPID 和进程启动时间。对齐服务日志的 `media eviction: starting`、`media eviction complete` 与切页时刻。每秒采 `/proc/meminfo` 的 `MemAvailable`、`CmaFree` 和目标进程 `/proc/<pid>/status` 的 `RssAnon`、`RssFile`、`VmHWM`。高水位是累计值。以同一 PID 的匿名页变化定位增长，以 `smaps_rollup/Pss` 估计各进程实际分摊。不要把 RSS 与 PSS 相加。
2. 分开统计 Data Manager、MediaMTX、CNN、统一入口的 Scene、独立常驻服务及短时子进程。切页按已建连且有发送量的 WHEP 标注路径去重，比较断开前、重建中、恢复后的采样。单独对齐清理前后，避免把两件事混在一个窗口。标注流取不到时先核对发布端和原流回退。
3. 断连后先核对 Boot ID，再比较 `/proc/vmstat` 的 `oom_kill` 增量并核对内核的 `global_oom` 和 `Killed process`。重启后另起基线。区分触发分配的线程、被杀进程和占用增长的进程。日志中断前计数为零不能排除断连后发生 OOM。

**核查查询范围。** 旧版 `select_eviction_candidates` 按类别调用 `.order_by_asc(Column::TimestampMs).into_model::<MediaRow>().all(pool)`，同时持有结果、候选 `Vec` 和去重 `HashSet`。以下为该版本的等价只读计划检查。输入是有对应表结构与索引的数据库副本，按实际类别分别检查。输出只反映执行计划，不给出内存量。

```sql
EXPLAIN QUERY PLAN
SELECT event_id, file_path, thumbnail_path, size_bytes, timestamp_ms, uploaded
FROM media_meta WHERE category = 'event' ORDER BY timestamp_ms;
```

若已命中类别索引仍出现 `USE TEMP B-TREE FOR ORDER BY`，检查服务连接的 `temp_store` 以及实际加载行数。单独打开的 SQLite 客户端不能反映应用连接的临时存储设置。

**按实际版本测峰值。** 微服务源码 `00c46f8` 已按非空文件路径分组建临时表，再创建 `(category, uploaded, timestamp_ms, event_id)` 索引。候选查询用 `ORDER BY timestamp_ms,event_id LIMIT ?`，通知按 `chunks(EVICTION_PAGE_SIZE)` 分块。即使单页行数有限，`EvictionSnapshot::load` 的建表、建索引仍要单独测量。先确认板端构建版本，再检查快照创建、分批清理及 `finish` 后的内存回落，不能直接套用旧版归因。

复验时保留接近现场的历史行数和有效文件比例，覆盖至少两个实际清理周期并单独做切页对照。核对上传状态、TTL、配额、硬水位、引用保护及删除量，同时确认 12 路持续出帧、系统余量和内核事件。预设保护停机条件，不能把某次现场低点当作通用阈值。

## 6. Face Worker 现存代码与历史测试的边界条件

- `FREE→COPYING→QUEUED→INFERENCING→FREE`，拒绝重复回收与 stop 后提交；latest-only 淘汰必须确保在拷贝或推理中的 buffer 所有权不破坏。
- FLUSH/EOS、超时或新 generation 后，旧序号结果不能覆盖新帧；结果发布前还有 TOCTOU 竞态，检查与最终提交应有明确同步边界。
- NV12 单 FD、stride、UV offset 与 size 必须逐项校验；不能因初始 `gst_caps` 正确就假定 DMA 布局一定正确。
- 所有 Worker 异常都应可观测、有上限地释放资源，不要因“再启动恢复”省略故障根因。

### 6.1 现存代码的所有权与流代边界

现存 `plugins/qtifaceinfer/async/` 含 `slot_pool.hpp`、`face_worker.hpp`、`face_mailbox.hpp`、`result_store.hpp`、`frame_layout.hpp` 等实现；`plugins/qtifaceinfer/CMakeLists.txt` 构建插件，`GstPipelineBuilder.cpp` 只在启用 Face plan 的分支插入 `qtifaceinfer`。因此“旧 Face Worker 的经验”与“当前仓库没有这段代码”是两回事；是否运行由具体配置和板端插件状态决定。

- Slot 状态按 `FREE → COPYING → QUEUED → INFERENCING → FREE` 管理。FLUSH 只能回收仍在队列里的任务，不能强行释放正在拷贝或推理的 slot；copy 后提交须再次核对 stream generation，避免旧流代任务进入新队列。
- Mailbox 的 latest-only 策略允许淘汰待处理旧帧，以换取实时性；多摄像头隔离与轮转公平性须单独验证。不能把 capacity=1 理解为逐帧必达。
- `FLUSH_START`、`FLUSH_STOP`、`STREAM_START`、EOS、stop/restart 各有状态边界；旧任务不得在新流代发布。推理异常释放 slot 后不能发布伪结果。
- `ResultStore::publish_if_current()` 在最终提交边界再次检查 epoch、sequence 和基于**样本采集时间**的 TTL，避免预检查后发生 FLUSH 的 TOCTOU。TTL 边界、重复 release、NV12 单 FD/stride/UV offset/容量、mask fail-open 等都应作为未来改动的专项回归点。

资料包列出旧 `IoT_pipeline_0918/test/face_async/` 的 8 个测试源、合计 52 个用例，覆盖范围如下。**本次未取得该旧测试目录或运行报告，文件名、数量和历史通过状态待原仓库核对**；当前 `tests/` 不含这套测试，不能将其写成当前 CTest 成绩，也不建议原样恢复。

| 资料包所列旧测试源 | 用例数 | 值得保留的边界 |
|---|---:|---|
| `slot_pool_tests.cpp` | 7 | 状态转换、重复释放、忙状态禁止 reset |
| `face_mailbox_tests.cpp` | 5 | latest-only、camera 隔离、轮转、容量、drain |
| `face_worker_flow_tests.cpp` | 14 | FLUSH/STOP/EOS/STREAM_START、copy 竞态、异常恢复 |
| `face_worker_concurrency_tests.cpp` | 4 | 旧 epoch 拒绝、并发生产消费、slot 复用 |
| `result_store_tests.cpp` | 7 | TTL、sequence、generation、TOCTOU |
| `frame_layout_tests.cpp` | 5 | FD、stride、UV offset、容量 |
| `mask_policy_tests.cpp` | 7 | fail-open、bbox 与状态枚举 |
| `stage_reporter_tests.cpp` | 3 | enter/leave 与嵌套计数 |

`qtifaceinfer` 现存实现也不能证明所有上述边界已在当前板端通过；若对该插件继续开发，应针对当前接口重建必要回归，而不是恢复旧测试目录。

### 历史来源与当前测试入口

- 历史来源（整理前文件，已删除）：`docs/SigLIP2_Worker_Runbook.md`、`docs/SigLIP2_Model_Notes.md`，可在本仓库 `b993627` 查阅；运行与测试说明已迁入本文第 7 节。
- 历史脚本（已退役，方法已归档）：原 `tests/{pipeline_runtime_acceptance.py,controlled_rtsp_disconnect.py,diagnose_rtsp_stall.py,gst_rootcause_trace.cpp}`，见 [实验逻辑归档](../../tests/EXPERIMENTS_ARCHIVE.md)。
- 当前保留的测试入口：[SigLIP 板端测试](../../scripts/siglip/run_board_tests.sh)、[Worker 核心测试](../../tests/siglip_worker/embedding_outbox_test.cpp)、[隔离测试](../../tests/siglip_worker/test_jetstream_redelivery.sh)；完整清单见 [测试索引](../../tests/README.md)。
- 旧仓库历史来源（非本仓库当前路径）：`IoT_pipeline_0918` `486d0c3` 的 `test/face_accept/results/*`、`test/face_async/*`、`scripts/*weston*`。

## 7. 告警图片 Worker 运维与历史部署记录

### 7.1 部署路径与启动入口

以下是 2026-10-29 Runbook 记录的板端路径，路径属于当时部署环境；若部署目录变更，以当前设备实际目录为准。

- 运行根目录：`/mnt/workspace/0924/aibox_pipeline`
- 源码构建目录：`/mnt/workspace/1028pipeline_fix_and_service_embed_test/ai-box_stream_pipeline`
- SSH：`ssh ubuntu@192.168.50.165`

原组合入口 `scripts/start_all.sh` 仅保留在简化前的提交中。其日志成功标记依次为 CNN `BOOT_OK`、`AGG_OK`，Worker `SIGLIP_START_OK`，以及组合入口的 `START_ALL_OK`。当前统一 RTSP 入口与独立告警图片 Worker 命令见运行生命周期和本篇第 1 节。[统一启停](../architecture/runtime_lifecycle.md#2-统一-rtsp-启停) · [原组合入口](https://github.com/kikiFrank/IoT_pipeline0918_main/blob/5e40fe10b2d3057f59f3b40e2403f7e6680cfee3/scripts/start_all.sh)

告警图片 Worker 日志中的

```text
[SIGLIP_READY] state=PLAYING consumer=READY model=AWAITING_FIRST_INFERENCE
```

只代表 Pipeline 已 PLAYING 且 Consumer 已就绪，不代表模型已经完成真实推理。首次真实业务任务推理成功后才应出现 `SIGLIP_FIRST_INFERENCE_OK`。不要通过发送固定自检图片制造这个状态。

标注 RTSP 服务失败时，应保留 `ANNOTATED_RTSP_DEGRADED`，并阻止 CNN 输出虚假的 `PIPELINE_READY`；`PIPELINE_READY` 只有在标注 RTSP 服务启动成功后才能输出。服务启动成功也不等于客户端实际拉流已验收。

### 7.2 停止入口与失败语义

历史组合停止成功时会输出 `SIGLIP_STOP_OK`、CNN `NULL_LOG=clean`、`STOPPED_CLEAN` 和 `STOP_ALL_OK`。当前统一 RTSP 由 `bash scripts/start_all/stop_rtsp.sh` 停止，独立告警图片 Worker 由 `bash scripts/siglip/siglip_stop.sh` 停止。控制锁忙、PID 身份不明或停止超时时，应先核对对应日志。

原组合入口先准备专属 durable，再启动 CNN 和 Worker。首次创建 durable 使用 DeliverNew，后续绑定已有 consumer 以保留停机期间积压。该历史入口在 Worker 启动失败时返回 22，已运行的 CNN 继续运行。

### 7.3 生产配置、模型身份与消息契约

- 配置：`config_snapshots/siglip_worker/worker.txt`；相对路径以该配置文件所在目录为基准。
- 生产默认 HTP 1；HTP 0/1 均记录过 CNN 并行自检及各 60 次推理测试。CNN 与 Worker 共享 HTP 资源，P95 结果见本节后文的历史限制说明。
- 模型：量化 `image_encoder.bin`；SHA256：`dc8f1d1f57c450fe41c829b86cd3e6d1d21d1ab223602e1664754db13a440b72`。
- 输入：UINT16 NHWC `[1,224,224,3]`，scale `0.000015259021893143655`、offset `0`。
- 输出：UINT16 `[1,768]`，scale `0.0000111501485662302`、offset `-15780`。
- Worker 只消费 `event.datamgr.alarm_ready`，durable 为 `siglip-worker-alarm-ready-v1`；每条消息单独处理。通过 `alarm.list` RPC 获取业务时间/相机，通过 `media.get_meta` RPC 获取原图路径。
- 每个 `alarm_id` 都必须有独立的向量结果记录。相同 JPEG 可以共享内存中的向量计算缓存，但不能合并不同 alarm 的持久化结果。

旧版经过无损 PNG、`pngdec`、`videoconvert` 和 `qtivtransform`。当前链路见第 2 节，复测时按实际版本比对。

### 7.4 Outbox、幂等、ACK 与磁盘空间

常用位置（相对运行根目录）：

| 内容 | 路径 |
|---|---|
| 当前日志 | `output/siglip_worker/worker.log` |
| 历史日志 | `output/siglip_worker/worker-*.log` |
| 成功结果 | `output/siglip_worker/outbox/` |
| 失败记录 | `output/siglip_worker/failures/` |
| PID 身份 | `output/siglip_worker/worker.pid` |

成功结果记录告警、事件、相机、业务与处理时间、模型、预处理身份及向量。`image_sha256` 对应原 JPEG，`inference_input_sha256` 对应逐行有效 RGB（每行 672 字节，共 150528 字节，排除 768 字节步幅中的填充）。旧版此项取 PNG 哈希，跨版本用原图及向量对照。

提交顺序为：临时文件写入并 fsync → 同目录原子提交且拒绝覆盖 → fsync 目录 → 全部成功后 AckSync。重投时优先检查已提交结果；即使原 JPEG 已清理，也可确认已经成功处理的消息。失败记录成功归档后才 Term；写盘失败时停止消费并故障退出。推理超时、PTS 不匹配、额外输出或 bus ERROR 不应当作成功，应在修复条件后重启并由 durable 重投。

容量检查：

```bash
du -sh output/siglip_worker/outbox output/siglip_worker/failures
df -h .
tail -n 60 output/siglip_worker/worker.log
```

Worker 不自动删除业务结果，也不自动重置 consumer。容量不足时先停止 Worker，导出并核对所需结果，再由操作人员按实际保留要求清理。清理已确认结果后，本地幂等证据也随之消失。

### 7.5 板端构建与测试命令

```bash
cd /mnt/workspace/1028pipeline_fix_and_service_embed_test/ai-box_stream_pipeline
AIBOX_ROOT="$PWD" NPROC=3 bash scripts/board_build_unified.sh
AIBOX_ROOT=/mnt/workspace/0924/aibox_pipeline bash scripts/siglip/run_board_tests.sh
```

注意：两个命令的 `AIBOX_ROOT` 分别指源码构建目录和运行依赖目录。`BUILD_TESTING` 默认 OFF，正式构建固定 OFF；独立测试显式 ON，使用 `build-review-siglip`。测试包含 JSON/PTS/坏 JPEG/outbox 合约、预处理对照、隔离 NATS + mock RPC、消息重试/幂等、停机积压、同图多告警、坏消息归档及写权限故障恢复。隔离服务器只监听 `127.0.0.1:45223`，不使用生产上传 subject；测试前确认端口空闲。

### 7.6 已完成验证与仍需区分的结论

2026-10-29 记录：统一构建的 4 项 CTest、正式构建、隔离消费与恢复测试通过；移除固定自检三件套后，配置检查和空闲启动成功。端口 8555 被占用时，标注 RTSP 启动失败且不输出 `PIPELINE_READY`。2026-10-28 五图对照记录 RGB 最大逐通道差 1、native U16 相对对应 RGB 量化值最大差 257、向量余弦最低 0.999876。历史 12 路 CNN 并行测试中，HTP 0/1 各 60 次推理的 P95 约 43.9/43.3 ms；CNN 约运行 30 分钟、Worker 空闲常驻超过 10 分钟未观察到致命错误。以上均是指定测试条件下的结果，不构成所有生产负载的性能保证。

当时已核验真实 data_manager 的 `alarm.list` 与 `media.get_meta` 只读 RPC，但没有新的生产 `alarm_ready`，已有 ready 告警的原图也已清理。因此“真实工厂告警 → 抓拍 → 微服务 ready → Worker outbox → 平台展示”不能标记为已完整验收；本期也未接入云端 embedding 上传。此处保留为历史验收边界，不要求保留旧的未结案诊断工具。
