# AdaFace 同进程无共享槽池实施方案

**目标**　复用 SCRFD 同帧 NV12 和五点，在 CNN 进程内用现有 GPU 核对齐，在 HTP1 执行 AdaFace。每个处理结果输出可关联到原始采样帧的 512 维归一化特征。播放独立前进。

**实现边界**　保留现有解码、PPE、Light、ByteTrack、SCRFD、打码和 WebRTC 拓扑，保持现有分组、HTP 分配和 TXT 配置。OSNet 继续使用 `[osnet] enabled=0`。Gallery、人脸与人体轨迹关联、3DMM 姿态、跨摄像头身份匹配属于后续工作。

**参考**　历史外部资料 `face_reid_pipeline.pdf` 第 2–6 页讨论分支、缓冲寿命和裁剪，第 10–12 页给出 Qualcomm 级联示例，第 14–20 页讨论帧关联、Best Face 和端云分工。Qualcomm 示例使用 `tee`、推理分支及 metadata 合流。当时计划保留项目里的 SCRFD 和 AdaFace 提取模型，异步交付结果。 [Qualcomm 人脸识别示例](https://docs.qualcomm.com/doc/80-70033-50/topic/gst-ai-face-recognition.html) · [项目当前 Face/ReID 架构](../../architecture/face_reid.md)

## 现有证据和工作区状态

| 证据 | 可用于本次的结论 |
| --- | --- |
| 交接截图中的 165 板单路无槽探针 | `cam-005` 实际到帧约 11.34 FPS。同样的 92 帧，两版视频支路均收到 92 帧、完成 33 次 AdaFace、队列溢出和忙时丢弃均为 0。33 组同帧特征逐元素一致。从取帧到特征返回 P95 为共享 14 槽 37 ms、无槽 40 ms。无槽版观测到每脸一次 75,264 B 的 HTP 输入拷贝。 |
| 工作区同进程草案 | `InlineAdaFace` 仍分配 14 个 RPC DMA-BUF，用 `RegisterSharedInputs()` 和 `ExecuteSharedInput()`。`adaface-metadata` 信号、独立 `appsrc → tee → queue` 和帧标识已经存在。TXT 当前未显式指定 AdaFace mode，监督器默认仍为 `worker`。 |
| PDF 的 7 路吞吐和约 0.2 ms CPU 仿射 | 可做实验假设。当前应按 165 板、实际摄像头到帧率和当前 PPE / Light 并发实测。截图中的单路探针也只覆盖单路输出。 |

首版选择**保留 GPU 仿射，去掉 AdaFace 共享张量槽池**。这是交接里已有同帧特征对照的组合。CPU 仿射也可接相同接口，留到 GPU 成本确实影响本项目的播放或资源时再做对照。

本轮追加多脸要求。同一场采样中，所有通过几何门槛的人脸都进入该帧的推理任务，保持原始人脸索引。以采样帧为单位控制积压。一个批次执行时最多暂存下一批已对齐的人脸张量，满时跳过下一采样机会。现场前两路使用 `cam-001 → rtsp://192.168.50.140:8556/cam-022`、`cam-002 → rtsp://192.168.50.140:8556/cam-023`，核对 Live View 原始流和推理取流均已生效。

## 三项参考如何落地

| 参考建议 | 本项目的实现 | 主要落点 |
| --- | --- | --- |
| `tee` 分支和 metadata 串联 | 从 SCRFD 检测任务取得同帧 NV12 和五点。处理完的特征从独立的 metadata 分支发布，主视频不等 AdaFace。 | `gstfaceinfer_fastpath.cpp`、`GstPipelineBuilder.cpp` |
| 独立预处理接 QNN | 在 `plugins/adaface` 复用现有 OpenCL 五点逆仿射、NV12→BGR、归一化和 U16 量化，写到一块可复用的输出缓冲。QNN RAW 输入在 HTP1 串行执行。 | `AdaFaceProducer.cpp`、`adaface_preprocess.cl`、`InlineAdaFace.cpp`、`arcface_infer/QnnInferencer.cpp` |
| 人脸预检 | 每个达到采样间隔的 SCRFD 帧，先筛置信度、原图脸高、关键点合法性与几何退化，再处理本帧所有合格人脸。 | `plugins/adaface` 的候选筛选，由 SCRFD 完成检测时调用 |

## 1. 替换同进程推理和缓冲管理

- [ ] 在 `plugins/adaface/InlineAdaFace.{hpp,cpp}` 中把 14 槽改成可复用的 GPU 暂存，并让单个 HTP 后台线程每次消费一个采样帧的合格人脸。GPU 完成对齐后，每张输入通过 OpenCL 读回写入普通主机内存。主机张量在 QNN 同步调用返回前保持有效，原 NV12 在最后一次仿射完成后即可归还。同进程 QNN 使用 RAW client buffer，旧独立进程路径用于 A/B 对照。
- [ ] 在 `plugins/adaface/AdaFaceProducer.{hpp,cpp}` 复用 `adaface_preprocess.cl`。给内部预处理提供写到已有 `cl_mem` 的入口。整个模型输入保持原生 `[1,112,112,3]`、BGR NHWC U16、75,264 B，五点模板、NV12 色彩转换、黑边和量化参数与现有核一致。帧任务负责 NV12 的 Y/UV 偏移和步长，尺寸按原图坐标验证。
- [ ] 在 `plugins/qtifaceinfer/arcface_infer/QnnInferencer.{hpp,cpp}` 增加或复用一个接受整块原生张量的 RAW 执行入口。例如 `ExecuteNativeInput(const void*, size_t)` 从图描述复制单个输入 tensor 描述，绑定当次 `QNN_TENSORMEMTYPE_RAW` client buffer，同步执行。输入容量必须严格匹配，检查 QNN 的 rank、NHWC、U16、scale/offset 及 512 维输出。当前给 ArcFace 用的 `Execute(const float*, size_t)` 会先复制到包装层 `input_buf`，旧接口继续服务旧调用。用板端追踪分别统计应用包装层和 HTP 后端拷贝，目标是复现截图观测的后端单次输入拷贝。
- [ ] 用 GPU 事件或现有命令队列同步确定写入完成，把输出交给常规 QNN client buffer。只在主机可读映射的有效期内调用 QNN，确认 CPU/GPU 可见性，结束映射后才开始下一次 GPU 写。GPU 执行状态不明时先让当前读写完成或停用此支路，避免提前回收 NV12 或复用张量。
- [ ] 在 `tools/rtsp_supervisor.py` 和 `config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt` 通过 `[adaface] mode=in_process` 选择无槽实现。仅旧 `mode=worker` 校验并传递 `slots=14`。`enabled=0` 用于同负载基线。`sample_interval_ms=200`、`device_id=1` 维持首测设置。更新 `tests/test_rtsp_adaface_worker.py`，检查同进程模式只启动 CNN 而无单独 AdaFace Worker，OSNet 关闭后无 ReID Worker。BIN 已实际存放在工作区 `data/models/face/adaface_ir50_w8a16_qcs9075_nhwc.bin`。

## 2. 接入同帧输入和异步 metadata

- [ ] 在 `plugins/qtifaceinfer/gst_plugin/gstfaceinfer_fastpath.cpp` 的 `face_infer_fn()` 中使用当前 `TaskRecord`、当前 SCRFD 结果与现有线性 NV12 检测槽。GPU 对齐仍在 SCRFD 后台任务持有该槽期间执行。只有 GPU 读完后才能让 `face_worker.hpp` 的现有守卫归还 NV12。HTP 线程只持有小张量和结果上下文，无需延长原帧槽寿命。现有 SCRFD 的解码帧到检测槽复制照常发生，AdaFace 不另外复制整帧。
- [ ] 用现有 `adaface-metadata` 信号和 `src/pipeline/GstPipelineBuilder.cpp` 的 `AttachAdaFaceMetadata()` 发布 metadata-only `GstBuffer`。保留 `camera_id`、源 `frame_id`、源 PTS、`face_index` 以及 `caps_gen/stream_gen`，结果携带一张脸的框、五点和 512 个有限、L2 归一化的 float。按原始 SCRFD 输出列表保留 `face_index`。异步消费者按这些字段关联结果。现有播放上的可视人脸框有独立时序，可能来自之前的检测帧。
- [ ] 给 metadata 出口保留有界、非阻塞的 `appsrc → tee → queue`。用短下游泄漏队列限制结果积压，由消费者或探针读取，识别结果无需合回播放时间线。QNN 初始化失败、关停、相机重连或 caps 切换时，验证作废过期结果、后台线程退出后再销毁资源，视频仍可继续。
- [ ] 首版沿用 SCRFD 已有每路只保留最新帧的邮箱，AdaFace 发现推理忙就跳过此次候选，并分相机记录原因。若 12 路验证出现持续抢不到推理机会，再加按相机只保留一个最新候选的轮询。此时必须提供明确的原帧租约及全局上限，候选被替换、过期或取消时立即归还。避免用一个深队列长期持有解码帧或检测槽。

## 3. 增加首版 Best Face 筛选与计数

- [ ] 筛选放在预处理之前。延用 SCRFD 置信度设置，首轮按原图脸高 40 px、眼距 10 px、五点有效及矩阵可用性的条件筛选。按原始索引提交所有合格脸。开启 `AIBOX_ADAFACE_PRECHECK_TRACE=1` 时记录侧脸指标、拟合误差、覆盖率、曝光和清晰度，用 165 板实际素材判断像素门槛。
- [ ] SCRFD 的五点可做合法性和几何筛选。PDF 的精确偏航角门槛和每条轨迹历史最高分依赖姿态估计或同帧 ByteTrack 关联。先验证这两项输入的可用性，再为后续轨迹筛选定义接口。门控结果只决定是否提取 AdaFace 特征，打码和 PPE/Light 按现有规则运行。

## 4. 165 板验收

1. 在本地改代码后同步到 `/mnt/workspace/1202device_master/ai-box_stream_pipeline`，用 `scripts/board_build_unified.sh` 对应入口编译 CNN 与 `qtifaceinfer`。核对运行的插件、SCRFD OpenCL 核、模型 BIN 和 HTP1 设备号。开发测试使用独立运行目录。
2. **单路对照**　按相机、帧号、PTS 和人脸索引逐项比较 512 维输出，检查结果数量、规范化和一致性。交替输入两帧有不同人脸的样本，并覆盖同一帧至少三张合格脸、夹一张不合格脸的情况。比较预处理成功日志和 metadata 输出，核对同帧人脸索引、顺序、重复值和漏回。记录 OpenCL 读回与 HTP 输入拷贝。
3. **实际帧率 12 路联测**　同一组来源、相同播放客户端与观察窗口做 AdaFace 关／开对照。PPE、Light、SCRFD 和现有 SigLIP2 配置随两组一致运行，OSNet 始终关闭。逐路记录视频输入、编码输出、浏览器解码 FPS、冻结次数与最长间隔。识别记录合格候选、完成、跳过和逐路完成率，特征延迟记录 P50/P95/P99。同步观察 CPU、GPU、HTP 和队列占用，区分采样跳过、识别丢弃、编码少帧和网络丢包。
4. **时序与恢复**　人为延长 AdaFace 执行，检查视频仍推进且没有多余原帧被长期持有。覆盖无脸、候选不合格、相机重连与运行停止，核对无旧帧特征错配。测试结束确认临时进程退出、板端服务状态；若测试需要占用正式解码资源，安排测试窗口并在结束时恢复服务。
5. **交付判断**　单路一致性和关停测试通过，且 12 路对照没有新增持续卡顿、没有长期饥饿的摄像头，再将无槽版作为后续同步默认模式。若有退化，先用关／开和逐路指标定位开销，旧 Worker 仍可作为回退。截图中的 40 ms 仅作为单路取帧到结果基线，多路以本轮同负载实测为准。

本文件记录实施和验收要求。板端编译、取流和时序结果以对应的实测记录为准。
