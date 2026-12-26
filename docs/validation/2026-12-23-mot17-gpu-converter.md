# MOT17 GPU 预处理、逐帧合帧修复与 165 正式验收

2026-12-23，165 板正式服务 `aibox-pipeline.service` 切换到 `aiboxmot17converter → qtimlqnn → qtimlpostprocess_roi`。`aiboxmot17converter` 在 GPU 上生成 MOT17 输入，原系统 `qtimlqnn` 继续以 `RAW` 提交，两个检测组共用 HTP 0 和应用层 QNN SDK `burst`。常态运行 `run-zvgrbs05` 的十路标注 RTSP 合计 **106.85 FPS**，最长帧间隔 **140.0 ms**。服务验收结束时为 `ready`，临时计时探针已移除。

## 改动范围与输入契约

| 环节 | 实现 |
|---|---|
| 配置与构建 | MOT17 的模型和算法快照均选择 `aiboxmot17converter`。`GstPipelineBuilder` 校验全帧、batch 1 及输入量化契约，移除原 MOT17 CPU probe。板端统一构建入口包含新插件及 factory 检查。 |
| GPU 预处理 | 高通 GLES 从 FD 支持的 NV12 生成等比缩放、左上对齐的 RGB8 中间图。OpenCL 按 RGB 通道查找归一化和量化表，将有效像素及像素值 114 对应的填充码写入最终 U16 DMA-BUF。查找表在初始化时生成。 |
| QNN 与后处理 | 输入 `images` 为 RGB NHWC U16 `[1,608,1088,3]`，scale 为 `0.00007260096026584506`、offset 为 `-29172`。系统 `qtimlqnn` 返回 FLOAT32 `[1,13566,6]`，沿用 `yolox-s-tracker-mot17` 网格解码、NMS 与坐标回映射。 |
| 帧配对与后续 | 每帧生成一条完整序列，保留缓冲区时间戳和有效图像区域。同步 `qtimetamux` 将检测结果合回原帧。ByteTrack、ReID、人脸分支与标注流程沿用原策略。 |

实现入口见 [GPU 转换器](../../plugins/aiboxmot17converter/converter.cpp)、[量化参考](../../include/aibox/pipeline/Mot17Input.hpp)、[构图器](../../src/pipeline/GstPipelineBuilder.cpp)、[模型配置](../../config_snapshots/unified_rtsp/models/human.txt)、[算法配置](../../config_snapshots/unified_rtsp/algorithms/human.txt) 和 [板端构建入口](../../scripts/board_build_unified.sh)。

## 踩坑与定位

1. 首版把 `sequence-index` 当成跨帧计数，在 `sequence-num-entries=1` 时发出了 `1/1、2/1、3/1…`。后处理将这两个字段转发给 `qtimetamux`。只有索引等于条目数时，合帧器才把这一帧的元数据视为完整，并按时间戳配对。改动后每帧都发 `1/1`，原帧标识继续由视频旁路携带。
2. 在 165 使用板载 `qtimetamux` 做三帧软件输入对照。连续 `1/1` 的三帧均在 1 ms 内通过。改为 `1/1、2/1、3/1` 后，第 2 帧约 790 ms 才输出，日志出现等待元数据超时。正式构图的同步合帧配置额外允许等待 2 秒。推理和视频旁路的非丢弃队列积压后，反压传回 TimeMux，`latest` 槽位继续以新帧覆盖旧帧。
3. 首次十路 A/B 的输入均约 20 FPS/路。GPU 版的单帧转换均值从 12.19 ms 降到 2.73 ms，标注输出却从 85.57 FPS 降到 21.03 FPS，超过 500 ms 的出帧间隔从 0 次增到 580 次。这组数据用于定位合帧和队列问题。单帧张量一致性测试未覆盖连续多帧合帧。修复前后均在同条件下重测了十路实流。
4. 正式服务运行时曾观察到 24 个编解码实例和内核 `too many sessions` 记录。此次切换及隔离 A/B 均先停 `aibox-pipeline.service` 并确认实例归零，未重启整板。

### 零拷贝的验证边界

在隔离环境中逐段核对了 GPU 写入的 DMA-BUF 原样到达系统 `qtimlqnn` 输入 pad。正式版沿用该路径，去掉逐帧 CPU 张量改写。系统 `qtimlqnn` 最终以 `RAW` 地址向 HTP 提交，该模式下 HTP 运行时内部是否搬运数据没有验证。

隔离原型另行验证了 QNN 注册同一 DMA-BUF 并以 `MEMHANDLE` 执行。使用 `QNN_MEM_TYPE_CUSTOM` 和 `QNN_HTP_MEM_SHARED_BUFFER`，用设备号、inode、offset 对照 GPU 写入、QNN 注册和执行。十路各取四个不同实流关键帧，分 6+4 两组回放，40 个 HTP 输出与 `RAW` 路径逐字节相同。四块缓冲区共注册四次、复用 36 次，最后全部注销。通用 `QNN_MEM_TYPE_DMA_BUF` 描述符在该隔离原型中触发进程崩溃。正式部署沿用原系统 QNN 插件和 `RAW`，共享句柄原型仅作为验证证据。

## 验收环境与结果

- 165 板、板端 `cam-001` 至 `cam-010`，对应 WSL `cam-052` 至 `cam-061`。输入 H.264 1920×1080，实收约 20 FPS/路。`cam-011`、`cam-012` 保留固定槽位并禁用，两个 TimeMux 检测组使用 HTP 0。
- 实流比较统一使用 `burst`，从实际 worker 日志核对 `[QNN SDK HTP] mode=burst device=0 core=0 setPowerConfig rc=0`。每轮预热 22 秒、采样 100 秒，并发实拉十路 `rtsp://127.0.0.1:8555/cam/cam-NNN` 正式标注流。隔离测量使用端口 18555。
- FPS 按采样窗口内收到的 H.264 视频访问单元计数。出帧间隔使用同一路相邻访问单元的单调时钟到达差，另统计超过 500 ms 的间隔。板内时延按同一相机、同一 PTS 配对解码器 `src` 和标注编码器 `src`，由短时计时探针采集。浏览器解码、播放缓冲及显示另需测量。
- 数值验证使用原 CPU probe 的量化参考。第 10 路 1080p 实拍帧输出的 **1,984,512** 个 U16 值全部一致，最大差为 0。另核对 1920×1080、1280×720、1280×960、768×1280 合成输入，匹配区域来自转换器元数据。单帧系统 `qtimlqnn` 输出 shape、dtype 和字节数均符合契约。

| 165 实流批次 | 十路输出 FPS | 板内 P95 时延 | 间隔 >500 ms | 最长间隔 |
|---|---:|---:|---:|---:|
| 原 CPU probe，首次对照 | 85.57 | 未采集 | 0 | 146.8 ms |
| 首版 GPU 转换器，首次对照 | 21.03 | 未采集 | 580 | 3401.6 ms |
| 修复前 GPU，带逐帧计时 A/B | 24.65 | 2375.7 ms | 479 | 3789.1 ms |
| 固定 `1/1` GPU，带逐帧计时 A/B | 107.44 | 511.2 ms | 0 | 131.5 ms |
| 正式计时 `run-0rqmbg1m` | 106.79 | 517.9 ms | 0 | 140.8 ms |
| 正式常态 `run-zvgrbs05` | **106.85** | 使用同产物的正式计时窗口 | **0** | **140.0 ms** |

常态窗口十路收到 10,685 帧。正式计时窗口匹配 10,673 帧，板内 P50、P95、最大值分别为 465.8、517.9、661.7 ms。两轮均未发现输出 PTS 倒退或 Pipeline 错误。

| 板端流 | 正式常态 FPS | 正式板内 P95 时延 | 正式常态最长间隔 |
|---|---:|---:|---:|
| cam-001 | 10.87 | 517.1 ms | 113.2 ms |
| cam-002 | 10.79 | 519.7 ms | 114.0 ms |
| cam-003 | 10.48 | 518.2 ms | 120.5 ms |
| cam-004 | 10.76 | 519.3 ms | 132.8 ms |
| cam-005 | 10.62 | 519.2 ms | 124.3 ms |
| cam-006 | 10.87 | 518.2 ms | 112.4 ms |
| cam-007 | 10.86 | 512.4 ms | 114.7 ms |
| cam-008 | 10.61 | 519.8 ms | 123.4 ms |
| cam-009 | 10.71 | 512.2 ms | 113.3 ms |
| cam-010 | 10.28 | 520.7 ms | 140.0 ms |

本次性能验收覆盖短时十路回放。长稳、浏览器呈现和逐帧 ReID 精度沿用各自验收入口。

## 复现、部署与回退

1. 在板端工作树运行统一构建入口 `bash scripts/board_build_unified.sh`。确认输出 `INSPECT_aiboxmot17converter=OK`。单独比对时，从工作树配置 `cmake -S plugins/aiboxmot17converter -B <隔离构建目录> -DAIBOX_MOT17_BOARD_CHECK=ON -DQTI_SOURCE_ROOT=<板端 QTI 头文件根目录>` 并构建。把 `GST_PLUGIN_PATH` 指向隔离产物，使用独立 `GST_REGISTRY`，运行 `aiboxmot17_compare <NV12 路径> 1920 1080`。省略 NV12 文件参数可运行默认合成输入。设置 `AIBOX_COMPARE_QNN_MODEL` 可附加系统 HTP 单帧检查。
2. 连续送入至少三帧，核对 converter 和后处理传递的每帧 `1/1`、时间戳与有效区域，再实查合帧出口。十路回放分别记录解码输入、converter/QNN/后处理输出、编码输出和实际 RTSP。如果单帧 stage 耗时下降而总吞吐下滑，优先检查 `qtimetamux` 的元数据等待和 TimeMux 的帧覆盖。
3. 正式切换只更新 `/opt/aibox/pipeline` 下的 `build_unified/aibox_stream_pipeline_demo`、`runtime_plugins/libgstaiboxmot17converter.so`、`config_snapshots/unified_rtsp/models/human.txt` 和 `config_snapshots/unified_rtsp/algorithms/human.txt`。保留 `50-qnn-sdk.conf` 的 `burst` 设置。停服务确认 VPU 释放，检查快照后启动。通过当前 run 的生成配置、实际进程 `/proc/<pid>/maps`、HTP 日志及十路拉流核对生效版本。采样完成后撤除临时计时配置并复启确认常态输出。 [正式启停与档位](../architecture/runtime_lifecycle.md#2-统一-rtsp-启停)
4. 回退时先停服务并确认实例退出。按当次备份的 `SHA256SUMS` 核对并同步恢复旧二进制和两份 `human.txt`，移除本次新增的 converter 文件，再执行配置检查并启动正式服务。旧快照的 converter 为 `qtimlvconverter`，旧二进制包含 MOT17 CPU probe，两者应配套恢复。相机地址、固定槽位和业务图库可随原正式配置继续使用。

| 正式产物 | SHA-256 |
|---|---|
| `aibox_stream_pipeline_demo` | `94af1fba0be3bf21169f55e5fad6a0bde670d0ee4a10f43545596ad573d1c72c` |
| `libgstaiboxmot17converter.so` | `003d113b1fabfe46af7cc170d4c622e28caa8ddfbc19f2039f724dd7c92b15a6` |
| `bytetrack_s_mot17_w8a16_qcs9075_nhwc.bin` | `26f28092ebf954d7283020e33724f734eb6b2690e80d522b80201c504cf8086b` |

板端证据根目录为 `/mnt/workspace/aiboxmot17-gpu.CkGbLMZL`。仓库内的表格和配置契约保留了主要结论，板端文件用于复核明细。

| 相对于板端证据根目录 | 内容 |
|---|---|
| `cam10.nv12`、`htp-shared/ten-cache-results.log` | 数值比对使用的第 10 路帧和 `MEMHANDLE` 缓冲区复用结果 |
| `live-burst/cpu/metrics.json`、`live-burst/gpu/metrics.json` | 首轮旧 CPU probe 和故障 GPU 对照 |
| `fixed-check/live-burst/results.txt` | `1/1` 修复前后十路 A/B、逐路时延和帧间隔 |
| `fixed-check/production-cutover/cutover.log`、`results.txt` | 正式切换过程与逐路汇总。两轮原始帧计数分别位于同目录的 `production-timed/` 和 `production-steady/`。 |
| `fixed-check/production-cutover/backup/` | 切换时保留的旧二进制、模型配置、算法配置和摘要，恢复前核对文件仍在且摘要匹配 |
