# 165 板四类 YOLOX 直连与 SigLIP2 图像预处理

2026-12-23，在 `/home/ubuntu/yx-direct.j8reDPb4` 隔离编译与测试。正式服务进入测试前为 inactive。未更换正式目录、模型、系统插件或主码流配置。构建入口为 `bash scripts/board_build_unified.sh`，对照基线为本次修改前的本地工作区。仅同步编译依赖和测试工具，模型由板端正式目录复制到独立目录。

## 四类 YOLOX

[构图](../../src/pipeline/GstPipelineBuilder.cpp) 保留旧 BIN 训练时的左上 letterbox、640×640、BGR、NHWC、U16、GLES 和原阈值。只对 Light 和四类 PPE 取消 converter src 的逐帧 CPU 读写。要求输入 scale 约为 1/257 且 offset 为 0。旧 FastCV 需要额外换色和范围扩展，直连时拒绝该引擎。历史五类头的居中处理独立保留。未变动 MOT17、Tracker、ReID。新模型的居中训练规则保持不变。

| 板端 BIN | SHA-256 |
|---|---|
| Light 1121 | `ef4ea117ad16d337707b1445ce4c750b7a42d8264f04a45f84bfe10e2effa76e` |
| PPE 1123 | `af100f47dfb8040c9dc7b0bda74e7385ecf8fcbfb4a018929736491f7e952349` |

### 同帧回归

使用 11 月 26 日 Light 测试清单的 230 张 1920×1080 工厂图片，逐张核实源图 SHA-256。PPE 取 11 月 28 日同路径的工厂标注。统一转为 BT.601 NV12，隔离工具用板端官方 GLES 与 qtimlqnn、HTP 0，在相同输入上分别复现原逐像素查表与 114 补边、直接送入原生 U16 两种路径。原图有效区域 640×360，直连时实测底部填充值为 0。对应硬件输出 FLOAT32 [1,8400,9]。

| 指标 | Light 原 | Light 直连 | PPE 原 | PPE 直连 |
|---|---:|---:|---:|---:|
| AP50 | 81.297% | 81.294% | 84.531% | 84.509% |
| AP50–95 | 52.168% | 52.025% | 60.938% | 60.878% |
| 正检 | 6920 | 6920 | 2634 | 2633 |
| 误检 | 1908 | 1914 | 110 | 110 |
| 漏检 | 976 | 976 | 771 | 772 |

使用板端输出在主机算分。类别取最大概率，得分乘 objectness，AP 候选下限 0.01，COCOeval 评估。正检、误检、漏检按 IoU 0.50 匹配，Light 和 PPE 分别按公开阈值 0.25、0.70，NMS 0.65、0.45。Light 的 green 多 5 个误检、none 多 1 个误检。PPE 的 white_cloth 多漏 1 个框。human 两组均为 953 正检、37 误检、188 漏检。无 gesture 标注，无法评估该类召回。样本用于同场景对照，未证明独立场景泛化。

四组各 230 帧都核对了 PTS 和 converter src 至 QNN sink 的同一 GstMemory、DMA-BUF 类型和 2457600 字节大小。抽查前三帧设备、inode、offset 和补边。输入 NV12 两平面步幅 1920，UV 偏移 1920×1088。另通过 300 帧双步幅、11 次 flush 测试。这里能确认 GStreamer 边界共享，未在本轮插桩验证 HTP 内部的 RAW/MEMHANDLE 提交和驱动复制。

### 十路实流

采用独立 NATS、回环标注 RTSP 端口 18555 和两个单模型快照。按板端 cam-001 至 cam-010 的现有映射取流，输入均为 H.264 1080p 20 FPS。每轮只运行一个模型，6+4 分组，两个 HTP 的 SDK burst 均需确认 setPowerConfig 返回 0。通过 ffprobe 并发接收十路标注视频包，按单调时钟计数，丢弃前 3 秒。A/B 每路约采样 18 秒，主进程 CPU 通过 /proc 采样 14 秒，100% 代表一个逻辑核。同一批循环视频先后运行，起点与关键帧时序不同。

| 指标 | Light 原 | Light 直连 | PPE 原 | PPE 直连 |
|---|---:|---:|---:|---:|
| 标注流合计 FPS | 128.44 | 145.12 | 135.45 | 141.33 |
| 主进程 CPU | 281.3% | 283.3% | 262.8% | 264.3% |
| 最大收包间隔 ms | 1200.3 | 1249.7 | 1000.7 | 1300.0 |
| 非递增 PTS 计数 | 0 | 0 | 0 | 0 |
| 事件发布失败 | 0 | 0 | 0 | 0 |

| 标注流 FPS | Light 原 | Light 直连 | PPE 原 | PPE 直连 |
|---|---:|---:|---:|---:|
| cam-001 | 11.664 | 10.000 | 12.111 | 13.296 |
| cam-002 | 11.594 | 11.846 | 12.007 | 12.425 |
| cam-003 | 11.382 | 12.283 | 12.051 | 13.115 |
| cam-004 | 11.656 | 12.834 | 11.533 | 12.354 |
| cam-005 | 11.335 | 12.114 | 11.580 | 12.572 |
| cam-006 | 10.958 | 11.845 | 11.146 | 11.854 |
| cam-007 | 17.259 | 18.848 | 17.820 | 19.119 |
| cam-008 | 9.711 | 19.487 | 13.731 | 19.667 |
| cam-009 | 15.469 | 16.423 | 15.377 | 15.926 |
| cam-010 | 17.414 | 19.438 | 18.095 | 10.998 |

四轮均达到 PIPELINE_READY，十路标注都能拉到。顺序为原 Light、直连 Light、直连 PPE、原 PPE。直连版吞吐在本轮分别高 13.0% 和 4.3%，主进程总 CPU 未见下降。独立的首轮直连采样约 20 秒，合计分别为 142.81 和 149.33 FPS。每路实际帧率受分组、丢帧策略、流起点与收包抖动影响，尚未达到持续每路 15 FPS。直连 Light 的 cam-001 和直连 PPE 的 cam-010 分别出现约 1.25 秒和 1.30 秒的接收空档，原版两轮最长间隔均出现在 cam-008。日志有再次请求关键帧的记录，尚未定位空档原因。

## SigLIP2

[图像预处理](../../src/siglip_worker/ImagePreprocess.cpp) 复用横向 RGB 三通道的滤波权重，保留双线性逐通道累加顺序和两次舍入。纵向缩放直接写入带 GstVideoMeta 的 RGB DMA-BUF。[推理入口](../../src/siglip_worker/SiglipPipelineBuilder.cpp) 接收缓冲区所有权，交给 appsrc 和官方 converter。去掉中间 PNG 编解码、videoconvert、qtivtransform 和图像 appsrc 二次填充。保留输入 JPEG 解码、场景 NV12 快照、CPU 色转和双线性缩放。后处理仍使用原 768 维向量。告警哈希定义见 [数据契约](../architecture/data_contracts.md)。

板上直接包装普通 RGB 内存会触发 GLES 无 FD 错误。224×224 的有效行宽为 672 字节，直接以该步幅提交 DMA 图像时曾出现错误向量。768 和 960 字节步幅都与基线逐值一致，选用 768。GstMemory 结束写映射后才移交推理，行尾对齐区不参与哈希。

12 张 1080p 工厂 JPEG，HTP 1，同一 image_encoder.bin，同样的 RelWithDebInfo 核心库与 -O2 测试入口。各跑 72 次，首轮 12 次预热，余下 60 次统计。从内存 JPEG 开始计时，包含解码、缩放、哈希，端到端到收到对应 PTS 的向量为止，不含网络或磁盘读取。

| 毫秒 | 原版 P50 | 新版 P50 | 原版 P95 | 新版 P95 |
|---|---:|---:|---:|---:|
| 图像准备 | 58.92 | 36.02 | 59.91 | 36.51 |
| JPEG 至向量 | 84.87 | 56.52 | 90.00 | 58.72 |

同优化级别的 72×768 个输出逐值一致。独立图像探针验证 12 张图的有效像素、哈希、RGB→U16 与向量。相对 pixel×257 最大差值为 257，符合既有容差。复测应统一编译优化级别。隔离场景服务用单路 RTSP、非全帧 ROI、原图文模型，文本初始化成功并收到 18 次评分，未接正式规则和告警服务。未评估完整生产告警链路。

### 复验入口

- `bash scripts/start_all/start_rtsp.sh --check` 检查配置。板端构建后核对 `[YOLOX_INPUT]` 中的 `probe=off`、`[PIPELINE_READY]`、各相机终端检测与实收标注流。
- 开启 BUILD_TESTING。运行 `light_postprocess_test`、`ppe_gesture_postprocess_test`、`siglip_worker_core_test` 和 `ppe_gles_input_test --gles`。
- 使用 [SigLIP2 对照工具](../../tests/siglip_worker/verify_image_preprocess.py) 和 `siglip_preprocess_probe`，检查原始 RGB、实际 converter U16 和经项目后处理得到的向量。使用真实 DMA heap 和板端 QTI 插件。
