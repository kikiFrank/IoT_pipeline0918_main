# 模型接入、预处理与 QNN/GStreamer 故障档案

> 本仓库历史案例：2026-10-29 至 11-03 的 PPE、Andon V2/V3、1stage Andon、Raisehands 及问题记录，原文已在整理后删除；旧仓库案例来自 `IoT_pipeline_0918` 的 QNN、GStreamer/Builder 排障。历史实验结论须结合当前代码与实际板端再次核实。

当前统一 PPE 1123 和 Light 1121 的模型描述、阈值及标签见 [数据契约](../architecture/data_contracts.md)。以下旧模型记录及配置随对应历史验收阅读。

## 1. 更换模型先锁定六层契约

1. **模型文件**：SHA256、QAIRT/QNN 版本、Backend 和 SoC/HTP 能力。
2. **输入边界**：名称、dtype（UINT16 不等于 UFIXED16 语义）、layout、shape、scale/offset、RGB/BGR 与数值范围。
3. **几何预处理**：ROI、resize、centre/左上、pad 值、颜色空间、stride、内存类型；离线训练/校准/板端必须逐像素对照。
4. **输出边界**：shape、dtype、输出行/列语义、量化参数、postprocess 适配和类别顺序。
5. **Pipeline 元数据**：GstMeta 的存活、ROI parent-id、sequence-index、框坐标回映射和边缘值处理。
6. **业务输出**：画面、appsink、`detection.frame` 消息分别验收；画面有颜色标签不能证明 NATS 已携带该分类属性。

**本轮实测接口（特定版本）**：

| 模型/链路 | 记录中的接口或验证 | 不应误推断的内容 |
|---|---|---|
| PPE YOLOX | QNN 下游 `output` 为 FLOAT32 `[1,8400,8]`、268800 B；官方 converter U16 输入 `[1,640,640,3]` 2457600 B | converter meta 中默认 qscale/qoffset **不**代表实际模型量化值；本轮未测离线-板端精度差 |
| 两阶段灯具 YOLOX（修复版） | 输入 U16 NHWC `[1,640,640,3]`，输出 U16 `[1,8400,6]`；输出量化 scale=0.015625、offset=-4096 | 不是一般 YOLOX 输出契约；NMS/后处理依赖“已解码 cxcywh/objectness/类别概率”语义 |
| 灯色 MobileNetV3 | RGB 128×128 U16 量化输入，实际标签分类输出 8 个有限 FLOAT32 logits | 不能只换 bin 却沿用旧 V2 的 model_id 分支或未经验证的 mean/sigma |
| 1stage Andon | 八类输出，合成后处理测试覆盖 `[1,8400,13]` 与八类别映射 | 实流只见 Green/None/Red 等，未覆盖全八类业务精度 |
| Raisehands MobileNetV3 | 128×128 RGB/ImageNet 量化；QNN 后 FLOAT32 `[1,2]`、8 B | 无人工标注集级联精度验证；不是已完成 Gesture 告警规则 |
| SigLIP2 Image Encoder | UINT16 NHWC `[1,224,224,3]`，输出 UINT16 `[1,768]`；输出 scale≈1.1150148566e-5、offset=-15780 | W8A16 的内部算子量化不等于插件边界数据类型；见文档 03 |

## 2. 真实踩坑、根因与正确处理

### Light 资产版本核对

`data/models/light1121/yolox_s_light_w8a16.bin` 与 1126 Light 交付 BIN 的 SHA-256 同为 `ef4ea117ad16d337707b1445ce4c750b7a42d8264f04a45f84bfe10e2effa76e`。1121 是沿用的目录及模块名。同目录 JSON 描述旧 BIN（哈希前缀 `f5dae94b`），输出 offset 为 `-1348`。匹配上述 1126 指纹的 context 原生输出为 `scale≈0.01660181582, offset=-3855`。仅对该原生定点输出使用 `real=(q-3855)×scale`，已反量化的 FLOAT32 不再转换。换包后重新核对 BIN、交付 JSON、context 和运行时元数据。见[直连验收](../validation/2026-12-23-yolox-direct-siglip.md)。

### YOLO26s 上板无框的排查顺序

用同一真实帧和同一 BIN 对照可出框的离线输入与 converter 输出，检查 RGB、居中补边 114、布局、dtype 和值域。历史 10 类模型在 QCS9075 的 GLES → FP16 路径已得到 [0,1]，再设 `sigma=255` 导致最大值约为 1/255，清空该项后恢复。其他路径先实测。再用 plan dump 核对实际模型和后处理，旧 YAML 可能仍写 E2E。

| 该次导出 | 输出 | 解码要点 |
|---|---|---|
| YOLO26s E2E | `[1,300,6]` | 按行读 xyxy、置信度、类别。图内 TopK 不代表做过 NMS |
| YOLO26s No-E2E | `[1,14,8400]` | 按通道读已解码 cxcywh 和 10 类分数，取最大分数，转 xyxy 后逐类 NMS，再还原原图坐标 |
| YOLOX Light | `[1,8400,9]` | 按行读 cxcywh、objectness、4 类分数，取 objectness × 最大类分数 |

该 [No-E2E 模块](../../plugins/mlpostprocess_roi/modules/object-detection/ml-postprocess-yolo26-noe2e.cc) 直接读 FP16，原生紧凑输出 235200 字节，工具默认 FP32 文件为 470400 字节。换后端先核对实际元素宽度。

| 故障特征 / 实际现象 | 原因或已观察到的边界 | 采取的处理、回归和未解决事项 |
|---|---|---|
| PPE `gst_util_fraction_multiply: assertion 'a_d != 0' failed` | 正面积浮点框转整数 ROI 后高度可能为 0；overlay 算宽高比时除零 | 在 **overlay sink 整数 ROI 边界**丢弃 `w==0 || h==0` 元数据，centre2/centre3 四路复测通过；仅加 confidence 不能代替此检查 |
| PPE 同一个 Human 多框 | 把置信度设为 0.05 后重复框 IoU≈0.50–0.64；原 NMS=0.65 不抑制 | 该 PPE 场景设 NMS=0.45；cam-004 的 209 帧每帧 Human=1、衣服=1、其中 186 帧帽=1；**不是**生产阈值标定或每人强制三框 |
| 灯色 GLES mean/sigma 导致 U16 数值与预期不符 | 历史探针 `mean=0,sigma=0.5` 白色约 16448，而简单一次变换的推导约 32768；具体 SDK 内部变换次数未证实 | 官方 converter 只处理缩放/ROI/DMA，保留 in-place `EncodeColorInputInPlace` 数值编码；FCV init 失败，OCV 段错误（特定板端） |
| 分类器只收到第一个 ROI | `roi-batch-non-cumulative` 将同一帧 ROI 数限制到模型 batch=1 | 第二 stage 改 `roi-batch-cumulative`，保持 parent-id/sequence metadata；零、单、多 ROI 的 `rois == classified` 通过 |
| MobileNetV3 替换后处理没有执行正确编码 | 旧适配仅根据 `model_id=mobilenet_v2_color_w8a16` 选择编码 | 改按 `preprocess=color_rgb_imagenet_quantized` 触发，仍验证 shape、通道、量化参数；**不能推广到所有 V3** |
| 官方 `mobilenet-softmax` 置信度阈值单位不一致 | 当前代码使用 `confidence_thresh=0`，按输出排序保留 Top1 | 非零阈值未验收，后续应专项构造边界 logits 验证；不得宣称已解决所有阈值行为 |
| Windows CRLF 导致 `GstStructure` 名称错误 | 标签行尾 `\r` 混入名称 | 标签文件 LF 化后四路验证通过，生成 labels 时增加换行格式检查 |
| DMA-BUF/overlay 画框异常（旧） | 在 tee 多引用后尝试可写，或 `make_writable` 导致特定内存路径变化 | 保留 DMA-BUF 类型、stride、refcount 与 overlay 相对 tee 位置；**不是**全局禁止 `make_writable` |
| `qtimlpostprocess_roi` 创建失败 / 插件版本错乱（旧） | 搜索路径和 registry 混用、多份同名 Gst factory | `gst-inspect-1.0` / `GST_PLUGIN_PATH` / 构建 ABI 核查，A/B 使用隔离 registry 与工厂路径，勿无条件清缓存 |
| QNN UINT16 → GLES `EGL_BAD_ALLOC(3009)`（旧） | 当时模型触发 BGR161616，GPU GLES 不接受对应组合 | 旧实验调整输入 8bit 模型恢复；当前必须按真实插件 caps 和 SDK 重新判定，不把旧修复直接套新模型 |

### 2.1 旧版构建/配置中真正可复用的小坑

旧 `plan/build_record.md` 的问题虽然发生于旧代码，但可作为检查清单，**不代表现役代码仍有该 Bug**：

- Windows MinGW 链接 GStreamer import library 失败：优先在板端 aarch64 或工具链/ABI 一致环境验证，不能将 Linux `.so` 按 Windows import lib 直接链接。
- `[stage.1.pipeline]` 曾被宽泛 `stage.` 匹配当成新 stage，`InferenceChainPlan.stage_ids` 还曾重复填充：配置解析优先匹配更具体 section，列表只允许一处写入，并断言 stage 计数/顺序。
- GLib `GParamSpecEnum` 的类型处理不能直接把 enum class 当作 GType：用 `G_PARAM_SPEC_VALUE_TYPE` 等 API 检查属性类型；construct-only 属性在创建元素时设置，不是事后 `g_object_set`。
- `--build-only` 因提前返回导致 DOT 缺失、板端没有 Graphviz：把图导出与实际构图/执行状态分开判断，不能把缺少 `dot` 命令解释为运行失败。
- 旧 QNN A/B 补丁基线：供应商参考包中仅把 patch `0002` 的 HTP/DCVS perf-mode 语义迁入独立编译插件；`0001` 是 DLC 加载而当时目标是 QNN context bin，`0003/0004` 已在本地基线。**必须按当前 QAIRT/插件源码重新核实，不能凭历史补丁名字再打一次补丁。**

### 2.2 当前 TXT 模型 section 的归属规则（源码核对）

`src/config/TxtSnapshotLoader.cpp` 的模型解析循环维护 `ModelConfig* cur_model`：遇到 `[model]` 就新建模型并更新指针；随后出现的 `[input]`、`[preprocess]`、`[output]`、`[output.*]`、`[postprocess]` 都写入最近一次创建的模型。`[output]` 与 `[output.*]` 的解析错误会返回状态；但子 section 在第一个 `[model]` 之前会因 `cur_model` 为空而被跳过，当前代码没有单独给出孤立 section 诊断。相关逻辑见 `TxtSnapshotLoader::Load()` 的模型解析段。

这是一项**顺序约定**，不是已确认的现有配置故障。多个模型的 section 若交错排列，后出现的子 section 可能写入错误模型；当前解析器并不通过 `model_id` 对子 section 做显式关联。本次扫描 `config_snapshots/` 下含 `[model]` 的 16 份 TXT：每份恰有一个 `[model]`，且未发现位于它之前的模型子 section；因此没有在这些快照中发现该交错风险的实际触发样本。

后续修改解析器时，应覆盖单模型连续排列、多模型各自连续排列、交错排列、首个模型前的孤立子 section 与必填字段缺失等边界；交错与孤立输入应明确拒绝或按新设计显式关联，不能静默归属。以上是**建议的回归用例**，不是当前 `tests/` 已执行结果。

同轮源码核对确认 `src/pipeline/GstElementHelper.cpp` 用 `G_PARAM_SPEC_VALUE_TYPE(pspec)` 获取 enum/flags 属性类型，符合旧构建记录指出的修正方向；不代表所有 GObject 属性都可以在元素运行后修改。

### 2.3 MOT17 接入与 HTP 性能档位

下两节记录 12 月 22–23 日单类 MOT17 的历史配置。12 月 26 日四类 PPE 的居中输入和设备分配见 [Tracker PPE 验证](../validation/2026-12-26-tracker-ppe.md)。

- **先对齐输入和输出，再比较检测框。** Har8 原版 MOT17 W8A16 的输入是 RGB NHWC U16 `[1,608,1088,3]`。GLES 负责缩放并按左上放置，DMA 张量内再执行 FP32 归一化和 U16 量化，填充区使用像素值 114 对应的量化码。输入 Tensor 和元数据一起传给 QNN。输出的 `[1,13566,6]` 是 QNN 反量化后的 FLOAT32，前四列仍需用 stride 8、16、32 网格解码。分数使用 `objectness × person_score`，解码后先做 NMS，再去除 letterbox 填充并恢复坐标。[输入编码](../../include/aibox/pipeline/Mot17Input.hpp) · [后处理](../../plugins/mlpostprocess_roi/modules/object-detection/ml-postprocess-yolox-s-tracker-mot17.cc)
- **一次只替换检测阶段。** MOT17 板端接入沿用自定义 `aiboxppetracker` 和既有 ReID。先比对单帧预处理的全部 U16 数值，再用板端真实 HTP 输出核对后处理。实流误检、漏检和交叉串号分别计分。第 10 路抽样改善可以指导下一轮取样，整轮十路精度仍需独立标注复核。[MOT17 数值和实流验收](../validation/2026-12-22-mot17-detector.md)
- **同名 GStreamer factory 也有版本和 ABI 差异。** 165 的系统 `qtimlqnn` 拒绝 `htp-performance-mode` 和 `backend-options`。供应商补丁版接受前者，GitHub `a7ecc9cd` 编译版用 `backend-options="htp,perf-mode=burst"`。该 GitHub 版配套同源 ML 基础库时，`default` 和 `burst` 各完成 24 帧。用板上原装转换器混跑时出现 `GstMLBufferPool` 类型重复注册，推理未完成。验证时给测试进程独立的 `GST_PLUGIN_PATH` 和 `GST_REGISTRY`，用 `gst-inspect-1.0` 检查属性，并在实际进程的 `/proc/<pid>/maps` 核对加载的库及其摘要。
- **性能请求要落到运行中的 QNN 设备。** 正式实现使用 `AIBOX_QNN_HTP_SDK_MODE`。应用在系统插件的检测引擎进入 `READY` 后为所用 HTP 设备调用 `setPowerConfig()`，成功日志需同时核对目标设备和返回值。两个检测组共用 HTP 0，因此应用只提交一次该设备的设置，并在 Pipeline 停止后释放。原 `AIBOX_QNN_HTP_PERFORMANCE_MODE` 仍对应补丁版插件属性。验证输入也要走正确的 Tensor 路径，系统插件配原装 `qtimlvconverter` 通过了单模型测试。正式十路吞吐结论以标注 RTSP 实际帧数为准。[运行配置](../architecture/runtime_lifecycle.md#22-qnn-htp-sdk-性能档位) · [正式验收](../validation/2026-12-23-qnn-sdk-burst.md)

### 2.4 MOT17 GPU 转换器与逐帧合帧

- **区分 DMA-BUF 传输与 HTP 提交。** `aiboxmot17converter` 通过高通 GLES 执行 NV12→RGB 和左上等比缩放，OpenCL 写出完成归一化、U16 量化和 114 补边的 DMA 张量。GStreamer 输入 pad 收到同一 DMA-BUF，正式系统 `qtimlqnn` 以 `RAW` 地址提交。隔离的 `MEMHANDLE` 路径需要在 QNN context 注册该缓冲区并维护引用和注销时序。两种路径的证据范围见 [正式验收](../validation/2026-12-23-mot17-gpu-converter.md#零拷贝的验证边界)。
- **单帧数值与连续多帧时序都要验证。** `sequence-index` 表示当前时间戳内的条目索引，MOT17 单条结果应固定为 `1/1`。跨帧累加会让 `qtimetamux` 等待未完成的序列，积压的队列会让 TimeMux 覆盖更多原帧。排查时同时检查元数据是否完整、旁路与检测结果的时间戳是否配对、解码与编码帧计数，以及标注 RTSP 的实际到达间隔。 [复现与验收数据](../validation/2026-12-23-mot17-gpu-converter.md#踩坑与定位)

## 3. 五色输入的可复现数值验收（Andon 修复版）

历史脚本（已退役，方法已归档）`tests/andon/run_color_probe.sh`、`color_tensor_probe.cpp` 与 `verify_color_probe.py` 的**核心方法**：用黑/白/红/绿/蓝五种纯色，分别读取输入 Tensor **中心位置和填充位置**的 U16 值，并确认 QNN 分类输出 8 个有限 logits，而非只检查程序返回码。关键代码见 [实验逻辑归档](../../tests/EXPERIMENTS_ARCHIVE.md)。

历史实测：

| 纯色 | 量化中心 RGB U16 | 填充 RGB U16 | 输出 |
|---|---|---|---|
| black | `(0,1132,4318)` | `(0,1132,4318)` | 8 个有限 logits |
| white | `(60148,62623,65535)` | `(0,1132,4318)` | 8 个有限 logits |
| red | `(60148,1132,4318)` | `(0,1132,4318)` | 8 个有限 logits |
| green | `(0,62623,4318)` | `(0,1132,4318)` | 8 个有限 logits |
| blue | `(0,1132,65535)` | `(0,1132,4318)` | 8 个有限 logits |

**可移植断言（伪代码，非现役可执行脚本）**：

```python
expected = clamp(round(((rgb/255 - mean)/std)/scale - offset), 0, 65535)
assert tensor.center_rgb_u16 == expected(rgb)
assert tensor.padding_rgb_u16 == expected((0, 0, 0))
assert logits.shape == (8,) and all_finite(logits)
```

历史 `Raisehands` 也做了相同五色 U16 + QNN `[1,2]` 检查，但人体像素的插值、奇数边框、裁剪舍入未逐像素验证；测试颜色向量正常 **不等于**级联准确率达到离线报告的 96.9438%。

## 4. 历史模型接入验收结果（限定版本与场景）

- **PPE 2026-11-02**：四路可持续推理、标注抓帧、NATS 分数检查；`PPE_POSTPROCESS_TEST_OK`、`PPE_SNAPSHOT_TEST_OK`。四路实测仅排除特定重复框，遮挡漏检仍可能出现。
- **Andon V2→修复版 YOLOX + MobileNetV3**：零/单/多 ROI `ANDON_VIDEO_ACCEPTANCE_OK`，四路 `rois==classified`、视频抓帧、NULL 清理通过。`cam-004` 曾出现亮红灯分类为 `None`，明确是**模型精度未验收**的实例。
- **1stage Andon 2026-11-03**：八类合成 Tensor 解析通过；四路 H.265/TCP、四路 NATS v2、RTSP 抓帧和重连通过；最终 `ONE_STAGE_ANDON_ACCEPTANCE_OK`。但模型量化报告使用“BGR、114 填充、左上放置”，现役官方 converter 未按同一算法重实现，不可使用离线 mAP 代表板端精度。
- **Raisehands 2026-11-03**：四路 Human→ROI→Gesture/Normal，5% 外扩和边界裁剪、零/单/多 ROI 及分类 parent-id 绑定通过；上游检测仅发 Human，独立手势属性留在 native/appsink，消息协议和云端告警未扩展。

## 5. 模型替换后的最小回归门槛

1. 记录旧/新 bin 摘要、`QnnSystem` 输出 tensor 的 shape/dtype/量化元信息及标签映射；不得靠文件名判断“修复版”。
2. 验证 0、1、多 ROI；空帧必须继续出视频且不产生错误分类；**每 ROI parent-id 不变**。
3. 检查原始框→归一化/像素坐标→显示 ROI 的边界，特别是宽高取整为 0 的小框和越界框。
4. 验证单路/四路 RTSP 实际解码、抓帧、NATS 事件、统一停止到 NULL、VPU 引用归零；不把压测通过当精度通过。
5. 记录当前 SDK 下所有插件厂商来源、`gst-inspect` 属性、插件 hash，并做相同输入的模型 A/B；比较 FPS 时注明采样位置。

### 历史来源与当前测试入口

- 历史来源（整理前文件，已删除）：`docs/` 下的 `PPE_YOLOX_4cam_Status.md`、`Andon_YOLOX_MobileNetV2_4cam_Status.md`、`Andon_Model_Replacement_20261102.md`、`1stage_andon_4cam_20261103.md`、`Raisehands_4cam_20261103.md`、`已知问题后续要深究.md`；可在本仓库 `b993627` 查阅。
- 历史脚本（已退役，方法已归档）：原 `tests/andon/` 探针与数值校验脚本，见 [实验逻辑归档](../../tests/EXPERIMENTS_ARCHIVE.md)。
- 当前后处理回归见 [PPE／Gesture](../../tests/postprocess/ppe_gesture_postprocess_test.cpp) 和 [Light](../../tests/postprocess/light_postprocess_test.cpp)。旧 Color8、Stacklight 和独立 Gesture 用例见 [实验逻辑归档](../../tests/EXPERIMENTS_ARCHIVE.md)。
- 旧仓库历史来源（非本仓库当前路径）：`IoT_pipeline_0918` `486d0c3` 的 `plan/{build_record.md,model_replacement_guide.md,INDEX.md}` 与 `plugins/qtimlqnn_github/qualcomm_qnn_batch1_09122026/README.md`。
