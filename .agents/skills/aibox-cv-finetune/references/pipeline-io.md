# AIBox 模型与 Pipeline 接口

以下是本项目的核对方法和 165 板案例。仓库链接从本文件定位。变更 SDK、插件、模型、后端或相机格式后，重新核对实际构图和数值。

## 选择组件

1. 检查启用的流和算法。模型的 `[preprocess]` 提供颜色、缩放和均值等参数，实际 factory、后处理模块和输出 caps 来自算法 `[stage.N.pipeline]`。检查 [规划代码](../../../../src/orchestrator/PipelineOrchestrator.cpp)、[构图代码](../../../../src/pipeline/GstPipelineBuilder.cpp) 的所有适用分支、运行时 `execution_plan.json` 与 `pipeline_runtime.dot`。同名模块可能来自不同目录。
2. 用目标服务的插件路径和注册表检查 `gst-inspect-1.0` 的 `qtimlvconverter`、`qtimlqnn`、`qtimlpostprocess` 和 `qtimlpostprocess_roi`。核对实际载入的 .so、模块搜索目录、版本、属性、pad caps。165 系统模块曾位于 `/usr/lib/aarch64-linux-gnu/imsdk/qtimlpostprocess/modules`，项目模块位于 `plugins/ml_modules`。按实际路径核对，发现插件文件后还要验证服务进程能按名称加载它。
3. 预处理优先官方 converter 直接接 qtimlqnn。后处理先查官方模块的输入与输出语义。下游若依赖项目 ROI、追踪分数、事件、批次和帧关联，检查 [ROI 注入及合帧](../../../../plugins/mlpostprocess_roi/mlpostprocess.cc)。优先沿用满足语义的插件与模块，仅解码规则有差异时扩展模块的 Caps、Configure、Process、构建注册及标签配置。单纯改模块名可能丢失 ROI 或重复解码。

## 居中几何和 PPE 经验

所有新任务的 letterbox 均为居中。以 `G:\Visteon\Dec_26\daily_record\12-22\new_ppe_yolox_finetune` 为可复现案例，外部工程不可用时按下面的规则核对。

1. 按 `scripts/letterbox.py` 将宽高 w,h 的原图放入 W,H 画布。取 `r=min(W/w,H/h)`，分别取 `rw=max(1,round(w*r))`、`rh=max(1,round(h*r))`。用 OpenCV INTER_LINEAR 缩放，`left=(W-rw)//2`、`top=(H-rh)//2`，奇数余量放右或下。PPE 训练填 BGR 114。1920×1080 输入 640×640 得到 640×360，上下各 140。另测竖屏、奇数余量和方图。
2. 取 `sx=rw/w, sy=rh/h`，COCO 框变为 `[x*sx+left, y*sy+top, bw*sx, bh*sy]`。逆变换先扣偏移再除对应比例，裁到原图范围，去掉空框。检查往返误差。PPE 的无损 WebP 与 COCO 已在 640 画布空间，评测画布坐标不要再反变换。还原到源图时取 `reports/ppe/source_manifest.json` 的原始几何。改变填充值时用原图重建或按有效区修改，禁止全图替换相同像素值。
3. 参考 `scripts/prepare_dataset.py` 对原图做哈希去重、按录像分组。工厂数据 1019/223/228 张分别训练、验证、测试。另有 223 张 CrowdHuman 整图只用于训练，保留全部 5000 个有效 person 框映射到 human。检查辅助数据中其他目标漏标。57 个 gesture 框全部在训练集，验证和测试的该类 AP 应记为无样本，补独立片段才能评估该类。
4. 按 `configs/yolox_s_v2.py` 固定 640 输入，标签顺序 human、white_hat、white_cloth、gesture，模型下标 0–3 映射 COCO 1–4。参考 `scripts/preflight.py` 校验 COCO 初始权重，仅预期三尺度分类头的六个权重与偏置不匹配。按单图最多 42 框及四图 Mosaic 预留 168 个标签，换数据重算。此例 MixUp 关闭，Mosaic 概率 0.70，50 轮含 3 轮预热和末 10 轮关闭增强，按工厂验证 AP50 选模。参数只作同任务基线。
5. `scripts/evaluate_export.py` 设置 `decode_in_inference=True`，输入 images FP32 NCHW BGR 0–255，输出 output FP32 [1,8400,9]。对齐 PyTorch 和 ONNX Runtime 的逐字段值。图外做类别选择和 NMS。分别评估训练报告的阈值 0.01、NMS IoU 0.65 和实际部署阈值。项目 PPE 模块对 human/gesture 分组抑制，还会保留低分续轨候选，单独比对这些差异。

部署时显式设 `image-disposition=centre`，核对有效区域元数据及 [PPE 模块](../../../../plugins/mlpostprocess_roi/modules/object-detection/ml-postprocess-yolox-ppe.cc) 的区域裁剪与坐标变换。现有构图校验对四类 PPE、Light、MOT17 仍要求旧的左上对齐。只有五类 PPE HEAD1210 在这组 PPE 分支要求居中，其输出列数不适用于四类。新模型接入时须同步适配配置及校验，并验证跳过写入 probe 的直连路径。尚未适配时明确报告阻塞，禁止回退到左上对齐或换错解码器。

## 输入与归一化

- **几何**。核对 NV12 色域、范围、行步幅、插值、等比缩放与取整、有效区和补边。regular 对应 RGB，reverse 对应 BGR，以红蓝色块和灰阶实测确认。不同宽高比用实际元数据回映射，禁止把黑色实景当作补边。FastCV 和 GLES 分别验证。旧版左上对齐测量不能证明居中模式的补边或有效区编码，必须重测。确定性验证、导出、校准和推理须一致。
- **归一化**。按训练代码记录 `(pixel / divisor - mean) / std` 的顺序和所在位置。模型配置 `mean`、`sigma` 经 [TxtSnapshotLoader](../../../../src/config/TxtSnapshotLoader.cpp) 和构图代码传给 converter。165 官方属性描述限定 FLOAT 张量。用已知像素验证输入值域、通道顺序及 sigma 的乘除语义，确认后再换算。空值沿用插件默认。配置表中的归一化开关还需追踪到生效配置及实际张量。后处理坐标归一化和 embedding 的 L2 归一化属于其他环节。
- **U16 直连**。在 165 的 GLES、NV12、BGR、top-left、640×640 测试中，有效区为 `q = pixel × 257`。QNN 实数为 `(q + offset) × scale`。希望图入口看到 0–255 时目标 scale 约 1/257，offset 0。希望看到 0–1 时理论值为 1/65535，offset 0，前提是输出映射相同。每次检查实际 BIN 编码、逐通道样例及截断。W8A16 只描述权重和激活目标，IO 另验。模型配置中的 quant_scale/offset 不能独立重写 BIN。
- **按通道标准化**。单个 scale/offset 无法同时表达三组不同的均值与标准差。需要 ImageNet 语义时可在导出图入口加广播常量运算，保留原浮点模型作对照。校准和验证送入图前的原始像素，避免重复标准化。已折叠到首层时检查带 padding 的卷积边缘、量化误差和 HTP 执行情况。若考虑 FLOAT converter，先验证实际 BIN 接受该 dtype、插件协商及内存路径。
- **Light 1126**。原模型 BGR 0–255，参考补边 114。165 的两帧 1080p 合成图经官方 converter 输出 640×360 有效区、底部 280 行全零。230 张测试图源 ONNX 的 mAP50 约 81.98%（两种填充值），mAP50–95 从 52.81% 到 52.68%。[Light 配置](../../../../config_snapshots/unified_rtsp/models/light.txt) 与四类 PPE1123 已移除 CPU 写张量 probe，保留 GLES、U16、scale=1/257、offset=0 和颜色检查。参阅 [165 板 BIN 实测](../../../../docs/validation/2026-12-23-yolox-direct-siglip.md)。新任务仍需验证居中补边与目标 BIN，勿挪用历史左上对齐的结果。保留 `UsesYoloxByteBgr` 关联的后处理和 overlay。
- **MOT17**。现有 [入口实现](../../../../include/aibox/pipeline/Mot17Input.hpp) 对 RGB 使用 ImageNet 参数。当前 `[1,608,1088,3]` BIN 接收已归一化后编码的 U16，构图检查要求 `aiboxmot17converter` 和空 mean/sigma。直连候选需要图内处理或等价训练输入、重新校准、更新构图校验与算法和模型快照。先比较补边变化和归一化位置两项独立影响。按实际输入比例处理，避免在通用模型中写死 1080p 边宽。

## 输出与后处理

分别记录 ONNX 输出、BIN 原生 `graphOutputs`、qtimlqnn src 协商的类型和字节数、实际模块读取方式。核对张量个数、顺序、名称、rank、维度、batch、内存跨度、量化编码、字段顺序、激活与框单位。工具输出的 FP32 RAW 可能经过反量化。读取运行时浮点值直接使用，整数输出按真实编码反量化一次。

[配置解析](../../../../src/config/TxtSnapshotLoader.cpp) 识别 uint8/int8/uint16/int16/float16/float32 和运行时推断标记。[ROI 桥接](../../../../plugins/mlpostprocess_roi/mlpostprocess-utils.cc) 可映射 8/16/32/64 位有符号与无符号整数、FP16/FP32，使用帧级类型。每个输出分别取 tensor meta，缺失时 qscale/qoffset 默认 1/0，不能当作量化证据。混合 dtype、多输出、每轴编码要验证实际支持。多输出按项目的 `[output.N]` 配置，现有构图规避了部分 qtimlqnn 版本设置 `tensors` 的多输出索引问题。按名称和形状核对每路，不凭返回顺序猜测。

### 优先核对官方模块

165 板系统模块内的声明提供候选形状，具体版本仍需运行时验证。以下均声明 FLOAT32，N 为候选数量，C 为类别数。对齐 score 是否含 objectness、框是否解码、NMS 归属和元数据后再选用。

| 系统模块 | 可优先检查的输出形状示例 |
|---|---|
| yolov5 | 单张量 [1,N,D]，N 为 21–72828，D 为 6–85。另有三尺度格式 |
| yolov8 | [1,4,N] 与 [1,C,N]，或单个 [1,4+C,N]。N 为 21–42840，C 为 1–1001 |
| yolo-nas | 例如 [1,N,4] 与 [1,N,C]，核对 boxes、scores 的顺序和语义 |
| mobilenet-softmax | [1,C]，C 为 2–2000。确认输入为 logits |

165 当次系统模块目录没有专用 YOLOX。即使 YOLOX 的形状落入 yolov5 的范围，也需对同帧逐框核对。若官方模块要求改变模型输出，比较导出图追加算子和项目解码模块对精度、计算量及维护成本的影响。

### 项目现有模块

以 [模块源码](../../../../plugins/mlpostprocess_roi/modules) 的 Caps 和 Process 及 [编译定义](../../../../plugins/mlpostprocess_roi/CMakeLists.txt) 为准。下表均指模块入口。

| 模块 | 运行时输入与语义 |
|---|---|
| yolox-light1121、yolox-ppe-gesture1121、yolox-ppe-head1210 | 一个 FP32 或 U16 `output`，形状 [1,8400,5+C]，C 分别为 4、4、5。已解码的 cx,cy,w,h 像素、obj 和类别概率，按 obj × 最大类别概率筛选。仅这三种变体兼容名为 unknown 的 FP32。U16 需正确的量化元数据。标签数量和顺序按编译分支核对，PPE 有人员状态及追踪专用逻辑 |
| yolox-s-tracker-mot17 | 一个 FP32 [1,13566,6]，名为 output 或 unknown，单标签 human。网格顺序 stride 8/16/32，dx,dy,tw,th 在模块内解码，obj 与 person 已经 sigmoid，依赖 input-tensor-region。现有 BIN 原生输出 U16，经 qtimlqnn 反量化 |
| ppyoloe | 两个 FP32，boxes [1,8400,4]，scores [1,4,8400]。另核对输入 scale_factor 和坐标还原 |
| yolo26-obb | FP32 [1,300,7]，末列弧度角，TopK 后转外接框，避免重复 NMS |
| yolo26、yolo26-noe2e、yolo26-otm | 声明 FP32，分别为 [1,300,6]、[1,14,8400]、两张量 [1,4,8400] 和 [1,9,8400]。现有实现有按 __fp16 指针读取的特定适配。换后端先验证真实字节、元素宽度和数值，禁止沿用未经验证的强转 |
| mobilenet-softmax | 一个 FP32 [1,C]，C 为 2–2000，模块内部 softmax |

输出头变化时同步标签与 class_count、坐标回映射、分数单位、NMS 分组、最大结果数、空结果、低分续轨与 ROI 绑定。框坐标和概率共用一个定点输出时检查置信度分辨率和坐标饱和。先比较逐层和按字段误差，再尝试有依据的输出编码约束或分头，分头会影响模块接口。

## 原生接口核对

在运行目录复制 [PPE 居中示例](../assets/ppe-centre-contract.json) 为 `pipeline-contract.json`。替换模型与模块字段，`graph` 用实际选定图名。固定编码写入 `scaleOffset`，由校准决定的逐张量编码可先省略。基于实际 BIN 生成 `context_info.json`（同级量化 skill 的 `qnn-context-binary-utility --unified_qairt_format`），将新 BIN 的 SHA-256 记录到顶层 `bin_sha256`。在 WSL 中将 `FT_DIR` 指向微调 skill 目录。按阶段分别运行。

```bash
python "$FT_DIR/scripts/check_native_io.py" pipeline-contract.json --plan-only
python "$FT_DIR/scripts/check_native_io.py" pipeline-contract.json context_info.json --bin "$BIN"
python "$FT_DIR/scripts/check_native_io.py" pipeline-contract.json context_info.json --bin "$BIN" --runtime observed.json
```

[脚本](../scripts/check_native_io.py) 的计划和运行时检查覆盖表中四个 Light、PPE 和 MOT17 模块。其他模块仅使用第二条命令检查原生接口，另按源码及运行时实测核对。严格区分 ONNX、BIN 和模块入口三处 dtype。优先直接兼容，原生 U16 交给只收 FP32 的模块时，须证明 qtimlqnn 已做正确反量化。禁止把 U16 缓冲区直接解释为 FP32。

从实际模块日志、协商和张量元数据记录 `observed.json`。以下仅展示紧密排列的 FP32 样例格式，禁止当作实测。UINT16 对应 151200 字节，还需提供真实 `qscale`、`qoffset`，与 BIN 一致。使用有效数据字节数，排除池容量和对齐填充。缺少实测数据只能报告原生检查结果。

```json
{"module":"yolox-ppe-gesture1121","outputs":[{"name":"output","dimensions":[1,8400,9],"dtype":"FLOAT32","nbytes":302400}]}
```

脚本不验证输出数值、颜色、布局语义、图内归一化、坐标、运行时解码和内存共享。对比实际样本，确认动态范围、概率分辨率与框解码，其他量化编码需专项审计。

## 零拷贝与板端验收

1. 沿用仓库 AGENTS.md 和当次授权。检查真实 factory、插件路径、caps、worker、同一模型 SHA-256。固定输入做颜色、灰阶、非方形边缘框及实拍对照。用同一批标注比较浮点、DLC、原生 BIN、GStreamer 解码结果，检查缺帧和空预测。诊断用的离线取样仅在隔离环境执行。
2. 正式路径禁止 converter 后逐帧 CPU 复制、写映射、查表重编码或补边 probe。核查插件内部实际后端及中间 staging。缩放和色转会产生新输出，检查的是产出张量到推理消费之间同一内存的传递。对照 DMA-BUF 的设备号、inode、offset、大小、步幅、同步与池回收时机，跨进程不能只比 FD 数字。
3. 分开报告无应用层像素改写、同一 DMA-BUF 到 QNN sink、HTP 注册并使用同一内存。RAW 提交仅凭地址无法证明 HTP 内部零拷贝。需要端到端证据时核对实际注册、MEMHANDLE、执行和注销，缺证据标未验证。见 [165 共享内存验证](../../../../docs/validation/2026-12-23-mot17-gpu-converter.md)。
4. 连续至少三帧核对 PTS、帧身份、ROI、批次序号及 metamux 合帧。单帧单条目为每帧 1/1。再用相同输入和推理档位实测各路输入和标注 RTSP 帧率、P95 时延及卡顿，检测准确率和播放指标各自验收。
