# 可配置的输入准备和精度评测

按当前模型取证后，在运行目录创建配置与清单。相对路径以配置文件所在目录解析。评分脚本使用 Python 3.10+。ONNX 执行依赖 `numpy`、`onnxruntime`，RAW 解码依赖 `numpy`，COCO 评分依赖 `pycocotools`。输入准备依赖 `numpy` 和 `opencv-python`。装包使用与 QAIRT 兼容的环境，必要时单独使用评测环境。

## 处理契约取证

- 核实 Qualcomm AI Hub 模型时，优先查看对应 checkpoint、导出选项、运行时和下载包 metadata。结合 input/output spec、forward、App、demo 和 evaluator 确认处理契约。自训模型按当前训练、验证及导出实现核对。
- 分别确认图内与图外处理。检查颜色、像素范围、归一化、坐标和分数语义。检测输出可能是单张量、拆分的框与分数，或已返回类别索引的结果。按产物核实坐标格式、坐标系、类别映射以及解码和 NMS 的责任。关键参数缺失或相互冲突时请用户确认。
- 分类先按当前模型图或导出契约确认输出是 logits 还是已计算的概率。单标签 Top-1 按确认的类别轴取 argmax。需要概率时才对 logits 做一次 Softmax，已输出概率时直接读取。量化后概率和可能偏离 1，用图和导出契约判断输出语义，避免用概率和、张量名或架构名猜测。若多图输出同一类别且置信度近似均匀，先对齐原始张量、样本、I/O 和浮点基线，再判断是否发生量化退化。
- 按已确认的契约复用本 skill 的 manifest、RAW 和 records 接口。脚本和模板使用 skill 目录内的普通文件。

## 数据拆分与候选筛选

- 最终评测使用用户从原模型训练项目 test split 中挑出的图片及对应标签或标注。记录数据划分、实际评测子集和图像 ID。若 test 图片、split 证据或对应标注缺失，与用户确认缺项；缺标注时可继续数值对比并标记任务精度未验证。
- 校准集与最终测试集检查样本 ID 和解码像素重复。有原始帧或视频 ID 时，将同组样本放在同一划分。候选只用固定的校准样本或另设的候选选择集排序，先记录选择指标和同分处理方式。最终测试集提供交付结果。若初版已在该测试集上用于掉点诊断，修复后复用同集时报告为同集回归验证，并记录诊断与候选筛选各自用过的数据。
- 按部署输入分布抽样。检测任务同时覆盖目标类别、大小、密度、常见背景及空场景，并考虑光照、相机视角和画面比例等实际变化。先核对图片可读、标注有效和图片 ID 唯一，再按图像汇总类别与目标尺寸。COCO 多标签图计作一张，可同时覆盖多个类别。采样与评测保留标注中的类别 ID，按显式映射连接模型类别索引。优先补足稀缺分组，然后按常见场景分布补齐，校准图像数始终控制在约定预算内。
- 固定抽样种子和输入清单。记录实际生成有效 RAW 的图片数和覆盖分布，核对缺图、损坏图和尾批处理。批量按目标图接口及工具实际支持选择。数据量或覆盖不确定时，在约定预算内对照代表性子集，比较校准编码和候选集上的任务指标。若验证数据增强，仅测试符合部署变化且保留任务语义的变换。

## 检查和准备数据

在本次运行目录执行示例，先按 Skill 入口设置 `SKILL_DIR`。 [脚本路径](../SKILL.md#脚本路径)

```bash
python3 "$SKILL_DIR/scripts/inspect_onnx.py" "$ONNX" --input-shape image=1,3,640,640 --input-shape scale_factor=1,2
python3 "$SKILL_DIR/scripts/prepare_images.py" preprocess.json samples.json --images test_images --out run/test_inputs
```

- ONNX 检查器报告输入输出、动态维、直接消费者、顶层算子、metadata 和外部数据文件。显式 shape 只做记录和校验。结合轴标注、图算子约束、官方资料和导出代码确认布局。对于未证实的输入颜色、归一化、resize 或后处理，按入口说明处理。
- [PP-YOLOE 双输入配置](../assets/ppyoloe-stretch.json) 展示缩放辅助张量的配置。ONNX NCHW 与 DLC 文件模式 NHWC 分别生成。缩放辅助输入按每张图计算 `[目标高 / 原高, 目标宽 / 原宽]`。清单为 JSON 数组，每项至少含 `{"id":1,"file":"relative.jpg"}`，分类另含 `label`，COCO 另含整数 `image_id`。调用时按需验证标注尺寸及全量覆盖。用独立的校准集清单和输出目录运行同一准备命令即可得到校准 RAW 和命名输入清单。
- 居中 letterbox 将命令的 `preprocess.json` 替换成 `pipeline-contract.json`，脚本读取其 `preprocess`，见 [四类 PPE 示例](../../aibox-cv-finetune/assets/ppe-centre-contract.json)。使用 `resize=letterbox`、`image_disposition=centre` 和明确的 `pad_value`（0–255 整数）。等比缩放并 round，奇数余量放右侧或底部，归一化前补边。清单记录 `scale_yx=[sy,sx]` 和 `pad_ltrb=[左,上,右,下]`。逆变换先扣左、上偏移，再按轴除比例。使用已居中的画布时保留源清单，避免坐标重复变换。
- 内置图像准备适用单张三通道图、直接 resize 或居中 letterbox 和 float 文件模式。模型要求原生定点或额外输入时，按实证在运行目录生成对应的 RAW 与 ONNX NPY，并保留同一个样本身份和几何信息。用于 QAIRT 的所有张量按实际 I/O 和工具文件模式校验名字、字节数、布局、dtype 与编码。校准、基线、量化评测和部署遵循同一处理契约。对照颜色、像素范围、插值、缩放取整、补边位置和值、归一化顺序及各阶段布局。

## 运行与评分

```bash
python3 "$SKILL_DIR/scripts/evaluate.py" run/eval-config.json --out run/metrics.json --records-dir run/eval-records
```

- 以 [分类配置](../assets/classification-eval.json) 或 [COCO 检测配置](../assets/ppyoloe-coco-eval.json) 为起点。按当前产物配置输入输出名称、文件名、类别 ID、形状及解码参数。所有结果阶段都与同一清单对齐。必要时分别跑 ONNX 对 float DLC、float DLC 对量化 DLC，以及原 ONNX 对实际交付产物。QNN 推理通过 [本机 QAIRT 流程](qairt-workflow.md) 执行，保存原始命令、运行日志与元数据；将同一输入列表对应的 `Result_N` 目录交给评测脚本。确认进程成功并使用本轮独立输出目录。分片执行时将每片的 `Result_N` 映射回全局样本 ID。
- `onnx` 阶段以 CPU 执行普通浮点 ONNX，读取清单中 `onnx_inputs` 的 NPY。 `qnn-raw` 阶段读取每个样本的 `Result_{result_index}`，准确配置文件名、shape 和文件 dtype。配置的 `encoding` 可选，供原生整型输出使用，按 `(q - zero_point) × scale` 反量化。先把 QNN offset 转换成对应的 zero point；工具已输出浮点时省略编码。
- 单标签分类解码按类别分数取 argmax，计算 Top-1 和平衡准确率。COCO 内置解码适用于已还原到原图坐标的 `xyxy` 框和分离的每类分数。decoder 配置分数轴顺序、类别顺序、置信度及逐类 NMS。已做 NMS、letterbox 坐标、不同的检测头或附加量化编码需要本次模型的解码器。用 `records` 输入汇入统一脚本。
- `records` 为 JSON 数组，每个 manifest ID 必须有唯一记录。成功分类示例为 `{"id":1,"status":"ok","prediction":"red"}`。成功检测示例为 `{"id":1,"status":"ok","detections":[]}`，单框结构是 COCO 的 `image_id`、`category_id`、`bbox`（XYWH）和 `score`。上游在输入、输出和解码通过后才写 `ok`，失败写 `{"id":1,"status":"error","error":"原因"}`。保留输出记录、输入清单和运行证据。
- 内置 ONNX 和 RAW 解码器按每次运行对应一个样本读取。Batch>1 时生成批输入，用适配器按输出的真实 batch 轴拆到样本 ID，排除为补满 batch 加入的样本，再以 `records` 输入统一评分。
- 缺失、失败或越界样本会让对应阶段指标为空。脚本退出码 2 表示验收未完成，JSON 保留具体错误和可用阶段指标。有效空预测与失败分开，前者在有 GT 时可得 mAP50 0 并触发修复。退出码 0 表示完成评分，`repair_required` 表示是否超过修复阈值。
- OBB 使用与原模型验证契约一致的角度单位、方向、框格式、旋转 NMS 和匹配器。SigLIP 按实际下游任务用匹配的检索或零样本评分。两者继续使用同集、同标签和同口径的完整性要求，分别保留任务评测实现。
- 双向图文检索要记录候选池大小及每个查询的标注正例数。每张图只有一条选定描述时，按标注配对计分，其他高分候选可以用于排查但不能直接当成语义错误。遇到相似度同分时采用固定顺序。若给出查询 bootstrap 区间，标明该区间以当前候选池为条件，避免用它解释更换候选集后的波动。
