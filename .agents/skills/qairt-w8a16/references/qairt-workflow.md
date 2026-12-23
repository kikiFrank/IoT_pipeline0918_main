# 本机 QAIRT 执行参考

在 WSL 运行 QAIRT。按本次目标设备和已安装的 SDK 核对 HTP 架构、QNN SoC model 枚举及后端扩展。Linux sysfs 的 SoC ID 与 QNN 枚举分别核对。

## 环境与路径

从 Windows 调用 WSL 时，按实际发行版和挂载路径运行脚本。用 `wslpath -a` 转换 Windows 路径，将 QAIRT 环境脚本的绝对路径作为第一个参数。加载前检查脚本可读，加载后核对 SDK 版本与运行库。

```bash
set -eo pipefail
QAIRT_ENV_SCRIPT="${1:?需要提供本次用户指定的 QAIRT 环境脚本绝对路径}"
if [[ "$QAIRT_ENV_SCRIPT" != /* || ! -f "$QAIRT_ENV_SCRIPT" || ! -r "$QAIRT_ENV_SCRIPT" ]]; then
  printf 'QAIRT 环境脚本须为 WSL 中可读的绝对文件路径：%s\n' "$QAIRT_ENV_SCRIPT" >&2
  exit 1
fi
source "$QAIRT_ENV_SCRIPT"
SDK="${QAIRT_ROOT:-${QAIRT_SDK_ROOT:-}}"
test -d "$SDK/lib/x86_64-linux-clang"
QNN_LIB="$SDK/lib/x86_64-linux-clang"
export LD_LIBRARY_PATH="$QNN_LIB:${LD_LIBRARY_PATH:-}"
command -v qairt-converter qairt-quantizer qairt-dlc-info \
  qnn-context-binary-generator qnn-net-run qnn-context-binary-utility
```

## 转换、量化、编译

按实际模型生成 I/O YAML，显式配置部署边界的 dtype 和布局。动态模型按部署目标固定必要的维度。多输入按实际张量名提供 shape 和数据，图像在 float 文件模式下可使用 float32 RAW，布局以工具输入契约为准。整数 token 等输入按模型契约选择文件模式和 dtype。输入清单按样本记录每个张量，例如 `images:=/absolute/path.raw`。校验名称、layout、dtype 和字节数。

四维图像输入在 I/O YAML 的 `Src Model Parameters.Layout` 中如实声明源布局，在 `Desired Model Parameters.Layout` 中指定 `NHWC`。例如源 ONNX 声明 `NCHW` 和 `1,3,112,112` 时，保持这两个源字段，转换后的部署输入维度应为 `[1,112,112,3]`。QAIRT 的校准和验证 RAW 使用 NHWC，原始 ONNX 基线使用源模型布局。各阶段使用同一图像预处理，颜色顺序、几何和数值归一化保持一致。

```bash
qairt-converter --input_network "$ONNX" --config "$IO_YAML" \
  --target_backend HTP --output_path "$FLOAT_DLC"

qairt-quantizer --input_dlc "$FLOAT_DLC" --input_list "$CALIB_LIST" \
  --output_dlc "$QUANT_DLC" --target_backend HTP \
  --weights_bitwidth 8 --act_bitwidth 16 --use_quantize_v2 \
  --quantizer_log "$QUANT_CSV"

qairt-dlc-info -i "$QUANT_DLC" -d > "$QUANT_INFO"
```

- 按工具帮助选择逐通道或逐张量及 I/O 选项，并审计配置是否生效。QAIRT 2.46 的 qv2 路径需核对与 `--dump_encoding_json` 的兼容性。用最终 DLC 核对权重、激活、偏置和 I/O 的实际位宽，记录浮点或高位宽例外。若低精度 I/O 使首层权重保留浮点，可从浮点 I/O 转换建立对照。遇到 `setQInfo` 与 `quantizable flag 0` 冲突时，检查已有 I/O 编码并用浮点边界建立对照。
- 激活范围由数据和校准算法共同决定。若极端值使步长过粗，或截断使有效峰值饱和，先在固定清单上确认张量分布、步长和饱和率，再按已安装 QAIRT 的帮助选择可用的校准算法做单变量对照。检查最终编码与真实任务指标，按模型结果选择算法。
- 检查每阶段退出状态、日志和本轮生成的非空产物。用 `qairt-dlc-info` 的 `Info of graph:` 获取真实图名。HTP backend JSON 按当前 SDK 和目标配置填写 `graphs[].graph_names`、`devices[].dsp_arch`、`devices[].soc_id` 及所需的 VTCM 选项。生成器配置的 `backend_extensions` 指向兼容的 `libQnnHtpNetRunExtensions.so` 和 backend JSON。

```bash
qnn-context-binary-generator --model="$QNN_LIB/libQnnModelDlc.so" \
  --dlc_path="$QUANT_DLC" --backend="$QNN_LIB/libQnnHtp.so" \
  --binary_file="$BIN_NAME" --config_file="$GENERATOR_JSON" --output_dir="$RUN"

qnn-context-binary-utility --context_binary="$BIN" \
  --json_file="$RUN/context_info.json" --unified_qairt_format
```

核对最终 BIN 的图名、芯片、I/O dtype、shape 和可用的 scale/offset。交付前用 `qnn-context-binary-utility` 核对每个四维图像原生输入的 `dimensions` 符合 `[N,H,W,C]`。再用 `qairt-dlc-info` 检查图像输入路径，确认没有为了适配外部 NCHW 输入额外插入的布局转置。布局核验失败时，修正转换配置和 RAW 布局，重新生成并核验 BIN。先用一小批相同样本核对实际推理。主机 HTP 仿真和目标板分别记录；浮点 DLC 如需使用 CPU 后端，记录实际后端并核对转换基线。

```bash
qnn-net-run --model="$QNN_LIB/libQnnModelDlc.so" --dlc_path="$QUANT_DLC" \
  --backend="$QNN_LIB/libQnnHtp.so" --input_list="$EVAL_LIST" \
  --output_dir="$DLC_OUTPUT" --config_file="$GENERATOR_JSON"

qnn-net-run --retrieve_context="$BIN" --backend="$QNN_LIB/libQnnHtp.so" \
  --input_list="$EVAL_LIST" --output_dir="$BIN_OUTPUT" --config_file="$GENERATOR_JSON"
```

对照实际 I/O 模式、输出字节数和 metadata 来读 RAW。工具文件模式可采用浮点 RAW，模型原生边界可为 FP16 或 U16。分别核对两者。直接使用定点原生缓冲区时按运行时返回的编码做量化或反量化，避免对已反量化输出重复转换。所有权重与模型资产保留原件。

### QAIRT 2.46 兼容量化候选

需要对照量化器或启用偏置编码调整时，可对同一批输入运行以下兼容量化命令。

```bash
qairt-quantizer --input_dlc "$FLOAT_DLC" --input_list "$CALIB_LIST" \
  --output_dlc "$CANDIDATE_DLC" --target_backend HTP \
  --weights_bitwidth 8 --act_bitwidth 16 --bias_bitwidth 32 \
  --use_per_channel_quantization --adjust_bias_encoding
```

需要张量级约束时，可通过 `qairt-converter --quantization_overrides "$OVERRIDES"` 生成候选 DLC，再走兼容量化。部分覆盖可用 `0.6.1` 格式，在 `activation_encodings` 中指定图的实际张量名，`param_encodings` 可为空。bitwidth、dtype、对称性、min/max、scale 和 offset 按张量诊断确定。qv2 或 `2.0.0` overrides 下核对工具提示及后端实际选择的 bias 位宽。用 `qairt-dlc-info` 和同集评测验证约束生效及有无饱和。参见[精度诊断](accuracy-repair.md)。

### 板端精度验证

在本次目标设备和工作目录运行交付 BIN。执行前核对 BIN SHA-256，先冒烟，再用测试清单推理。记录 runtime/backend 版本，按清单对齐回收文件，核对名称、数量、字节数及有限性。分别记录 `qnn-net-run` 的 RAW 文件模式和 BIN 原生 I/O。使用工具的浮点文件模式时，核对自动量化与反量化行为。明确报告覆盖的链路，例如预处理后的 RAW 输入、模型执行和离线评分。

若记录精度跑批的耗时，注明实际 profiling 事件名、样本数及是否包含首帧。回收真实 profile 文件，检查主日志和编号日志是否指向同一文件或覆盖相同执行。清理本轮临时目录前核验本地已回收的输出、日志和清单。
