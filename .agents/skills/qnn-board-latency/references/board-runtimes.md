# 板端运行与 profiling

先核对板端实际工具的 `--help` 和运行库。用与记录兼容的工具离线解析 profile。分进程 warmup 和正式测试分别保存到独立目录。

## QNN Context BIN 或 DLC

- BIN 用板端 `qnn-net-run --retrieve_context` 搭配正确后端。Context utility 可核对目标 SoC、graph name、I/O、scale/offset。已有 DLC 用 `--model` 指向兼容的 DLC 加载库，并以 `--dlc_path` 指定模型。分别记录加载、prepare 与执行。
- HTP 测试核对 `libQnnHtp.so`、backend config 和实际执行事件。FP32 RAW 可对应原生 FP32 I/O，也可由工具转换。分别核对核心层位宽、文件 dtype 与部署张量 dtype。启用 native 模式时，RAW 必须匹配该图的原生接口。
- 用 `--profiling_level basic` 采集基础时延。按目标部署条件选择性能档位并记录实际值。用重复输入清单或工具支持的迭代参数控制执行次数，核对两种机制是否叠加。清单每项包含模型该次执行的全部输入张量。
- 用兼容 `qnn-profile-viewer` 和 `libQnnHtpProfilingReader.so` 解析原始日志。检查主日志与带编号日志的分段关系、实际事件数和 graph，避免把重复导出的同一批事件拼接。Detailed/optrace 用可追踪 context、相应 reader/config，按实际需要加载匹配的 schematic；报告热点所在的图、事件或 cycles 范围。对比速度另跑 basic。
- 留存 `execution_metadata.yaml` 时核对 `inferences_completed`、graph、I/O 和当次命令。同名或编号不同的 profile 可以字节相同，先比 SHA-256；不同内容只有验证覆盖区间之后才按顺序拼接。可优先使用匹配 reader 导出的逐次事件。
- QNN 2.43 viewer 文本有 `Execute Stat N` 的逐次模式以及只保留 `Execute Stats (Average/Min/Max)` 的汇总模式。逐次模式使用 `qnn-text`。只有汇总时保留其统计范围，P50/P90/P95/P99 留空，直到重新从原始 profile 导出逐次事件。
- 按实际图形状核对输入和输出的 batch 维与批内槽位。一次执行的 batch 维度与执行次数分别记录。

## QNN GPU 的兼容性与精度模式

- 将 GPU 平台自检、后端初始化、模型图准备和实际执行分别判定。x86 出现 `TuningMode must be enabled` 且日志仍在初始化阶段时，改用目标板继续验证兼容性。GPU 自检通过后仍可能在图准备阶段遇到算子或定点激活类型限制，记录失败的实际阶段。
- 显式 GPU FP16 对 Context BIN 在生成时配置，对直接加载 DLC 在在线准备时配置。以实际图名和日志中的精度模式确认配置生效，文件与模型 I/O dtype 单独核对，整数 token 继续按整数输入。

## ONNX Runtime QNN EP

- 量化 ONNX 与外部 `.data` 放在原相对位置。核对板端 ORT 具备 `QNNExecutionProvider`，配置 HTP 库、`htp_performance_mode`、`profiling_level`、`profiling_file_path`。要求纯 HTP 时设置 `session.disable_cpu_ep_fallback=1` 并验证会话和执行成功。
- 同一 session 先 warmup，再记录正式 `session.run()` 耗时。结束 session 后确认 CSV 写出。按根事件、精确事件名、单位及发生顺序识别执行样本。部分 HTP 事件以 `Message=BACKEND` 输出，时间戳可能为 0，按实际事件序列与采样范围核对。

## TFLite / QTLD

- 用板端 `qtld-net-run` 的 HTP backend，按帮助指定输入清单、性能模式、精度、优化策略和 profiling。保留 delegation/partition 日志，部分 delegate 时将 accelerator 指标标为其覆盖范围。按实际模型格式、执行命令和后端标注报告。
- 保留板端 profiling binary，可在匹配的主机环境用 `qtld-profile-viewer` 解析。区分每次 execute 与 summary。只有在 viewer 提供逐次时长时才给分位数。多分区先定义每次调用的归组方式和覆盖范围。

## 性能回归排查

- 量化或混合精度后的提速低于目标时，保持输入、batch、性能档和运行时一致，对照图执行和客户端计时。若可取得详细图或算子 profile，检查布局变换、量化/反量化、类型转换、分区边界和拷贝的实际耗时。修改精度方案后，用 basic profiling 重测最终产物，并复核其任务精度。

## 多路 Pipeline 的输出计数

- 在同一稳态时间窗内，按摄像头分别记录推理完成、Demux 或编码输出及客户端实际收流的计数增量。每路速率用该测点的增量除以采样时长，并标明计数含义。
- 某路汇总为 0 或与其他测点明显不一致时，先核对探针覆盖、摄像头 ID 和统计时间窗，再用该路编码计数和客户端实际拉流交叉确认。遗漏采样用缺测表示，确认无输出时才报告 0。

## 统计用法

先按 Skill 入口设置 `SKILL_DIR`，在本次 profile 数据所在的工作目录运行。 [脚本路径](../SKILL.md#脚本路径)

```bash
python3 "$SKILL_DIR/scripts/summarize_profile.py" profile_viewer.csv \
  --format qnn-csv --warmup 30 --runs 200 --batch 1 --out latency_metrics.json
python3 "$SKILL_DIR/scripts/summarize_profile.py" profile_viewer.txt \
  --format qnn-text --warmup 10 --runs 100 --batch 1 \
  --qnn-metadata qnn_output/execution_metadata.yaml --out latency_text_metrics.json
```

`--warmup` 指**输入 profile 内**开头要去掉的样本数。单独 warmup 进程、正式 profile 只含正式样本时传 0，报告仍记录实际 warmup 次数。`--format qtld-text` 接受单图 viewer 文本。默认请求 HTP excluding-wait 和 QNN execute，两者都不可用则失败。一项缺失时输出缺失项并标记；如果只要某个字段，显式传可重复的 `--metric '事件全名'`。不要合并不同事件名称。单位转换与线性插值口径在输出中明确。

`qnn-text` 要求单图、连续编号、每个执行块最多一条同名指标，每项提供的指标须覆盖全部执行块。有同一进程的 QNN metadata 时传入 `--qnn-metadata`，脚本核对完成数与单图条件。旧文本本身缺图名时依据同期命令和 metadata 确认单图。
