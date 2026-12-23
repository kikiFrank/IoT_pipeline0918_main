---
name: qnn-board-latency
description: 在 Qualcomm 实体板端测试已量化 ONNX、QNN Context BIN、DLC 或 TFLite 的推理时延与吞吐，核对输入和实际执行后端，解析 QNN、ORT QNN EP 或 QTLD profiling，并生成可复核的测速报告。
---

# Qualcomm 板端模型测速

采集新数据时，先确认本次的模型产物、目标板与接入方式、输入样本、batch 和测试范围。165 板的 SSH 参数和验收流程见项目 `AGENTS.md`。优先使用本次已明确的目录、工具和环境参数，缺失时确认本次使用的值。连接、上传和运行限于当前任务授权的板卡、模型和工作目录。已有 profile 时可直接按参考文档离线解析。 [项目规则](../../../AGENTS.md)

## 脚本路径

将 `SKILL_DIR` 设为本 `SKILL.md` 所在目录的绝对路径。使用 WSL 时，用 `wslpath -a` 将 Windows 路径转换到本次使用的发行版。所有统计脚本从 `"$SKILL_DIR/scripts/"` 调用，数据路径按本次工作目录解析。

## 165 板服务启停

1. 上板采集前，记录正式服务状态和已有 Pipeline 的启动方式。由 `aibox-pipeline.service` 管理的运行实例用 `sudo systemctl stop aibox-pipeline.service` 停止。脚本启动的实例用原工作目录、配置和对应停止入口停止。确认 Pipeline 和所属 Worker 已退出，测试所需端口及硬件资源已释放，再在本次工作目录启动测速。
2. 测速结束或失败时，停止本次推理与资源采样进程，确认资源释放，再恢复测速前实际运行的实例。正式服务用 `sudo systemctl start aibox-pipeline.service` 恢复，核对就绪和原有相机输出。脚本实例使用原工作目录、配置和启动命令恢复。将停机及恢复结果记入本次报告。 [项目验收流程](../../../AGENTS.md#验收)

## 实际执行

1. 阅读 [板端运行与 profiling](references/board-runtimes.md)。保存板卡型号、系统、实际 runtime/backend 版本、模型及外部权重哈希、量化精度、性能档位和运行命令。以模型元数据和实际运行结果核对格式、graph、I/O 和 batch。前处理不明时查看对应生产或官方实现，列出证据和需要用户确认的差异。
2. 输入优先用代表性真实样本。仅测固定图执行且缺真实数据时，可以用满足接口的固定合成输入并标明用途。按每个输入的 dtype、布局、shape、编码和值域生成并校验数据。batch 必须符合实际模型；重复一个 batch 的执行次数与 batch 维度分别记录。先做一次冒烟，确认进程、后端、输出 shape、可用输出及 delegate/fallback 状态。
3. 在目标板运行正式测试。默认采用30 次 warmup + 200 次正式执行，用户给出参数时以用户为准。尽量在同一进程、同一 session/context 内完成并丢弃对应 warmup 样本；若工具只能分两段执行，保留两段日志，并在报告注明正式段重新加载 context。优先 basic profiling，记录实际性能档位；用户要求瓶颈分析时另开 detailed/optrace 测试，标明编译产物、profiling 模式与可用的 VTCM/算子统计。
4. 看真实 profiling 事件和样本数。对单图 QNN/ORT CSV 的根级事件、QNN viewer 逐次文本或 QTLD viewer 逐次文本，使用 [统计脚本](scripts/summarize_profile.py)。核对当次 `execution_metadata.yaml`（如有）、唯一日志和样本数。过滤 warmup 后验证正式样本数。多图、多分区、缺失字段或汇总文本按实际采集范围报告。用户需要持续负载、CPU 或内存时，按 [资源采样](references/resource-measurements.md) 补测。
5. 生成 Markdown 报告及 JSON 指标，保存原始日志、profile、解析命令、测试输入说明及可用的逐次计时数据。报告列出板卡与运行条件、batch、warmup、正式样本数、metric 原名、Mean、P50/P90/P95/P99 和吞吐；可提供 min/max/std。分别标注 HTP、QNN、客户端调用与端到端的测量边界。仅解析已有 profile 时，明确统计对应的运行条件和测量范围。

## 比较与报告

- `Accelerator (execute excluding wait) time` 单列，`QNN (execute) time` 单列。如果 SDK 只提供另一种 accelerator 指标，保留精确名称和实际含义。客户端 `session.run()`、进程墙钟、初始化和产品 pipeline 分开。
- 对每批时延用 ms/batch。Mean / batch 是均摊每项时间。吞吐是 `batch × 1000 / Mean ms`，注明对应的计时边界。单个总墙钟只能求均值。P95/P99 需要真实逐次样本。
- 对比需核对 SoC、runtime、模型变体、输入、batch、profiling 档位和性能模式。按可核实的差异解释结果。比较布局或 batch 时保留各产物身份。测速报告与量化精度报告各有自己的评测数据和验收依据。
- 报告按实际运行命令、后端与模型产物命名。分别说明产品 pipeline 的每路 FPS 和 optrace 算子 cycles 对应的测量范围。
