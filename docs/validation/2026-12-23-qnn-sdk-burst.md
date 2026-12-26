# 165 板正式 Pipeline 启用 QNN SDK burst

本页保留启用 SDK 档位时的基线。后续使用 GPU converter 的正式结果见 [MOT17 GPU 预处理验收](2026-12-23-mot17-gpu-converter.md)。

2026-12-23，165 板正式服务 `aibox-pipeline.service` 通过 drop-in 设置 `AIBOX_QNN_HTP_SDK_MODE=burst`。应用通过 QNN SDK 向 HTP 0 下发性能档位，两个 MOT17 人体检测组均绑定该设备。板端日志记录 `setPowerConfig rc=0`，正式服务继续加载原系统 `libgstqtimlqnn.so`，部署前后的 SHA-256 一致。[档位切换与回退](../architecture/runtime_lifecycle.md#22-qnn-htp-sdk-性能档位)

## 十路标注 RTSP 验收

正式运行 `run-sffljmyd` 使用 MOT17 W8A16 和相同的十路 WSL 循环输入。预热 22 秒后并发拉取标注 RTSP 共 100 秒，以每路收到的视频帧数计算实际 FPS。十路均连续出帧，验收结束时状态为 `ready`，服务重启次数为 0。

| 测试方式 | 十路标注 RTSP 合计 |
|---|---:|
| 补丁版插件 `burst`，历史隔离对照 | 84.20 FPS |
| 原系统插件 + 应用层 SDK `default`，同批隔离对照 | 55.21 FPS |
| 原系统插件 + 应用层 SDK `burst`，同批隔离对照 | 84.87 FPS |
| 原系统插件 + 应用层 SDK `burst`，正式服务 | **85.45 FPS** |

正式服务逐路输出如下。

| 板端流 | FPS | 板端流 | FPS |
|---|---:|---|---:|
| cam-001 | 8.57 | cam-006 | 8.57 |
| cam-002 | 8.58 | cam-007 | 8.60 |
| cam-003 | 8.53 | cam-008 | 8.48 |
| cam-004 | 8.56 | cam-009 | 8.55 |
| cam-005 | 8.56 | cam-010 | 8.45 |

本次验证覆盖 SDK 档位下发和 100 秒端到端标注流吞吐。FPS 来自标注输出，单模型的执行耗时和长期运行表现需另行测量。正式运行日志为板端 `/var/log/aibox/pipeline/unified_rtsp/run-sffljmyd/cnn.log`，本次原始计数为 `/var/tmp/aibox-qnn-sdk-production.1qKBuB/results.json`。
