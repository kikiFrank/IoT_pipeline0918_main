# Pipeline 文档索引

| 任务 | 首读入口 |
|---|---|
| 开发、构建和上板验收 | [开发导航](development/README.md) · [项目规则](../AGENTS.md) · [测试索引](../tests/README.md) |
| 查当前配置、模块和视频数据流 | [系统总览](architecture/system_overview.md) · [架构索引](architecture/README.md) · [统一 TXT 快照](../config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt) |
| 接入或替换模型 | [模型 Tensor 契约](architecture/data_contracts.md#3-模型-tensor配置声明与实际边界分开verified--needs-confirmation) · [QNN 与预处理经验](engineering-notes/01_models_preprocess_qnn.md) |
| 查 Tracking、Face 或 ReID | [模式与时序](architecture/face_reid.md) · [运行手册](engineering-notes/08_face_reid_runbook.md) · [消息契约](architecture/data_contracts.md#7-轨迹与最佳人脸) |
| 排查断流、花屏或推理进程 | [RTSP、VPU 与多路经验](engineering-notes/02_rtsp_codec_multistream_vpu.md) · [运行生命周期](architecture/runtime_lifecycle.md) · [工程知识库](engineering-notes/README.md) |
| 接续 165 板十路改造 | [十路改造交接](engineering-notes/09_ten_camera_handoff.md) |
| 查设计原因、变更及实测 | [ADR](decisions/README.md) · [变更日志](CHANGELOG.md) · [板端验收索引](validation/README.md) |

## 如何核对当前状态

- 查工作区配置时，从统一 TXT 或本次指定的快照开始，沿相机、算法、模型和标签的引用核对。开关的代码缺省值与显式快照值分别记录。
- 查板端生效状态时，使用该次运行生成的配置、进程、日志及产物身份。按日期和验证范围引用已有报告，实流、回放和跨服务联调各用对应证据。
- 查历史脚本及归档去向时，使用 [实验归档](../tests/EXPERIMENTS_ARCHIVE.md) 和 [迁入核对报告](architecture/REVIEW.md)。

## 随变更更新文档

- 模块、拓扑或插件变更更新对应的 [模块映射](architecture/module_map.md)、[拓扑](architecture/pipeline_topology.md) 或 [插件目录](architecture/plugin_catalog.md)。
- 启停和资源管理更新 [运行生命周期](architecture/runtime_lifecycle.md)。FrameMeta、模型或消息变更更新 [数据契约](architecture/data_contracts.md)。
- 持久架构取舍按 [ADR 规则](decisions/README.md) 记录。新实测结果通过 [验收索引](validation/README.md) 链接功能任务报告，保留失败和未验证范围。
