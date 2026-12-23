# Pipeline 开发与验收入口

| 环节 | 要核对的内容 | 入口 |
|---|---|---|
| 定位业务改动 | 相机选用的算法、模型与标签，或受影响的模块和接口 | [模块映射](../architecture/module_map.md) · [统一快照](../../config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt) · [数据契约](../architecture/data_contracts.md) |
| 运行本地回归 | 根据依赖选择 CTest 或 Python，配置检查使用本次目标快照 | [测试索引](../../tests/README.md) · [运行生命周期](../architecture/runtime_lifecycle.md#2-统一-rtsp-启停) |
| 在 165 板构建并运行 | 本地改动经 `scp` 同步，在板端工作目录编译、预检和验收 | [项目验收流程](../../AGENTS.md#验收) · [板端构建脚本](../../scripts/board_build_unified.sh) |
| 归档结果 | 记录本次输入、运行配置和版本，链接编译、实流和联调的实际证据 | [测试资料规范](../../tests/README.md#后续需求与-bug-修复的任务目录规范) · [验收索引](../validation/README.md) |

统一构建脚本使用 `BUILD_TESTING=OFF` 生成运行产物。需要执行 CTest 时，按测试索引使用 `BUILD_TESTING=ON` 的独立构建目录，核对当前平台生成的测试目标和跳过条件。
