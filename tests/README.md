# 测试索引

这里收录 CTest、Supervisor 的 Python 回归、板端专项入口和任务证据。历史试验见 [实验逻辑归档](EXPERIMENTS_ARCHIVE.md)，实流与正式服务复核见 [板端验收索引](../docs/validation/README.md)。

## CTest 回归

统一板端构建脚本使用 `BUILD_TESTING=OFF`。在具备项目依赖的 Linux 工作区，另用 `build-tests` 构建回归。`ctest -N` 用于确认当前环境实际注册的用例。

```bash
cmake -S . -B build-tests -DBUILD_TESTING=ON
cmake --build build-tests -j3
ctest --test-dir build-tests -N
ctest --test-dir build-tests --output-on-failure
```

测试注册见 [根 CMakeLists.txt](../CMakeLists.txt) 和 [私有跟踪器 CMakeLists.txt](../plugins/aiboxppetracker/CMakeLists.txt)。

| 源文件 | CTest | 覆盖 |
| --- | --- | --- |
| `unit/yolox_input_test.cpp` | `yolox_input_test` | 验证 FastCV 实测色块的范围修正、RGB 转 BGR、全范围直通、补边保护及原 GLES 顺序 |
| `postprocess/ppe_gesture_postprocess_test.cpp` | `ppe_gesture_postprocess_test` | PPE1123 四类标签及合成张量，覆盖逐人互斥和帽子、工服保留 |
| `postprocess/ppe_head_postprocess_test.cpp` | `ppe_head_postprocess_test` | PPE1210 五类标签及合成张量，覆盖头框与帽框互斥、中心补边坐标还原及私有跟踪候选 |
| `postprocess/light_postprocess_test.cpp` | `light_postprocess_test` | Light 四类标签、颜色、阈值、同类 NMS 和 FLOAT32／UINT16 |
| `unit/mot17_input_test.cpp`、`postprocess/yolox_s_tracker_mot17_postprocess_test.cpp` | `mot17_input_test`、`yolox_s_tracker_mot17_postprocess_test` | 当前 MOT17 工作树的 RGB 量化和右下补边，单类输出的网格解码、NMS、低分跟踪候选和张量边界 |
| `unit/adaface_precheck_test.cpp` | `adaface_precheck_test` | 人脸几何门槛、五点对齐及 NV12 ROI 边界 |
| `unit/track_manager_test.cpp` | `track_manager_test`、`track_replay_test`、`track_uplink_16dec_test`、`actor_replay_test` | 轨迹状态与样本、合成 ReID 回放、16 路协议配置下的上报语义及固定演员槽位 |
| `face_reid/regression/` | `body_quality_test`、`body_identity_manager_test`、`track_sample_writer_test` | 人体质量、身份匹配和生命周期、样本落盘和清理 |
| `unit/person_association_test.cpp` | `person_association_test` | 旧人体特征关联的匹配规则 |
| `face_reid/20261220_actor_slots/` | `actor_face_test`、`actor_body_test`、`preview_pacer_test` | 固定演员槽位的人脸与人体图库，以及标注预览的发送节奏 |
| `../plugins/aiboxppetracker/tests/ppe_tracking_test.cpp` | `ppe_tracking_test`、`ppe_tracker_coexistence_test` | 私有 ByteTrack 回归需要 QTI utils 和 Eigen。设置 `AIBOX_OFFICIAL_TRACKER_PLUGIN` 后额外注册与官方插件共存的测试 |
| `unit/keyframe_policy_test.cpp`、`unit/disabled_cameras_test.cpp` | `keyframe_policy_test`、`disabled_cameras_test` | 关键帧策略及精确相机 ID 的禁用状态 |
| `unit/frame_cache_policy_test.cpp` | `frame_cache_policy_test` | 帧采样、容量、精确与最近帧匹配 |
| `unit/snapshot_service_test.cpp` | `snapshot_service_test` | 告警抓拍复用、回调和停止竞态 |
| `unit/pipeline_control_test.cpp` | `pipeline_control_test` | 模拟 GStreamer 管线与 NATS 控制 RPC。未指定 `AIBOX_TEST_NATS_URL` 或连接失败时，CTest 标记跳过 |
| `siglip_worker/embedding_outbox_test.cpp` | `siglip_worker_core_test` | 告警图片 Worker 的向量 JSON、PTS、畸形 JPEG 与 outbox 幂等 |
| `unit/ppe_gles_input_test.cpp` | `ppe_gles_input_test` | 直接向 `qtimlvconverter` 提交 300 帧 NV12 DMA-BUF，验证两种步长、11 次 flush、PTS 和输出灰度。缺少 DMA heap 或转换器时跳过 |
| `unit/nv12_overlay_test.cpp` | `nv12_overlay_test` | 验证 NV12 双平面、越界保护、编号、PTS 和 ROI。缺少 `qtivideotemplate` 时跳过。有可用的 `/dev/dma_heap/system` 时额外检查 128 帧 DMA 切换和 4 种共享读者场景 |

按模型及依赖运行定向回归。NATS 地址使用专用于测试的实例。

```bash
ctest --test-dir build-tests --output-on-failure -R '^(ppe_gesture|ppe_head|light)_postprocess_test$'
ctest --test-dir build-tests --output-on-failure -R '^(mot17_input|yolox_s_tracker_mot17_postprocess)_test$'
AIBOX_TEST_NATS_URL=nats://127.0.0.1:45223 ctest --test-dir build-tests --output-on-failure -R '^pipeline_control_test$'
```

### 图形专项

两个图形 CTest 在 Linux 且有 `aibox_trackid_overlay` 目标时注册，返回 `77` 记为跳过。在 165 板启用图形运行环境后，还可显式执行以下模式。

```bash
export AIBOX_ROOT="$PWD"
source scripts/runtime_graphics_env.sh
build-tests/ppe_gles_input_test --gles
build-tests/ppe_gles_input_test --overlay
```

`--overlay` 另用真实 `qtivoverlay` 测试 90 帧，检查两种步长、框与三种编号状态、像素边界及原始 ROI 和 PTS。真实 RTSP 的输入、分组、持续出帧和场景评分按本轮配置与判据走统一启停入口。 [运行生命周期](../docs/architecture/runtime_lifecycle.md#2-统一-rtsp-启停)

## Supervisor Python 回归

在 Pipeline 根目录用 Linux Python 执行。进程归属、信号和日志轮转用例需要 Linux 进程及文件系统接口。

```bash
python3 -B -m unittest discover -s tests -p 'test_rtsp_*.py'
python3 -B -m unittest discover -s tools/tests -p 'test_rtsp_runtime_recovery.py'
```

| 入口 | 覆盖 |
| --- | --- |
| [相机状态](test_rtsp_camera_state.py) | 快照生成、禁用状态、按路健康检查及相机同步 |
| [Tracking 配置](test_rtsp_tracking.py) | 相机名单、模型依赖、本地采样与 16 路配置渲染 |
| [嵌入 Worker](test_rtsp_adaface_worker.py) | 进程内 AdaFace、OSNet 配置和可选 Worker 的恢复 |
| [运行恢复](../tools/tests/test_rtsp_runtime_recovery.py) | 逐路进展、日志截断、实例归属与监督退出 |

部分相机状态和 Tracking 用例仍以 `ppe_gesture1121` 与 `ppe-algorithm.txt` 为预期。使用 MOT17 工作树时，先核对各用例对应的快照及预期。

## ReID 回放和计分

- 七路 WILDTRACK 计分使用 [评估脚本](face_reid/regression/evaluate_wildtrack.py)。输入要求、重连窗口和指标见 [七路图库验证记录](../docs/validation/2026-12-19-reid.md)。
- 单盒本地模式的板端构建、合成回放与实流范围见 [12 月 14 日报告](face_reid/20261214_single_box/REPORT.md)。
- 固定演员槽位的回归命令见 [任务入口](face_reid/20261220_actor_slots/README.md#回归)，两轮循环播放的计分与条件见 [十路回放报告](face_reid/20261220_actor_slots/LOOP.md)。

## SigLIP2 告警图片 Worker 板端工具

| 源文件 | 入口或用途 |
| --- | --- |
| `siglip_worker/prepare_image_probe.cpp` | 构建为 `siglip_preprocess_probe`，导出实际预处理结果 |
| `siglip_worker/verify_image_preprocess.py` | 对比五张参考图的预处理像素、原生 UINT16 张量和 QNN 向量 |
| `siglip_worker/nats_worker_test_harness.cpp` | 构建为 `siglip_isolated_harness`，为隔离测试提供 JetStream、模拟 RPC 和状态检查 |
| `siglip_worker/test_jetstream_redelivery.sh` | 使用指定 JPEG 和临时 JetStream，覆盖重投、幂等、durable 和写盘失败恢复 |
| `siglip_worker/benchmark_image_encoder.cpp` | 构建为 `siglip_hardware_benchmark`，传入 Worker 配置和 JPEG 测图像编码延迟 |

```bash
bash scripts/siglip/run_board_tests.sh /path/to/reference_dataset /path/to/sample.jpg
```

数值对照需要包含 `data/manifest.jsonl`、源图、预处理原始 RGB 数据和 `results/board_001/image/Result_*/image_embeds.raw` 的参考目录。硬件测试需要 QTI/GStreamer 插件、QNN runtime 和图像编码模型。板端入口构建 `build-review-siglip`，日志写入 `output/siglip_worker`。隔离 JetStream 默认使用本地端口 45223，可通过 `SIGLIP_TEST_NATS_PORT` 修改。

## 已归档的测试

已移除旧 Color8、旧 PPE/Stacklight 和独立 Gesture 的 CTest 注册与源码。Light 回归保留了合成检测、置信度和 NMS 等可复用逻辑，现役 PPE／Gesture 继续使用独立回归。历史用例与实验判据见 [实验逻辑归档](EXPERIMENTS_ARCHIVE.md)，历史源码可从 Git 查阅。

## 后续需求与 Bug 修复的任务目录规范

**后续每新增一个功能或修复一个 Bug，都必须在 `tests/` 下建立对应的独立功能目录；当次任务使用和生成的测试、复现、诊断、验收脚本，以及日志、报告和结果，统一收纳到该目录。** 不再把临时文件散放在 `tests/` 根目录，也不要混进其它功能目录。

目录使用能说明功能或问题的名称，例如 `rtsp_reconnect/`、`alarm_image_binding/`。同一功能的后续任务继续使用该功能目录，以“日期 + 任务简名”区分每次任务；同次任务的多轮实验按运行批次分开，避免覆盖先前结果。

示例结构（仅为命名和组织示例，不代表已经执行这些测试）：

```text
tests/
  rtsp_reconnect/                       # 一个功能 / 问题一个目录
    README.md                          # 功能说明、任务索引、长期回归入口
    regression/                        # 经确认需要长期维护的回归代码
    20261108_fix_reconnect/             # 当次需求或 Bug 修复任务
      README.md                        # 任务目标、复现条件、脚本索引与运行方法
      scripts/                         # 本次所有测试 / 复现 / 诊断 / 验收脚本
      fixtures/                        # 本次必要的输入样本、测试配置
      runs/
        01_before_fix/                 # 修复前的复现轮次
          logs/                        # 命令输出、标准错误、运行日志
          results/                     # 指标、JSON、截图等实验结果
        02_after_fix/                  # 修复后的验证轮次
          logs/
          results/
      REPORT.md                        # 本次结论、修复前后对照、遗留问题
```

按实际需要创建子目录，不预建空目录或无内容的占位文件。已有核心测试仍按本索引维护；新增任务采用上述结构。

### 当次任务必须记录什么

- **任务 README**：需求或 Bug 描述、复现条件、预期行为、环境与版本、模型/配置等必要输入；逐个说明脚本的用途、参数、执行顺序、前置条件、输出位置及通过/失败判据。
- **完整执行记录**：将本次实际运行的脚本和每轮日志、报告、结果放入任务目录；包含失败轮次、修复前后对照和中间排查记录，不只留下最后一次成功输出。调用已有公共脚本时，在 README 中索引其路径和实际命令，不复制一份公共脚本。
- **任务报告**：说明测试逻辑、关键代码或断言、实际实验条件、观察结果、问题原因及修复依据；逐项标明通过、失败、未执行或未闭环，并链接对应运行批次和证据。不能把“脚本执行结束”当成验收通过。
- **产物去向**：新脚本优先支持指定输出目录，将输出写入对应 `runs/<批次>/`。现有程序必须在 runtime/output 等固定位置生成文件时，将与本任务有关的日志和结果收集到任务目录，并记录来源路径和采集时间。

### 任务完成后的归档与清理

执行期间先在任务目录内收齐脚本、日志、报告和结果，便于复盘；任务完成后再整理，遵循本项目“保留知识与必要回归、删除无用实验脚本”的原则：

1. 将有价值的测试思想、关键逻辑、实验条件、结果和踩坑经验整理进本任务 `REPORT.md`；跨任务可复用的结论再提炼到 `docs/engineering-notes/` 对应专题，并互相链接。
2. 确需长期运行的回归代码放入功能目录的 `regression/`，在功能 README 中索引；需要时接入 CMake/CTest，确保输入、调用路径和依赖完整。
3. 一次性部署包装、固定现场路径的探针、重复或无维护价值的脚本，在关键逻辑已写入报告后删除；完成归档后清理无保留价值的重复日志和生成产物。报告必须说明最后保留的证据与已清理内容，不能留下指向已删除文件的有效证据链接。
4. 更新功能 README 的任务索引；新增长期回归入口时同步更新本文件。最终目录保留清楚的任务记录和必要代码，不长期堆积每次实验的全部临时产物。

**本地归集与 Git 跟踪需要分别检查。** 当前项目的 `*.log` 规则会忽略新日志；需要随仓库提交的任务日志，须明确加入 Git（例如 `git add -f -- tests/<功能>/<任务>/runs/<批次>/logs/<文件>.log`），并检查暂存清单。不能因为文件已经放进任务目录，就认为它已同步到 GitHub。
