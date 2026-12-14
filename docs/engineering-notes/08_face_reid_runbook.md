# Face 与人体 ReID 运行手册

2026-12-13 · 适用于使用拆分 TXT 的统一 Pipeline 与配套 aibox-mqtt-client。架构见 [跟踪专题](../architecture/face_reid.md)，验收版本见 [165 板记录](../validation/2026-12-13-face-reid.md)。

## 1. 先确定运行模式

| 配置项 | 仓库快照 | 165 隔离测试 | 注意事项 |
|---|---|---|---|
| `tracking.enabled` | 1 | 1 | 控制 TrackManager、选优与轨迹消息。原有逐路跟踪可独立工作 |
| `tracking.local_sample_output` | 1 | 1 | 开启单盒身份关联及本地 Face、Body 样本输出 |
| `tracking.face_cameras` | cam-001 至 cam-012 | cam-001、003、005、006 | 人脸名单。启用后该路 foot_point 为空 |
| `tracking.body_cameras` | cam-001 至 cam-012 | cam-001 至 cam-012 | 人体特征名单。只需位置时，两份名单均可为空 |
| `tracking.fps` | 8 | 8 | 允许 6、7、8。设置跟踪参数，不做解码限速 |
| `face.enabled / draw` | 1 / blur | 1 / blur | 全帧隐私打码随 Face 计划运行。人脸名单只控制新模式的识别 |
| `adaface.enabled / mode` | 1 / in_process | 1 / in_process | 名单启用时要求进程内运行 |
| `osnet.enabled / slots` | 1 / 14 | 1 / 14 | 人体名单非空时需要对应 Worker 和模型 |
| `light.enabled / siglip2.enabled` | 1 / 1 | 0 / 0 | 关闭 Light 解开串联。关闭场景只影响统一入口的 Scene 任务。原告警图片 Worker 单独管理 |
| `tracks_uplink_enabled / best_face_uplink_enabled` | false / false | true / true | 两项属于 MQTT 客户端 TOML 根节点。与推理启用和本地发布分别控制 |

```mermaid
flowchart TD
    R{"tracking.enabled"} -->|"0"| L["既有路径 · Face 开启时检查旧人脸写盘"]
    R -->|"1"| T["逐路人体位置与生命周期"]
    T --> A{"人脸名单非空？"}
    T --> B{"人体名单非空？"}
    A -->|是| F["Face、进程内 AdaFace、固定 BGR 质量模型"]
    B -->|是| O["OSNet 模型与外部 Worker"]
    T --> N["Core NATS"]
    F -->|"有最佳脸"| N
    O -->|"按需附加向量"| N
    N --> U["按 MQTT 两项开关分别转发"]
```

**部署约束**　按真实 slot ID 明确填写两份名单，空值表示无人获准进入该分支。仅计数机位不进名单，仍可产生匿名位置。F 半身机位若暂时禁用识别，当前代码可能按普通机位给出框底脚点，接收方还要按现场角色识别不可靠位置。授权与物理机位应在后续配置中分开表达。

## 2. 改已有配置节并校验

保留[统一快照](../../config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt)的 include、分组、模型路径和原有参数。下例只展示覆盖值，演示一条人脸加人体、另一条仅人体、其余只有轨迹。相机名必须已在 CNN 配置内，列表不得重复。勿将节重复追加到文件末尾。

```ini
[tracking]
enabled=1
face_cameras=cam-005
body_cameras=cam-005,cam-001
fps=8
ediffiqa_model=data/models/face/ediffiqa_t_w16a16_qcs9075_bgr_nhwc.bin
[face]
enabled=1
[adaface]
enabled=1
mode=in_process
[osnet]
enabled=1
[light]
enabled=0
[siglip2]
enabled=0
```

[客户端配置样例](../../../IoT_edge/aibox/crates/aibox-mqtt-client/config.example.toml) 的根节点需分别开启上行。仅在授权机位和隔离 Broker 已确认后启用人脸转发。修改后依现有运维入口重新加载配置，当前没有为此新增远端热切换命令。

```toml
tracks_uplink_enabled = true
best_face_uplink_enabled = true
```

在板上对应的 Pipeline 根目录检查目标快照。执行下列命令只检查配置与文件摘要。

```bash
bash scripts/start_all/start_rtsp.sh --check --config config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt
sha256sum data/models/face/ediffiqa_t_w16a16_qcs9075_bgr_nhwc.bin
```

预期 eDifFIQA-T SHA-256 为 `fdc58328d418096e92357823434583ae0ec98f20e98b44360d8323c98dd30148`。`--check` 只到配置验证。启动时 `preflight` 会对启用人脸名单的模型做摘要校验。将 RGB 文件改名不能替代重新校验。升级模型要同步检查 Supervisor 常量、[内联模型](../../plugins/adaface/InlineAdaFace.cpp)、[QNN 接口](../../plugins/qtifaceinfer/arcface_infer/QnnInferencer.cpp)、进程内预处理和注册端。

| 关键输入输出 | 数值约定 |
|---|---|
| 共用输入 | BGR NHWC U16，112×112×3，共 75,264 字节。像素按 `pixel / 127.5 - 1` 归一化。输入量化 scale `3.051804378628731e-05`，offset `-32768` |
| 质量分 | `quality` 为单值 U16，按 `(q - 1594) × 1.355454878648743e-05` 解码。以原始值排名。转 JSON 时 `face.quality` 限制在 0–1，原值在 `attributes.fiqa_raw` |
| 人脸与人体 | AdaFace BGR 112×112，OSNet RGB 128×256（宽×高）。各自输出 512 维单位向量，跨模型禁止直接比对 |

## 3. 复测顺序

1. 核对主程序、私有跟踪器、`qtifaceinfer`、`qtimlpostprocess_roi`、PPE 1210 后处理模块、OSNet Worker、模型与 Rust 客户端来自配套版本。隔离实例要独立指定状态、媒体、NATS、MQTT、标注端口及运行目录。保留正式进程的所有权锁。
2. 可先在已有板端测试构建中运行下列回归。不同目录分别执行。CTest 应明确列出四个测试，未生成测试目标需先核查 `BUILD_TESTING` 及板端依赖。Python 使用支持 `tomllib` 的环境。
3. 启动隔离订阅与校验器，出现 READY 后启动有时间限制的 Pipeline。确认日志含模型就绪、逐路计数前进，并逐路实际拉取标注视频。隔离复测脚本及端口见 [本次验收](../validation/2026-12-13-face-reid.md)。正式实例由原服务管理，避免额外启动同一套端口。
4. 正常停机时先让 Pipeline 完成关轨，保持接收端在线，记录每路 `session_end`、晚到人脸和退出状态。最后退出临时订阅端并核对占用。进程停止本身不足以证明所有消息已达。

```bash
# Pipeline 根目录
python3 -B -m unittest discover -s tests -p 'test_rtsp*.py'
ctest --test-dir build_tests -R '^(adaface_precheck_test|track_manager_test|person_association_test|ppe_tracking_test)$' --output-on-failure --no-tests=error
# IoT_edge/aibox 根目录
cargo test -p aibox-mqtt-client --lib
```

## 4. 从现象定位

| 现象 | 建议核对 |
|---|---|
| 画面有编号，收不到 tracks | 检查实际 CNN 进程的 `[TRACKS] enabled`、是否满 5 次观测、采集时间、Core NATS 订阅、客户端开关及站点路由 |
| 有轨迹，无人体向量 | 检查人体名单、`[OSNET_READY]`、候选尺寸与置信度、GPU 裁剪、请求帧和超时。比较 `bodies` 与消息向量数，二者不会逐帧相等 |
| 启动报错或无质量分 | 先查 `[EDIFFIQA_READY]`、75,264 字节和 SHA，再查信号是否存在、`roi` 计数及 F 相机匹配。按顺序检查单脸、五点、同帧与归属 |
| 有候选，迟迟没有图 | 有效候选留到关轨。检查 `candidates`、`faces_sent`、`dropped`、对象订阅、等待队列和消息大小。抓拍时间通常早于发送时间 |
| 位置偶尔没有向量、脚点为空 | 向量只在刷新时携带。先看人脸名单及是否触及底部 95%。空值需按 [消息约定](../architecture/data_contracts.md#7-轨迹与最佳人脸) 处理 |
| 磁盘仍在增长 | 跟踪模式跳过旧人脸全量写盘，普通异常抓拍与运行日志仍可能存在。先区分媒体目录、应用日志和内存指标，再按站点策略处理 |

**停用或回退**　仅撤销人脸能力时优先清空人脸名单、停人脸上行，并核对全图打码。撤销人体特征时清空人体名单并关闭 OSNet。仅需匿名轨迹时保留 tracking。整套回退到 `tracking.enabled=0` 前核查 [FaceCropWriter 启动条件](../../main.cpp)，防止旧的全量人脸裁剪落盘意外恢复。更低版本程序若需回退，应连同其插件、配置与配套客户端一起核对。
