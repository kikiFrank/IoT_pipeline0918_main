# 人体轨迹、OSNet 与最佳人脸

当前本地统一快照在 12 个相机槽位配置 Face 和 Body 名单，开启 Tracking、单盒本地采样、进程内 AdaFace 及独立 OSNet Worker。12 月 14 日正式服务实测使用了该日部署的单盒配置。下文第 1–5 节的独立轨迹与最佳人脸上报语义对应旧上报路径 `tracking.enabled=1`、`local_sample_output=0`、`uplink_16dec=0`。 [统一快照](../../config_snapshots/unified_rtsp/pipeline_unified_rtsp.txt) · [运行手册](../engineering-notes/08_face_reid_runbook.md) · [12 月 14 日板端记录](../../tests/face_reid/20261214_single_box/REPORT.md)

## 单盒本地模式

当前快照将 `[tracking]` 的 `enabled` 和 `local_sample_output` 显式设为 1，`uplink_16dec` 为 0。Supervisor 对未声明的两个启用开关分别按 0 处理。单盒模式按 `face_cameras` 和 `body_cameras` 名单取样，发布轨迹位置，把最佳人脸和人体特征留在本地。若启用全图隐私绘制，仍按 Face 配置运行。 [配置校验](../../tools/rtsp_supervisor.py)

```mermaid
flowchart LR
    T["单镜 ByteTrack 与逻辑轨迹"] --> F["人体上部 ROI · SCRFD"]
    F --> G["唯一归属与几何预检 · BGR 对齐"]
    G --> Q["eDifFIQA 排序 · 能更新时提取 AdaFace"]
    T --> B["原帧人体框 · OSNet 与等比小图"]
    B --> S["五项质量 · 最佳单帧与 Top-3"]
    S --> I["同进程共享身份库 · 同镜冲突排除"]
    Q --> W["确认轨迹结束后异步写样本"]
    S --> W
    I --> W
    I --> V["Live View 显示正式号或 T 暂定号"]
    T --> P["位置事件"]
```

- 人脸按置信度 0.50 和双眼水平间距相对脸宽的 0.10–0.18 区间计算几何分，零分跳过。模型原始分相同时选几何分较高、帧号较小的样本。
- 人体区分同镜短断重接与跨轨身份复用。轨迹确认和身份确认分开处理。采样和入库条件详见 [ReID 策略](../../config_snapshots/unified_rtsp/tracking/reid_policy.txt)。当 `gallery_capacity` 与 `gallery_ttl_seconds` 均为 0，进程不按总人数或空闲时长回收身份。重启清空内存图库，不同运行周期的同号身份没有关联。
- [身份管理](../../src/reid/BodyIdentityManager.cpp) 按来源轨迹和模板两层打分。[画面叠加](../../plugins/trackidoverlay/track_id_overlay.cpp) 优先显示人体 ROI 的 `box-person-id` 数字部分，例如 `P000006` 显示为 `6`。仅有 `box-temporary-id` 时显示 `T` 加数字。两者均空时保留检测框。ByteTrack 的 `tracking-id` 仅供内部跟踪。
- [写入器](../../src/media/TrackSampleWriter.cpp) 在 `media_dir` 下分 `best_face`、`best_body` 两类，每类每条已确认逻辑轨迹至多一组 JPEG、512 维 Float32 NPY 和 JSON。向量与图片取自同帧，Top-3 聚合向量只用于内存检索。组目录按相机、UTC 日期和 `session_track_frame` 命名。写入器按每类 64 MiB、24 小时、磁盘最低剩余 256 MiB 回收自有样本，队列上限为 128 组和 6 MiB 图像。
- [165 板测试记录](../../tests/face_reid/20261214_single_box/REPORT.md) 区分合成回放、历史向量、实流与完整硬件联调。

## 1. 运行边界

`[tracking]` 控制轨迹聚合与两条上报链。上报模式不生成盒内身份，画面保留检测标注，不显示临时轨迹编号。单盒本地模式支持同盒跨镜关联，不查询人脸库。正式服务配置与测试快照分开管理。

```mermaid
flowchart TB
    S["Supervisor 解析 TXT、校验模型与相机"] --> C["主进程 · 多路 NV12 与帧时钟"]
    C --> D["检测模型 · 人体候选"]
    D --> P["PpeTracking · 每路 ByteTrack"]
    P --> T["TrackManager · 按相机和会话维护轨迹"]
    P --> R["公开检测结果 · 按配置串接 Light"]
    R --> V["全帧 SCRFD · 打码元数据"]
    V --> O["标注流、检测事件、原有抓拍"]
    R -. "允许时共享原帧" .-> L["SigLIP2 Scene · 原协议"]
    T -->|"人体名单 · 选择本帧目标"| B["OsNetProducer · GPU 裁剪"]
    B -->|"共享槽"| W["aibox_osnet_worker"]
    W -->|"512 维结果"| T
    V <-->|"person-roi / face-sample"| T
    V -->|"人脸名单 · 原帧人体区域"| F["ROI SCRFD → 五点对齐 → FIQA → AdaFace"]
    F -->|"候选与原图坐标"| T
    T --> Q["有界队列 → Core NATS"]
    Q --> M["aibox-mqtt-client → MQTT"]
```

箭头含控制流。全图与局部 SCRFD 在 `qtifaceinfer` 内承担不同职责。局部识别读取同帧原始像素，全图结果供隐私绘制。局部裁剪不会从已打码的 RTSP 重新解码。关闭场景、Light 与更改跟踪名单互相独立。

| 入口 | 负责的状态与调用 |
|---|---|
| [Supervisor](../../tools/rtsp_supervisor.py) 的 `tracking_environment`、[配置加载](../../tools/rtsp_config.py) | 检查重复或未知相机、模型依赖与设备参数。为 CNN 传入运行环境，按需启动 OSNet Worker |
| [main.cpp](../../main.cpp) 的 `TrackingRun`、[构图器](../../src/pipeline/GstPipelineBuilder.cpp) | 管理一次运行的聚合器，在 PPE 的 `qtimetamux` 后装探针，为人脸插件绑定两个信号 |
| [PpeTracking](../../src/pipeline/PpeTracking.cpp)、[跟踪接口](../../include/aibox/pipeline/TrackManager.hpp) | 每相机独立跟踪，复制位置值、传帧标识与 epoch。对同一帧先观察，再选择人体目标 |
| [TrackManager](../../src/pipeline/TrackManager.cpp) 的 `Observe / Select / BodyResult / Roi / Candidate` | 管理轨迹、两种候选及其时间戳。异步回调回到原会话。`Publish` 在线程中编码和发送 |
| [CaptureTimestampTracker](../../src/detection/CaptureTimestampTracker.cpp) | `Lookup` 查询非消费式帧时间记录，与既有 `Take` 共存。时间来自盒端探针，不能据此假设相机曝光时钟已同步 |

## 2. 人体候选与生命周期

PPE1123 和历史 PPE1210 以 `human` 与 `gesture` 作为人体候选，当前本地 MOT17 检测只输出 `human`。支持私有候选的后处理用 `AiboxTrackPerson` 标记低于公开阈值且达到跟踪下限的框，跟踪探针在合帧后取走私有元数据。独立轨迹可包含这类续轨观测。公开检测使用所选模型的阈值，PPE1123 为 0.70，MOT17 描述为 0.30。 [模型契约](data_contracts.md) · [跟踪探针](../../src/pipeline/PpeTracking.cpp)

| 参数 | 当前实现与含义 |
|---|---|
| 检测门槛 | 跟踪候选 0.10，高分匹配与新建 0.50，首轮匹配代价阈值 0.80。人体余弦相似度的 0.80 是另一项参数 |
| ByteTrack | `frame-rate` 为 6、7 或 8，`track-buffer=90` 按 30 Hz 缩放。8 Hz 下对应 24 个漏检周期。配置不限制源视频 FPS |
| 聚合器 | 每路最多 128 个活动条目。不同观测帧累计 5 次起报，无需特征。普通更新在每相机间隔达到 330 ms 的观察轮批量生成 |
| 时钟 | 生命周期、调度与过期使用单调时钟。`timestamp_ms` 取帧采集时间。帧回退、epoch 或画幅变化会结束旧会话。重复帧不重复计数 |

```mermaid
stateDiagram-v2
    [*] --> Tentative
    Tentative --> Active: 累计五次观测并发 start
    Tentative --> Active: 首条向量重接已起报的旧轨
    Tentative --> [*]: 超时且未起报
    Active --> Active: 有观测时按相机节奏 update
    Active --> Missing: 暂无观测
    Missing --> Active: 未满三秒且同 ID 恢复或同镜重接
    Missing --> Closed: 距末次观测已满三秒
    Active --> Closed: 会话重置或正常停机
    Missing --> Closed: 会话重置或正常停机
    Closed --> [*]: end 后可附一张最佳人脸
```

上图的 Missing 是便于理解的逻辑状态，代码以 `seen` 和当前时间计算。聚合器的 `Close` 方法还会为每个会话排入 `session_end`，普通单轨超时仅结束该轨。消息是尽力投递，异常退出时接收方仍需独立超时回收。

**键的作用域**　跟踪器的数值 ID 只在单镜局部有效。对外 `objects[].id` 是轨迹 UUID，`track_id` 在人脸侧引用它。关联使用 `device_id + camera_id + session_id + 轨迹 UUID`。`epoch` 用来阻止晚到回调写入新会话。画面标号、告警 ID、人脸 `object_id` 和服务器全局人员 ID 均有独立用途。

## 3. 人体特征与同镜重接

[OsNetProducer](../../plugins/osnet/OsNetProducer.cpp) 只给本轮选中的人体做 GPU 预处理。新模式将结果送入 `AcceptBody`，跳过旧 `PersonAssociation` 共享图库。模型输入为 RGB，张量高 256、宽 128。它与人脸用的 BGR 张量完全分开。

```mermaid
flowchart TD
    A["同相机同帧候选"] --> B{"在人体名单且满足采样条件？"}
    B -->|否| N["继续发位置"]
    B -->|是| C["优先无样本、较早尝试、面积乘置信度较大"]
    C --> D["GPU 人体裁剪 → OSNet → L2 归一化"]
    D --> E{"epoch、请求帧、时限有效？"}
    E -->|否| N
    E -->|是| F{"未起报且首次得到人体向量？"}
    F -->|是| G["仅检索同相机已消失且时空接近的旧轨"]
    G --> H{"最高余弦及领先差满足条件？"}
    H -->|是| I["沿用旧 UUID、命中数、历史样本与更优脸"]
    H -->|否| J["保留独立轨迹"]
    F -->|否| K["保存最近三条向量"]
    I --> K
    J --> K
    K --> L["下一条位置或结束消息附本次新向量"]
```

- 采样下限为宽 24、高 60、置信度 0.50。相机选择间隔至少 350 ms，同轨再次尝试至少 600 ms，已有样本后距上次成功至少 5 秒。实际频率还受帧率、拥挤度和 Worker 可用性影响。
- 只接收匹配当前请求且尝试后不超过 2 秒的结果。待选旧轨末帧须早于新片段首帧，失联不足 3 秒，中心距离不超过两框较大高度的 1.5 倍。对每条旧轨取最多三个历史向量中的最高余弦值。默认要求最高值至少 0.80，领先次优至少 0.06。
- 已起报的新轨不会事后与另一已发布 ID 合并。人体向量仅保存在内存的短窗口。`dirty` 控制增量输出，新增多条时仅携带最新一条及其实际采样时间。没有人体图片消息。

### 本地共享图库与短断轨

同一台设备上的帧同时记录 Unix 毫秒和单调时钟毫秒。对外消息及本地样本使用 Unix 时间。跨镜地面投影对齐、轨迹间隔、复核时效、图库回收使用单调时间，防止系统校时改变相对时序。单调时钟无法修正源视频相位差，仍须同步推送。异步回包继续校验会话、帧号和 PTS。

标定相机在 PTS 有效时，若跟踪帧间隔超过 500 ms、时间倒退，或 PTS 增量与单调时间增量相差超过两倍同步容差，记录 `GROUND_PAUSE`。清空该路旧的位置证据，稳定 1.2 秒后重新累计，期间保留标定场景的纯外观门槛。持续固定的源相位差不能靠此检查发现。

使用本地样本模式时，图中消息输出以实际开关为准。自适应采样打开后不使用固定相机间隔。已发布的片段保持各自 UUID，可以复用原 P 号。仅在同一会话内，用片段首框与旧轨末框、两份一致特征和候选分差验证延迟到达的续轨证据。短时失踪身份预留给续轨。已关轨的近期访问最多保留每路 512 项，保存末框和最后一份向量，不留整帧。历史访问不能恢复已被图库回收的身份。

同镜互斥只依据共同观测帧，包含正式编号确定前的共帧。关轨时把已确认身份传给同帧邻轨。跨镜地面位置矛盾只用于当前判断及最近一次有效的关轨复核。诊断日志中 `eligible` 为可用候选，`blocked` 和 `veto` 对应被排除的最高分候选及原因。仅当解除排除即可唯一通过匹配门槛时，才将新建归因于该排除项。

默认共享图库最多 4,096 个身份，闲置 600 秒过期。每 30 秒回收过期和撤销后无模板的非活跃身份。命中时刷新最近使用时间，保留活跃及短暂丢失的身份。容量用尽时只淘汰最久未用的非活跃身份，全部活跃则拒绝新建。进程内不复用已发出的编号。监控 `BOX_REID` 的 `identities` 查看当前人数，`new` 是累计发号数，不会随回收下降。图库治理不删除本地样本或改变上报协议。

## 4. 同帧人脸选优

```mermaid
sequenceDiagram
    participant P as PPE 探针
    participant T as TrackManager
    participant F as qtifaceinfer
    participant A as InlineAdaFace
    participant Q as 发送线程
    P->>T: Observe 相机、epoch、帧号、PTS、尺寸、人体
    F->>T: person-roi 请求本帧目标
    alt 有可采候选
        T-->>F: 偶数边界 ROI、局部 ID、epoch
        F->>F: 原图 NV12 局部 SCRFD 与坐标回映
        opt 区域内恰有一张可处理人脸
            F->>A: 五点相似变换与 BGR 张量
            A->>A: eDifFIQA-T 评分及 AdaFace 取向量
            A-->>T: face-sample 含图、向量、原始分、帧键
            T->>T: 核对归属并保留同轨最高分样本
        end
    else 无可采候选
        T-->>F: 跳过本次识别
    end
    T->>Q: 确认轨迹结束时先排 end
    opt 有合格候选
        T->>Q: 排入一份同帧最佳人脸
    end
```

1. 人脸名单内每路保留最近 24 帧的观测元数据。帧号、合帧后的 PTS 和尺寸必须一致。每路至少间隔 200 ms，单轨至少间隔 300 ms，置信度至少 0.50。优先较久未取样的轨迹，再按首帧排序。
2. 原图人体框左右各扩宽度的 1/8，向上扩高度的 1/8，下沿止于框顶加约 2/3 框高。裁至原图并按 NV12 偶数边界对齐。[PersonRoi](../../plugins/adaface/PersonRoi.hpp) 核验双平面偏移、步长和长度，回映人脸框及五点坐标。此处理保留现有分辨率，不能恢复上游已缩掉的像素。
3. [FacePrecheck](../../plugins/adaface/FacePrecheck.hpp) 只保留合法框、有限数值与可逆变换检查。使用[统一五点模板](../../plugins/qtifaceinfer/face_preprocess/inverse_affine.hpp)，左眼目标从 (38.2946, 59.6963) 改为 (38.2946, 51.6963)，其余点同样上移 8 像素。CPU 求逆矩阵，[OpenCL](../../plugins/adaface/adaface_preprocess.cl) 依矩阵重采样。没有附加的三段几何质量筛选。
4. [InlineAdaFace](../../plugins/adaface/InlineAdaFace.cpp) 将同一 112×112 BGR U16 输入分别交给 eDifFIQA-T 与 AdaFace。当前每个有效候选都尝试提取特征。回调再次核对所选 ID 和 epoch，人脸中心须唯一落入选中人体框。用原始质量分严格择优，同分保留先到样本。没有绝对入库分数线。
5. 只为已确认且存在候选的轨迹在结束时生成一次图文消息。图像由所选 BGR 张量还原，转为 JPEG 编码所需的 RGB，质量参数 92。人脸向量来自压缩前的同一张对齐脸。长驻人员需等关轨才能出现，首脸实时展示尚需另作产品决定。

## 5. 交接与故障界限

[消息契约](data_contracts.md#7-轨迹与最佳人脸) 记录两种坐标、时间、QoS 和丢弃行为。抓拍、轨迹与场景属于不同链路。开启 tracking 会跳过旧 `FaceCropWriter`，既有异常抓拍仍可写入媒体目录。关闭 tracking 且保留 Face 时，旧写盘路径可恢复。仅关闭 MQTT 转发不会停止检测、取样或本地发布。

关联文档 · [架构决策](../decisions/ADR-0001-local-track-best-face.md) · [生命周期](runtime_lifecycle.md) · [插件接口](plugin_catalog.md) · [模块映射](module_map.md)
