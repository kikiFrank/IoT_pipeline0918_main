# Pipeline

核对源码、配置快照与板端差异。

## 开发
- 按需复用全局 Skill，视觉开发用 qualcomm-cv-gstreamer-cpp，部署参考 qimsdk-deploy。缺失时查项目文档。
- 主动拆分复杂任务，子代理并行处理独立项。单文件单人写，主代理集成。
- 核对缓冲区生命周期、模型和消息契约。

## Spark 与 165 板 SSH

| 设备 | 地址 | 端口 | 用户名 | 密码与认证方式 |
| --- | --- | --- | --- | --- |
| Spark 主机（SigmaAI / SigmaForge） | `192.168.50.65` | `22` | `visteon` | `Hello123` |
| 165 板（Pipeline 编译和验收） | `192.168.50.165` | `22` | `ubuntu` | `Hello123`。优先使用已验证的本机 SSH 密钥 `~/.ssh/id_ed25519`。 |

```powershell
ssh -p 22 visteon@192.168.50.65
ssh -p 22 -o BatchMode=yes ubuntu@192.168.50.165
```

165 板需要密码认证时，运行 `ssh -p 22 ubuntu@192.168.50.165`，在提示中输入表内密码。

本节的明文凭据仅供本地协作读取。同步到板端时排除本文件，提交或共享前移除明文凭据。

## 验收

1. 在本地 `ai-box_stream_pipeline/` 修改源代码、脚本和配置，保存完整的变更。发现板端配置有差异时，先取回本地比对，再从本地修改并同步。
2. 在当前任务授权范围内，由一人协调板端操作。核对 `scp` 的文件清单、目标工作目录和相对路径，只传本次验收所需的文件。165 板正式运行目录是 `/opt/aibox/pipeline`，测试优先使用独立工作目录。涉及替换正式文件或启停现有服务时，先确认运行实例和回退版本。
3. SSH 登录 165 板，在本次同步的目录编译。统一 RTSP 构建入口为 `bash scripts/board_build_unified.sh`。涉及独立测试目标时按 [tests/README.md](tests/README.md) 运行对应的 CMake / CTest 命令。构建成功后核对实际将要运行的程序、插件和配置路径。
4. 从同一个板端工作目录运行配置预检 `bash scripts/start_all/start_rtsp.sh --check`，再按 [运行生命周期](docs/architecture/runtime_lifecycle.md#2-统一-rtsp-启停) 选择验收入口。正式实例由 `aibox-pipeline.service` 管理，独立运行前确认端口和硬件资源没有冲突。统一 RTSP 实流验收检查 `PIPELINE_READY`、目标相机持续出帧及实际标注流可拉取，按任务核对联调结果。
5. 按 [tests/README.md](tests/README.md) 归档同步清单、构建日志、使用的配置和运行证据，分别标明编译、实流和联调的通过、失败及未执行项。

## 复盘
重要任务结束前自动复盘。按授权更新项目文档或 Skill，区分实证与推测。无新经验不建文件。

## ByteTrack 改动备查
- 2026-12-20 的 `49d5724` 针对遮挡后 Lost 轨迹抢占活跃轨迹的检测框。合成回归见 `plugins/aiboxppetracker/tests/ppe_tracking_test.cpp`，尚未证实第 10 路串号同因。
- `BYTETracker.cpp` 在首轮多轨竞争时增加框高差、底边纵向差及 Lost 时长惩罚，`STrack.cpp` 将 Lost 轨迹的高度变化速度清零。后续以高通原版为基线，单独评估这些改动。
