# Pipeline

核对源码、配置快照与板端差异。

## 开发
- 按需复用全局 Skill，视觉开发用 qualcomm-cv-gstreamer-cpp，部署参考 qimsdk-deploy。缺失时查项目文档。
- 主动拆分复杂任务，子代理并行处理独立项。单文件单人写，主代理集成。
- 核对缓冲区生命周期、模型和消息契约。

## 验收
- 按 tests/README.md 回归。板端操作须获授权，由一人协调。
- 区分编译、实流和联调结果，列明跳过项。
- 每次正式验收时，必须将板端实际使用的 Pipeline 及配套 Weston systemd 单元和常驻覆盖文件同步到本地主工作区 `scripts/systemd/`，逐项核对路径、加载顺序及 SHA-256。临时实验配置单独记录，禁止直接纳入正式基线。详见 [systemd 同步与验收](scripts/systemd/README.md)。

## 复盘
重要任务结束前自动复盘。按授权更新项目文档或 Skill，区分实证与推测。无新经验不建文件。
