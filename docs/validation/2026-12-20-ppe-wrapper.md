# 165 板端 PPE Wrapper 验收记录（2026-12-20，UTC）

**未通过，保留 CPU 三槽默认路径。** 本地与板端工作目录的四个修改文件 SHA-256 一致。原服务程序已还原，SHA-256 为 fa38169828f2131705896ac2d95bd9d0bd8b76e06c29a0b981670c0aabf22927，实验用 systemd 临时配置已移除。

## 范围与测试

AIBOX_PPE_WRAPPER=1 使用独立 GstBuffer、独立 GstMemory 和复制的 FD 引用同一 NV12 DMA-BUF，通过 parent meta 保活原帧。此处无 CPU 像素复制，未验证驱动内部是否复制。AIBOX_DMA_TRACE=1 以设备号和 inode 关联两侧主机引用。AIBOX_OSNET_KEEP_IMPORTS=1 可选保留每个上下文最多 96 个 OpenCL 导入。

| 场景 | 结果 |
| --- | --- |
| 编译及独立 GLES 测试 | 300 个 tensor，11 次 flush，PTS 和电平校验通过。日志有 300 次输入 Surface 销毁 |
| 直接共享 GstMemory | 叠加阶段内存映射失败，放弃该变体 |
| 独立 FD，逐帧释放 CL 导入，run-7wm73idp | 主动断流前已有两次 GPU 页错误，其中一次内核标记已释放 cl_buffer_map |
| 独立 FD，缓存 CL 导入，run-03wdqf59 | 12 路运行，按进程和连接切断 7 路 RTSP。首轮 13.78 秒恢复 7 路，再过 4.1 秒确认全部 12 路新推理。第二轮出现 GPU 页错误即停止 |

09:30:40，进程 71655 的 q_inf_ppe_detec 上下文线程 71824 读取 0x40385FE000，KGSL 标记此前释放的 egl_image 区间 0x4038400000–0x40386FD000。缓存版本采样显示 82 次 CL 导入，0 次释放。主机引用的重叠无法证明 GPU 指令并发，也无法从故障地址唯一确定哪一帧或哪个组件先释放。单独复制 FD 或延长 CL 引用均不足以解决问题。

回退启动遇到 msm_vidc 会话达到 32/32。进程退出后 debugfs 仍显示 12 个 Decoder 实例，恢复待重启核验。后续建议在隔离环境关闭 OSNet 的 OpenCL 路径复测相同负载，并记录 GLES 完成栅栏与销毁顺序。

本地证据见 output/ppe_wrapper 下的 build.log、hw.log、stress.py、stress3.log、fault2.log 和 fault3.log。
