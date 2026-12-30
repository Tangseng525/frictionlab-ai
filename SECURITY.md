# Security Policy

## 支持的版本

| 版本 | 是否接收安全修复 |
|---|---|
| `3.0.x` | 是 |
| `2.x` | 建议升级至 `3.0.0` |
| `1.x` | 否 |

## 安全与隐私设计

- **完全离线运行**：FrictionLab AI 桌面应用与 Windows 安装包在本地完成 CSV 解析、ONNX Runtime 推理与 3D 运动重建，不联网、不遥测、不上传任何实验数据。
- **反序列化与模型加载**：PyTorch 检查点加载强制使用 `weights_only=True`；发布版默认优先采用 ONNX Runtime 推理后端。
- **隐私保护**：公开仓库历史严格匿名，不包含个人姓名、学号、手机号或私有配置（`team_local.json` 已被 `.gitignore` 忽略）。

## 报告漏洞

如发现潜在安全问题（例如异常 CSV 导致的崩溃/越界、依赖漏洞或打包风险），请通过 GitHub Security Advisories 私下提交，或创建标注 `security` 的 Issue，并附上复现步骤与预期影响。请勿在公开 Issue 中粘贴包含敏感数据的原始实验文件。
