# 素材与开源组件来源（CREDITS）

本项目在 Blender 3D 影片、桌面工作台界面与图标中使用了以下公开素材与开源组件，全部为可自由再分发或课程学习允许的许可：

## 3D 场景与环境素材

| 素材 | 来源 | 许可 | 用途 |
|---|---|---|---|
| `assets/hdri/studio_kontrast_04_4k.hdr` | [Poly Haven — studio_kontrast_04](https://polyhaven.com/a/studio_kontrast_04) | CC0 1.0 | Blender Cycles 环境光与金属/冰面反射 |
| `assets/pbr/ice/Ice003_*` | [ambientCG — Ice003](https://ambientcg.com/view?id=Ice003) | CC0 1.0 | 冰面 Color / Roughness / NormalGL / Displacement 贴图 |
| `assets/pbr/metal/Metal011_*` | [ambientCG — Metal011](https://ambientcg.com/view?id=Metal011) | CC0 1.0 | 滑块与基座的拉丝金属贴图 |
| `src/blender_scene.py` | 本项目自写（Blender 5.3.1 · Cycles OptiX GPU 渲染） | GPL-3.0 | CNC 冰槽冷台、拉丝不锈钢滑块与黄铜砝码高精建模 |
| `assets/blender/viewport_plate.jpg`、`viewport_sprites.png`、`viewport_reflections.png`、`viewport_meta.json` | 本项目自写（`blender_scene.py --mode viewport` + `make_viewport_assets.py`） | GPL-3.0 | 桌面端 60 fps 17 帧多视角 3D 运动舞台与实时冰面折射 |
| `assets/blender/frictionlab_ice_slide.mp4`、`poster.jpg` | 本项目自写（150 帧 720p 30fps 参考片与 1080p 海报） | GPL-3.0 | 概念展示与模型引擎页内置参考片播放 |

## 界面字体与视觉系统

| 组件 | 来源 | 许可 |
|---|---|---|
| Inter（400/500/600/700） / Inter Tight（500/600） / JetBrains Mono（400/700） | [Google Fonts / rsms](https://github.com/rsms/inter) | SIL Open Font License 1.1 |
| Aurora Telemetry Studio v3.0 矢量徽标与科学仪器组件 | 本项目自绘（纯 PyQt5 `QPainter`，零外部图像依赖） | GPL-3.0 |

## 开源软件

- **PyQt5 5.15**（GPL v3） / **Qt 5.15**（LGPL v3）— 桌面应用框架
- **ONNX Runtime 1.20**（MIT）— 5 折 PGAP-Net v3 离线推理引擎
- **NumPy / pandas / SciPy / scikit-learn / joblib / PyTorch** — 机器学习与数据处理
- **Blender 5.3.1**（GPL）— 3D 建模、动画与 Cycles OptiX 渲染
- **edge-tts**（LGPL） / **ffmpeg** — 汇报视频神经语音合成与转场编码
- **Inno Setup 6** — Windows 中文安装向导构建
- **Matplotlib / python-pptx / XeLaTeX** — 出版级图表、汇报 PPT 与 37 页报告排版

> 边界说明：桌面 3D 视口（`Motion3DPane`）与 Blender 电影参考片均为基于归一化力与惯性信号的**名义位移重建演示**，不能替代真实位移编码器或高速相机计量。
