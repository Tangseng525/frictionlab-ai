# 素材与开源组件来源（CREDITS）

本项目在 Blender 3D 影片、桌面工作台界面与图标中使用了以下公开素材与开源组件，全部为可自由再分发或课程学习允许的许可：

## 3D 场景与环境素材

| 素材 | 来源 | 许可 | 用途 |
|---|---|---|---|
| `assets/hdri/studio_kontrast_04_4k.hdr` | [Poly Haven — studio_kontrast_04](https://polyhaven.com/a/studio_kontrast_04) | CC0 1.0 | Blender Cycles 环境光与金属/冰面反射 |
| `assets/pbr/ice/Ice003_*` | [ambientCG — Ice003](https://ambientcg.com/view?id=Ice003) | CC0 1.0 | 冰面 Color / Roughness / NormalGL / Displacement 贴图 |
| `assets/pbr/metal/Metal011_*` | [ambientCG — Metal011](https://ambientcg.com/view?id=Metal011) | CC0 1.0 | 滑块与基座的拉丝金属贴图 |
| `src/blender_scene.py` | 本项目自写（Blender 5.3 · Cycles OptiX GPU 渲染） | 项目开源许可 | 金属滑块与冰面场景、灯光、相机与 150 帧动画 |
| `assets/blender/viewport_plate.jpg`、`viewport_slider.png`、`viewport_reflection.png`、`viewport_meta.json` | 本项目自写（`blender_scene.py --mode viewport` 渲染 + `make_viewport_assets.py` 后期） | 项目开源许可 | 桌面端 CSV 实时 3D 视口的冰面背景板、透明金属滑块、冰面倒影与相机投影元数据（辉光 / 暗角 / 阴影在 Qt 中实时合成） |
| `src/blender_scene.py` 中的运动学 | 样例 020 的力 / 三轴加速度 / 三轴角速度名义位移重建 | 项目开源许可 | 滑块推进、竖向与横向微动（非真实位移计量） |

## 界面字体

| 字体 | 来源 | 许可 |
|---|---|---|
| Inter（400 / 500 / 600 / 700 静态实例） | [Google Fonts — Inter](https://github.com/google/fonts/tree/main/ofl/inter)（rsms/inter） | SIL Open Font License 1.1 |
| Inter Tight（500 / 600） | [Google Fonts — Inter Tight](https://github.com/google/fonts/tree/main/ofl/intertight) | SIL Open Font License 1.1 |
| JetBrains Mono（400 / 700） | [Google Fonts — JetBrains Mono](https://github.com/google/fonts/tree/main/ofl/jetbrainsmono) | SIL Open Font License 1.1 |

`assets/fonts/static/*.ttf` 由可变字体通过 fontTools `varLib.instancer` 固定字重生成，保证 Qt 在不同平台上的字重一致性。

## 界面图标与背景

- 导航栏 4 枚 3D 玻璃图标（`assets/icons/read|batch|overview|model*.png`）与品牌 Logo（`logo*.png`）为本项目使用图像生成工具生成的原创素材，随后用连通域抠图去除纯色背景，风格参考「Vivid 3D Glass App Icons for Dark Mode」。
- 桌面背景 `assets/ui/backdrop.jpg` 由本项目的 Blender 渲染帧（样例 020 末段暖光帧）经高斯模糊、冷调压暗生成。
- 3D 影片 `assets/blender/frictionlab_ice_slide.mp4`（1280×720 · 30 fps · 5 s）与海报 `poster.jpg` 均由 Blender Cycles 渲染。

## 开源软件

- PyQt5 5.15（GPL v3）与 Qt 5.15（LGPL v3）— 桌面应用框架。注意：PyQt5 为 GPL，课程/开源使用无碍；如未来闭源商用分发，建议迁移至 LGPL 的 PySide6。
- ONNX Runtime 1.20（MIT）— 无 PyTorch 环境的 PGAP-Net 5 折推理（`outputs/models/pgap_seed42_fold*.onnx`，数值与 PyTorch 一致）；旧版视频面板已移除
- NumPy / pandas / SciPy / scikit-learn / joblib / PyTorch — 机器学习与数据处理
- Blender 5.3（GPL）— 3D 场景建模、动画与 Cycles 渲染
- Matplotlib / Plotly / Streamlit — 报告图表与早期网页演示版

> 说明：桌面 3D 视口按当前 CSV 的力与惯性信号实时重建（`src/motion3d_pane.py` 的 `Motion3DPane`，30 fps）：背景板、金属滑块与倒影为 Blender Cycles 预渲染素材，固定机位下的接触阴影、LED 辉光、冰尘粒子与流光扫掠在 Qt 中按当前 CSV 实时合成；推进曲线平滑且强制单调，滑块贴冰面沿轨道直线稳定滑行（微动仅保留极小幅度的阴影/倒影呼吸）；Blender Cycles 参考影片为样例 020 的离线渲染。两者均为**名义位移可视化演示**，不能替代位移编码器或高速相机的真实运动计量。
