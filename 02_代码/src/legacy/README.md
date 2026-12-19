# 归档：旧版 Streamlit 网页演示

- `streamlit_app.py` 为课程早期的网页演示版（PyQt5 本地桌面版出现前的原型），不再作为主要交付入口。
- 主要入口：`python src/desktop_app.py`（或双击 `02_代码/启动工作台.bat`）。
- 旧版网页演示的业务规则（质量门、诊断、不确定性等）已统一从 `src/core/rules.py` 导入，避免多处实现不同步。
- 如需运行：`pip install -r requirements-dev.txt && streamlit run src/legacy/streamlit_app.py`（可选）。
