# Contributing

本仓库当前以方法骨架和接口契约为主。贡献代码时请保持阶段边界，不要把原始校园模型、私有坐标控制点、密码、令牌或未公开数据提交到仓库。

首次验证请使用 Python 3.11，在独立虚拟环境中从仓库根目录运行与 CI 一致的核心检查。测试使用合成数据，无需校园场景文件。

```text
python -m pip install -e ".[runtime,radio-core,test]"
python -m compileall -q src tests tools
python -m pytest -q
```

另有本地场景数据时，可按 `config/example_scene.yaml` 准备输入后运行下面的集成检查。仓库未附带 `data/scene.obj`，直接运行会在几何阶段报文件缺失。请勿将本地输入加入提交。

```text
python tools/run_stage.py --config config/example_scene.yaml --stage all
```

实现真实算法时，应先为新增行为添加脱敏小样例测试，并在报告中说明输入来源、参数、坐标基准和物理参数来源。
