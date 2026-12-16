# DroidUp SDK

这里保留了 E1 使用的 DroidUp Python SDK，源版本为 `8c9ddc326875fa29c38d2136858120079ca2d99e`。包版本号中的提交缩写仅用于识别本地快照。原始 `droidup/` 文件未经改写，使用及再分发受各文件头所列 DroidUp SDK 许可约束。

从项目根目录安装。运行时只需要当前仓库的 SDK 和部署环境。

```bash
uv --no-config pip install --python .venv-deploy/bin/python -e ./deploy/sdk
.venv-deploy/bin/python -I -c 'import droidup; print(droidup.__file__)'
```

部署端直接使用本包生成的 `LegServiceStub`，为每次 RPC 显式指定超时。不要直接修改生成的协议文件。升级 SDK 后应重新安装并运行部署测试。
