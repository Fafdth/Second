# Second 离线依赖包

适用于 Linux x86_64、Python 3.12、glibc 2.17 或更新版本，以及已安装 `torch 2.6.0+cu124` 的环境。包内包含 LOREAL 基线使用的依赖和与该 PyTorch 对应的 `torchvision 0.21.0+cu124`。Python 包来自 PyPI，torchvision 来自 PyTorch 的 CUDA 12.4 索引。[基线源码](https://github.com/Fafdth/Second/tree/6c6e592a3ea02327e12a446ddf1c4d1b5fc8b191) · [torchvision 来源](https://download.pytorch.org/whl/cu124/torchvision/)

下载此分支的 ZIP，将文件上传到 `~/dataStorage/faf/Second`，激活已经可以使用 4090 的 `FAF` 环境后在该目录执行。

```bash
python -m zipfile -e Second-offline-deps.zip .. &&
python -m pip install --no-index --find-links ../Second-offline-deps/wheels \
  -r requirements-baseline.txt 'torchvision==0.21.0+cu124' &&
python -c 'import train; train.register_custom_modules(); print("LOREAL imports OK")'
```

需要核对轮子文件时，可在解压出的 `Second-offline-deps` 中运行 `sha256sum -c SHA256SUMS`。用 PyTorch 2.6.0 的 CPU 版本验证了离线安装和 LOREAL 导入。CUDA 对应的 torchvision 来自官方 wheel，并通过发布方的 SHA-256 校验。
