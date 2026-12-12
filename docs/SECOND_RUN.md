# 在 PyCharm 远程终端跑 LOREAL 基线

首轮实验使用 OxfordPets、96×96 输入、每个基类 16 张训练图和 seed 1。脚本依次训练标准分辨率 CoOp、低分辨率 CoOp 和 LOREAL 蒸馏模型，然后输出基类和新类结果。[论文项目](https://xuc865.github.io/loreal/index.html)

## 从头离线运行

在已装好依赖的 `FAF` 环境使用离线入口。把解压的图片、作者的划分和原版 CLIP 权重放到下列路径。

```text
~/dataStorage/faf/fgvc-data/
├── oxford_pets/
│   ├── images/
│   └── split_zhou_OxfordPets.json
└── weights/
    └── ViT-B-16.pt
```

此前成功启动过训练时，可以从默认缓存复制权重。

```bash
mkdir -p ~/dataStorage/faf/fgvc-data/weights
cp -n ~/.cache/clip/ViT-B-16.pt ~/dataStorage/faf/fgvc-data/weights/
```

首次准备权重时，在能联网的电脑手动下载后上传到 `weights/`。ViT-B/16 权重的 SHA-256 是 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。[下载 OpenAI CLIP ViT-B/16](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) · [下载 CoOp 划分](https://drive.google.com/file/d/1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs/view)

```bash
cd ~/dataStorage/faf/Second
bash scripts/run_oxfordpets_offline.sh
```

离线入口先检查划分引用的图片和权重校验值，缺文件或校验失败时会报出路径。每次运行的日志和检查点集中放在 `runs/history/loreal-offline-*`。完成后，在 `results/` 会生成一份文本，写有低分辨率 CoOp 和 LOREAL 的 Base、New、H 和实验设置。终端最后一行给出这份文件的路径。如果数据放在其他目录，可以把包含 `oxford_pets/` 和 `weights/` 的目录作为脚本的第一个参数。

如果已有本机生成的检查点，可以用 `--resume` 指定原实验的目录。脚本会把检查点复制到新目录，已训练完的阶段从评估继续。续跑时沿用原来的实验参数。

```bash
bash scripts/run_oxfordpets_offline.sh --resume runs/history/loreal-offline-XXXXXX
```

也可以从已经完成的运行导出成绩。下面的命令查找最近完成的 `seed=2` 交叉熵消融，同时搜索以前的 `runs/loreal-offline-*` 和新的 `runs/history/`。

```bash
python scripts/export_oxfordpets_results.py --seed 2 --ce-only
```

如果知道具体的运行目录，可以把目录路径传给 `export_oxfordpets_results.py`。

## 分类间隔约束实验

用 `--reuse-baselines` 复用同一个种子和分辨率的两份 CoOp 检查点，从第三阶段重新训练。分类间隔约束在低分辨率 CoOp 判对的训练样本上生效，惩罚 LOREAL 缩小正确类别与最高错误类别之间的分数差。

```bash
SEED=2 RES=96 SHOTS=16 LOREAL_COEF_MARGIN=0.1 \
  bash scripts/run_oxfordpets_offline.sh --reuse-baselines runs/loreal-offline-XXXXXX
```

`LOREAL_COEF_MARGIN` 默认是 `0.0`。开启后，完整结果会导出到 `results/` 下文件名含 `margin` 的文本。

## 准备 Python 环境

在 PyCharm 的远程终端进入项目目录。下面以支持 CUDA 12.8 的驱动为例，创建独立的 Conda 环境。

```bash
cd ~/dataStorage/faf/Second
nvidia-smi
conda create -n second-loreal python=3.12 -y
conda activate second-loreal

python -m pip install 'torch==2.8.0' 'torchvision==0.23.0' \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-baseline.txt
python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

最后一条应输出 `True` 和 GPU 型号。PyCharm 的项目解释器也可选用这套 Conda 环境。

## 准备 OxfordPets

把图像与作者使用的类别划分放到仓库旁边。已有数据时，可将 `DATA_ROOT` 指向包含 `oxford_pets/` 的目录。[作者的数据说明](DATASETS.md)

```bash
export DATA_ROOT="$(cd .. && pwd)/fgvc-data"
mkdir -p "$DATA_ROOT/oxford_pets"

curl -fL --retry 2 https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz \
  -o "$DATA_ROOT/images.tar.gz" && \
  printf '%s  %s\n' 5c4f3ee8e5d25df40f4fd59a7f44e54c "$DATA_ROOT/images.tar.gz" | md5sum --check - && \
  tar -xzf "$DATA_ROOT/images.tar.gz" -C "$DATA_ROOT/oxford_pets"

gdown 1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs \
  -O "$DATA_ROOT/oxford_pets/split_zhou_OxfordPets.json"
```

数据最终应位于 `$DATA_ROOT/oxford_pets/images/` 和 `$DATA_ROOT/oxford_pets/split_zhou_OxfordPets.json`。第一次训练会下载并校验 OpenAI CLIP ViT-B/16 权重，缓存目录是 `~/.cache/clip`。

## 重复基线实验

在已激活环境的项目终端执行。

```bash
SEED=2 bash scripts/run_oxfordpets_offline.sh
SEED=3 bash scripts/run_oxfordpets_offline.sh
```

每个种子的成绩文件都会出现在 `results/`，文件名包含分辨率、种子和实验类型。

## 代码来源

`loreal-upstream` 标签指向作者的原始提交 `3bfc0d7710a4b8b5a3caf3204595d34bc5c8d33b`。Second 增加了本说明、启动入口、CLIP 词表和一处教师分支 FP32 兼容修复。正式实验使用作者的 ViT-B/16 配置。[LOREAL 源码](https://github.com/xuc865/loreal/tree/3bfc0d7710a4b8b5a3caf3204595d34bc5c8d33b) · [CLIP 词表来源](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/bpe_simple_vocab_16e6.txt.gz) · [OpenAI CLIP 许可证](../clip/LICENSE.openai)
