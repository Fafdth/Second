# 在 PyCharm 远程终端跑 LOREAL 基线

首轮实验使用 OxfordPets、96×96 输入、每个基类 16 张训练图和 seed 1。脚本依次训练标准分辨率 CoOp、低分辨率 CoOp 和 LOREAL 蒸馏模型，然后输出基类和新类结果。[论文项目](https://xuc865.github.io/loreal/index.html)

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

## 运行与查看结果

在已激活环境的项目终端执行。

```bash
bash scripts/run_oxfordpets_baseline.sh
cat runs/loreal-baseline/logs/CoOp_LOREAL/oxford_pets/res96/seed1/lr_base_new_summary.txt
```

总结文件包含 LOREAL 的 Base 和 New 准确率。同目录的 `baseline_lr_base_stage2.log` 和 `baseline_lr_new_eval.log` 分别记录低清 CoOp 的 Base 和 New。首轮完成后，可用 `SEED=2 bash scripts/run_oxfordpets_baseline.sh` 和 `SEED=3 bash scripts/run_oxfordpets_baseline.sh` 重复实验。

## 代码来源

`loreal-upstream` 标签指向作者的原始提交 `3bfc0d7710a4b8b5a3caf3204595d34bc5c8d33b`。Second 增加了本说明、启动入口、CLIP 词表和一处教师分支 FP32 兼容修复。正式实验使用作者的 ViT-B/16 配置。[LOREAL 源码](https://github.com/xuc865/loreal/tree/3bfc0d7710a4b8b5a3caf3204595d34bc5c8d33b) · [CLIP 词表来源](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/bpe_simple_vocab_16e6.txt.gz) · [OpenAI CLIP 许可证](../clip/LICENSE.openai)
