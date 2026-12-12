# GCR-HOT

**异构联邦视觉问答中面向接收端的双向参数更新迁移**

Receiver-Oriented Bidirectional Update Transfer for Heterogeneous Federated Visual Question Answering

GCR-HOT lets clients with 1B and 3B vision-language models exchange updates in both directions. Each client keeps its own LoRA adapters. After local training, it selects two clients of the other size, combines their effective weight changes, transports those changes into its own channel coordinates and fits separate reception coefficients for the key and value projections of four attention layers.

## Reproduce the reported scores

From this repository, run the following commands with Python 3.10 or later. Both commands work without GPUs, weights, data downloads or third-party Python packages.

```bash
python -m repro.scores
python -m federation plan
```

The first command recomputes the scores and diagnostics from the released measurements. The second shows the collaboration graph sizes for both benchmarks and all four configurations.

| Client-averaged local score, Self (%) | DRAKE | HFLB |
|---|---:|---:|
| **GCR-HOT** · top two, relevance weights | **68.652** | **81.879** |
| Same selection, equal weights | 68.905 | 81.658 |
| Random pair, equal weights | 68.626 | 81.695 |
| Fully connected with same-size factor averaging | 66.377 | 80.851 |
| Highest of nine historical baselines | 67.011 (FedMosaic) | 80.986 (SFT) |

Bold identifies the fixed configuration. Each client contributes the mean of four task scores, then the benchmark averages over clients. The comparisons use one seed (1). The paper reports +1.641 and +0.893 percentage points by subtraction of the displayed scores. The script also prints the unrounded differences. The fully connected reference changes both the source pool and same-size aggregation. The residual analysis measures how closely one coefficient per layer reproduces the applied update on the existing trajectory. It does not measure an accuracy gain from separate coefficients.

## Run training and evaluation

The source code here implements the training schedule, calibration, client selection, update transport, reception, and evaluation orchestration. It imports the [FedMosaic model and evaluation backend](https://github.com/snumprlab/fedmosaic/tree/83bd47bed1ae16d62a292d66eb7315f97b1792dc). Use separate checkouts. The example below assumes Linux, a BF16-capable CUDA GPU and a CUDA 11.8 build environment.

```bash
git clone https://github.com/zgh1216820-coder/GCR-HOT.git
git clone https://github.com/snumprlab/fedmosaic.git
git -C fedmosaic checkout 83bd47bed1ae16d62a292d66eb7315f97b1792dc
cd GCR-HOT
conda create -n gcr-hot python=3.10 -y
conda activate gcr-hot
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install packaging ninja wheel
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.5.8 --no-build-isolation
python -m unittest discover -s tests -v
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd ../fedmosaic
```

Follow the [upstream data setup](https://github.com/snumprlab/fedmosaic#dataset-setup) for [DRAKE](https://huggingface.co/datasets/SNUMPR/DRAKE) and [HFLB](https://huggingface.co/datasets/SNUMPR/HFLB). The programs expect `dataset/<task>/train/dataset-<id>.json`, the corresponding test files, images at the paths specified in the shards, and the original scenario JSON files. Use the [1B](https://huggingface.co/thkim0305/llama3.2_1B_vl) and [3B](https://huggingface.co/thkim0305/llama3.2_3B_vl) checkpoints. For local copies pass `--models /path/to/models` to the preparation step, with subfolders named `llama3.2_1B_vl` and `llama3.2_3B_vl`. Run the remaining commands from the FedMosaic checkout.

```bash
scene=DRAKE
out="work/$scene"
python -m repro.prepare --scene "$scene" --output "$out" --check-only
python -m repro.prepare --scene "$scene" --output "$out"
python -m repro.calibrate --inputs "$out/inputs.json" --gpu 0
mode=tga_weighted
python -m federation prepare --scene "$scene" --mode "$mode" --inputs "$out/inputs.json"
python -m federation train --scene "$scene" --mode "$mode" --inputs "$out/inputs.json" --gpu 0
python -m federation evaluate --scene "$scene" --mode "$mode" --inputs "$out/inputs.json" --gpu 0
```

Use `scene=HFLB` for the second benchmark. For the other configurations reuse that benchmark's prepared inputs and frozen transport map. Run the last three commands for each of `tga_uniform`, `tga_random` and `full`. Each mode maintains its own training state. See [the run guide](docs/RUN.md) for operational details. The software pins describe the inspected runtime and the upstream release used for this port. Public benchmark files, checkpoints and software versions can change. A checksum failure means the local inputs must be checked before comparing results.

## What the release contains

- [Sample schedules](data/) store numeric row indices and checksums for all 380 client-rounds. Each list retains ordered repetitions. For an index `v`, `divmod(v, 100000)` gives the zero-based task position and row number for that client. There are 400 local exposures, four probes and four fitting examples per client-round. Optional diagnostic rows do not train the gate. Calibration uses only first-stage images and initial questions, with the answers excluded.
- [Preprocessing and calibration](repro/) reconstruct the inputs and fit balanced entropy-regularized couplings. The reverse direction uses the transposed joint mass and reconditions it on the receiver.
- [Federated learning](federation/) processes all local steps before writing any received updates. The [TGA source policy](https://github.com/zgh1216820-coder/TGA) chooses and weights senders. GCR-HOT controls how the resulting updates are converted and incorporated. The native backend supplies the base model, data processing and task scoring.
- [Local evaluation records](data/self.csv) contain 304 task scores for the four configurations. [Historical scores](data/baselines.csv) contain client means for nine earlier baselines. [Reception summaries](data/reception.csv) contain per-round selection weights, block coefficients and norms. No private server setup, model weights, raw question text or benchmark images are bundled.
- [Tests](tests/) cover the public implementation on CPU. The reported scores were measured in the original training runs. The portable release has not undergone a fresh full GPU reproduction.

## License and attribution

Original GCR-HOT code is released under the [MIT License](LICENSE). The paper, third-party software, benchmark assets and model weights are outside this code license. Refer to their respective sources for access and use terms. Please acknowledge [FedMosaic / Co-LoRA](https://github.com/snumprlab/fedmosaic), its benchmark authors and [TGA](https://github.com/zgh1216820-coder/TGA) when building on the corresponding components.
