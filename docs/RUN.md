# Training and evaluating GCR-HOT

The [README](../README.md) describes the Python and CUDA setup. Keep the GCR-HOT checkout on `PYTHONPATH` and run the commands below from the root of [FedMosaic at 83bd47b](https://github.com/snumprlab/fedmosaic/tree/83bd47bed1ae16d62a292d66eb7315f97b1792dc). The release imports its vision-language models, data processors, task gradient function and native evaluation code. Use the public scenarios `scenarios/{DRAKE,HFLB}_hetero_llava_llama_1B_3B.json`. Leave image paths relative to that checkout as supplied in the benchmark files.

## 1. Check the environment and inputs

From the GCR-HOT checkout, `python -m unittest discover -s tests -v` runs the CPU tests. With the data installed, the following checks work from the FedMosaic checkout before any training.

```bash
python -m federation plan
scene=DRAKE
out="work/$scene"
python -m repro.prepare --scene "$scene" --output "$out" --check-only
```

The first command shows both collaboration graphs and all selection policies. The second Python command checks the scenario, ordered train splits and indexed batches. Change `scene` to `HFLB` to run the other benchmark. Each benchmark has its own inputs and calibration.

## 2. Prepare each benchmark once

```bash
python -m repro.prepare --scene "$scene" --output "$out"
python -m repro.calibrate --inputs "$out/inputs.json" --gpu 0
```

Use a new or empty output directory. If downloading models in advance, add `--models /path/to/models` to the first command. That directory must contain the two checkpoint directories `llama3.2_1B_vl` and `llama3.2_3B_vl`. Otherwise the loader uses `thkim0305/llama3.2_1B_vl` and `thkim0305/llama3.2_3B_vl`. For reproducible runs, use `--models` with frozen local snapshots and retain their revision IDs or checksums. Registration records the requested models, local paths and empty overlay. It does not hash the pretrained weights.

The setup writes `inputs.json`, per-client schedules, calibration prompts and an empty adapter overlay. Calibration uses 128 training prompts with their answers removed. It stores input and output couplings in `MAPS.pt` for both K and V at layer pairs (4, 7), (5, 9), (6, 11) and (7, 13), indexed from zero in 1B and 3B respectively. Both directions use these frozen couplings.

## 3. Train and evaluate one configuration

```bash
mode=tga_weighted
python -m federation prepare --scene "$scene" --mode "$mode" --inputs "$out/inputs.json"
python -m federation train --scene "$scene" --mode "$mode" --inputs "$out/inputs.json" --gpu 0
python -m federation evaluate --scene "$scene" --mode "$mode" --inputs "$out/inputs.json" --gpu 0
```

These commands register the run, train all clients and evaluate the final round. Each GPU stage uses a single device. Repeat just this section with a different `mode` to run a comparison.

| Mode | Cross-size senders per recipient | Weights | Same-size collaboration |
|---|---|---|---|
| `tga_weighted` | Two highest task similarities | Softmax, temperature 0.5 | None |
| `tga_uniform` | Two highest task similarities | Equal | None |
| `tga_random` | Two sampled senders | Equal | None |
| `full` | All clients of the other size | Equal | Equal average of LoRA factors |

DRAKE uses 4 small and 6 large models. HFLB uses 3 small and 6 large models. The two-sender configurations activate 20 and 18 directed links per round, respectively. The fully connected reference activates 48 and 36 cross-size links and also averages factors within each model size. It changes two aspects of collaboration.

All clients complete their local steps before any receiver writes. Training has four tasks, five rounds per task, 100 AdamW steps per round and four ordered single-example exposures per step. Local LoRA uses rank 128, scale parameter 256, dropout 0.05, constant learning rate 0.00002 and gradient clipping at 1. The transmitted change is the difference of effective LoRA weight matrices across the local step sequence. A recipient uses four local probes and four separate fitting examples to update the coefficients of its eight K/V blocks. Diagnostics never update the receiver. The experiment uses seed 1.

## 4. Inspect results and resume a run

- `work/<scene>/runs/<mode>/contract.json` records paths, input and code fingerprints, the client configuration and the graph. The two preparation commands serve different purposes. `repro.prepare` reconstructs the shared benchmark inputs. `federation prepare` registers one mode after calibration.
- `work/<scene>/runs/<mode>/train/` contains round records and rolling checkpoints. The program keeps the two most recent committed states during training and only the final state on completion. A checkpoint includes local and receiver optimizer states, RNG state and the server state.
- The evaluator prints the path to `eval_results/gcr_hot/<contract hash>/SELF_OTHERS.json`. It uses greedy decoding with batch size 4 and up to 512 generated tokens. It evaluates each client on every task, yielding 400 client-task scores for DRAKE and 324 for HFLB. For the main paper score, multiply `client_macro.Self` by 100. Each client first averages its four local tasks, then the benchmark averages over clients. `Others` summarizes tasks assigned to other clients.
- Reissue the interrupted training or evaluation command with the same arguments. Training restarts from the latest committed round. Evaluation verifies completed client-task results and reruns unfinished tasks. Keep all inputs, code, image files and model checkpoints unchanged. Use a separate output directory for a different setup.
- Only load locally generated checkpoints from a trusted workspace. Full training states include serialized optimizer and random-number data. The work directory and native prediction files may also contain benchmark text or image paths. Keep those files local.
