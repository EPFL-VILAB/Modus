# Evaluating MODUS

These scripts evaluate the [released MODUS checkpoint](https://huggingface.co/EPFL-VILAB/MODUS) with the BAGEL backend. Each benchmark links to its YAML config.

| Benchmark | Split | Metric | MODUS | Generation time |
|---|---|---|---:|---:|
| [MMMU](configs/mmmu.yaml) | 900 validation questions | Accuracy ↑ | 50.7% | 6 min |
| [RefCOCO](configs/refcoco.yaml) | 10,834 validation expressions | Accuracy at IoU ≥ 0.5 ↑ | 77.45% | 1.8 h |
| [DIODE](configs/diode_depth.yaml) | 771 validation images | Depth AbsRel ↓ | 0.2529 | 2.5 h |
| [NYUv2](configs/nyuv2_normals.yaml) | 654 test images | Mean angular error ↓ | 18.55° | 1 h |
| [GenEval](configs/geneval.yaml) | 553 prompts × 4 images | Mean over six tasks ↑ | 0.8105 | 20 h |

Times cover generation on one GH200, excluding model loading and scoring.

## Quick start

Run the commands from the repository root on Linux. Follow the [MODUS installation instructions](../README.md#installation) with Python 3.11, or use the GH200 setup below. The download scripts need Git, Bash, wget, tar and unzip.

```bash
python -m pip install -r evaluate/requirements.txt
python -m pip check
huggingface-cli download EPFL-VILAB/MODUS \
  --revision 4c9989e80c56d41f8c7dab1aca65bc3f49d030bf --local-dir models/modus
sha256sum -c evaluate/checkpoint_sha256.txt
```

If you already have the checkpoint, pass its directory to the launcher with `--checkpoint`.

To run MMMU on one GPU, download the validation set, check the question IDs and launch evaluation.

```bash
bash evaluate/scripts/download_data.sh data/eval mmmu
python -m evaluate.preflight --data_root data/eval mmmu
NUM_GPUS=1 bash evaluate/scripts/run_benchmark.sh evaluate/configs/mmmu.yaml data/eval outputs/mmmu
cat outputs/mmmu/score.json
```

For a quick check, change `outputs/mmmu` to `outputs/smoke` and append `--limit 2` to the launcher command. This runs two examples per GPU and skips scoring.

## Run the other benchmarks

Pass one or more task names to the download and preflight commands. Omit the names to prepare all five.

```bash
bash evaluate/scripts/download_data.sh data/eval refcoco diode nyuv2_normals geneval
python -m evaluate.preflight --data_root data/eval refcoco diode nyuv2_normals geneval

bash evaluate/scripts/run_benchmark.sh evaluate/configs/refcoco.yaml       data/eval outputs/refcoco
bash evaluate/scripts/run_benchmark.sh evaluate/configs/diode_depth.yaml   data/eval outputs/diode_depth --no_cuda
bash evaluate/scripts/run_benchmark.sh evaluate/configs/nyuv2_normals.yaml data/eval outputs/nyuv2_normals --no_cuda
bash evaluate/scripts/run_benchmark.sh evaluate/configs/geneval.yaml       data/eval outputs/geneval
```

Each run writes predictions and worker logs under its output directory. MMMU, RefCOCO, DIODE and NYUv2 also write `score.json`. For DIODE and NYUv2, `--no_cuda` runs the Marigold scorer on CPU. Generation still uses GPUs.

### Score GenEval

GenEval uses a separate Python 3.10 environment for Mask2Former and OpenCLIP. For CUDA on x86-64, follow [requirements_geneval.txt](requirements_geneval.txt). For the CPU setup used for the table, run the following in a fresh environment with a C++ compiler.

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 numpy==1.26.4 setuptools==69.5.1 wheel
CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 MMCV_WITH_OPS=1 python -m pip install --no-build-isolation --no-binary mmcv-full mmcv-full==1.7.2
python -m pip install -r evaluate/requirements_geneval.txt
export GENEVAL_DEVICE=cpu
```

Score all 2,212 images from the repository root.

```bash
bash evaluate/scripts/score_geneval.sh outputs/geneval/images data/eval/geneval/detector
```

OpenCLIP downloads the ViT-L/14 weights on first use. The scorer writes per-image results, a task breakdown and `outputs/geneval/score.json`. The overall score is the unweighted mean of the six task accuracies.

## Evaluation settings

- **MMMU** uses the original image sizes and greedy decoding for up to 10 tokens. The [config](configs/mmmu.yaml) specifies separate prompts for multiple-choice and open questions. The BAGEL postprocessor maps an empty multiple-choice answer to C.
- **RefCOCO** resizes each image to 512 × 512 without preserving the aspect ratio. The prompt starts with `[start grounding the phrase]`. The scorer maps coordinates from 0–999 back to the original image dimensions.
- **DIODE and NYUv2** use 50 steps, a timestep shift of 3.0 and no classifier-free guidance. The sampler resets the seed to 0 for each image. After resizing predictions to the input resolution, the depth pipeline averages the RGB channels and fits disparity by least squares. The normals pipeline maps RGB values to [−1, 1].
- **GenEval** generates four 1024 × 1024 images per prompt with seed `1000 * prompt_index + sample_index`. The sampler uses 50 steps, a timestep shift of 3.0, guidance 4.0 over [0.4, 1.0] and global renormalization. Each image is cropped to its nonzero bounding box.

The inference sweeps used the splits in the table, with a subset of the test images for NYUv2.

## Running at scale

The launcher starts one worker per visible GPU. Set `CUDA_VISIBLE_DEVICES` to select devices or `NUM_GPUS` to use fewer. Each worker loads its own model. Logs are in `<output_dir>/logs/`.

**Resume a run.** After the workers stop, repeat the command with `--resume` and the same shard count. Completed shards are skipped. Unfinished text shards restart, while dense maps and GenEval images are reused. Keep `run.json` and the hidden completion markers with the predictions. Use a fresh directory when changing inputs, weights or settings.

**Use multiple nodes.** Assign one GPU to each shard and share the output directory on a filesystem that supports file locks and atomic renames. For eight workers, run the generation command once per index from `0/8` through `7/8`. Score once all eight workers finish.

```bash
python -m evaluate.run generate --config evaluate/configs/refcoco.yaml --data_root data/eval --output_dir outputs/distributed --shard 0/8
python -m evaluate.run score --config evaluate/configs/refcoco.yaml --data_root data/eval --output_dir outputs/distributed
```

**Rescore existing predictions.** Use the score command with the original config and data root. Add `--score_dir` to write results elsewhere. Older runs with only `config_used.yaml` write to `rescored/` by default. For GenEval, `SCORE_DIR` selects the output directory and `GENEVAL_REFERENCE` points to the original prompt JSONL.

## Data and environment

| Task | Data under `data/eval` |
|---|---|
| MMMU | [MMMU/MMMU](https://huggingface.co/datasets/MMMU/MMMU) validation parquet files under `mmmu/` and the BAGEL answer key |
| RefCOCO | [jxu124/refcoco](https://huggingface.co/datasets/jxu124/refcoco) annotations in `refcoco/refcoco_val.jsonl` and 1,500 COCO train2014 images |
| DIODE | Extracted images in `diode_val/` and the original 6.4 GB tar in `marigold_depth/diode/` for scoring |
| NYUv2 | A 22.5 GB normals archive with only `marigold_normals/nyuv2/` extracted |
| GenEval | BAGEL prompts and the Mask2Former detector under `geneval/` |

For offline evaluation, copy the data and [Marigold](https://github.com/prs-eth/Marigold) checkout in `third_party/Marigold` to the cluster. Cache the CLIP weights for GenEval. The [download script](scripts/download_data.sh) pins Marigold and BAGEL revisions.

**GH200 setup.** The reference runs used [MODUS 4992085](https://github.com/EPFL-VILAB/Modus/tree/49920857ee66caac5f5af105161056cab1e750a9), Python 3.11 and Transformers 4.49.0. On aarch64, start with these commands in a fresh environment, then continue with the evaluation dependencies in Quick start.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
grep -vE '^(decord|torch|torchvision)==|^triton' requirements.txt > requirements-gh200.txt
python -m pip install -r requirements-gh200.txt
```

Run the offline tests with `python -m unittest discover -s evaluate/tests -v`. See [third-party notices](THIRD_PARTY_NOTICES.md) for scorer credits and licenses.
