<h1 align="center">🚀 Fast-SAM3Dv2</h1>

<p align="center"><strong>3Dfy Anything in Images Faster with High-Fidelity Reconstruction</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.25956"><img src="https://img.shields.io/badge/arXiv-2612.25956-B31B1B?style=flat-square" alt="arXiv 2612.25956"></a>
  <a href="https://arxiv.org/pdf/2612.25956"><img src="https://img.shields.io/badge/Paper-PDF-2456A6?style=flat-square" alt="Read the paper"></a>
  <a href="https://github.com/wlfeng0509/Fast-SAM3D/tree/main"><img src="https://img.shields.io/badge/ICML_2026-Fast--SAM3D-08776D?style=flat-square" alt="Fast-SAM3D at ICML 2026"></a>
</p>

<p align="center">
  Mingqiang Wu, Chuanguang Yang<sup>✉</sup>, Weilun Feng, Zhiliang Chen, Yuqi Li, Guoxin Fan, Jitao Lu,<br>
  Zhulin An, Libo Huang, Boyu Diao, Fei Wang, Yingli Tian, Tingwen Huang, Yongjun Xu
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#demo">Gradio demo</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="assets/fast-sam3dv2.png"><img src="assets/fast-sam3dv2.png" width="100%" alt="A toy scene reconstructed from a single image by SAM3D and Fast-SAM3Dv2. The paper reports 3.08× object speedup and 2.11× scene speedup."></a>
</p>

**Fast-SAM3Dv2** accelerates [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) without retraining. Given one image and one or more object masks, it reconstructs individual 3D assets or a scene with the objects in a shared coordinate frame.

On Toys4K, Fast-SAM3Dv2 reaches **91.50 F1@0.05** compared with **91.52** for SAM3D. The paper reports **3.08×** faster single-object generation and **2.11×** faster scene generation. The images above come from [Figure 10](https://arxiv.org/pdf/2612.25956#page=12). The timings are benchmark averages from [Table II](https://arxiv.org/pdf/2612.25956#page=10).

## 📰 News

- **[2026.12.16]** Our [Fast-SAM3Dv2 preprint](https://arxiv.org/abs/2612.25956) is available on arXiv. This branch contains the SAM3D implementation. See [`main`](https://github.com/wlfeng0509/Fast-SAM3D/tree/main) for the original ICML 2026 release.

<a id="quick-start"></a>
## 🚀 Quick start

### 1. Set up the environment

Start with the [SAM 3D Objects setup guide](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) for Linux and CUDA. If you already have a working environment with PyTorch3D, MoGe and utils3d, reuse it. Run the commands below from the directory where you want to keep this checkout.

```bash
git clone --branch Fast-SAM3Dv2 --single-branch \
  https://github.com/wlfeng0509/Fast-SAM3D.git Fast-SAM3Dv2
cd Fast-SAM3Dv2
conda activate sam3d-objects
```

The tested environment uses Python 3.11, PyTorch 2.5.1 with CUDA 12.1, torchvision 0.20.1, Triton 3.1, FlashAttention 2.8.3, spconv 2.3.8 and gsplat 1.5.3. See [requirements.txt](requirements.txt) for the Python dependencies. If you need these packages, run `python -m pip install -r requirements.txt` in the prepared environment. Match CUDA extensions to your PyTorch build.

### 2. Point to the original checkpoints

Request access to [SAM 3D Objects on Hugging Face](https://huggingface.co/facebook/sam-3d-objects) and follow the [upstream download instructions](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md#2-getting-checkpoints). Reuse an existing model directory by setting the paths below.

```bash
export FASTSAM3D_CHECKPOINTS=/path/to/checkpoints
export FASTSAM3D_DINO_REPO=/path/to/dinov2
```

```text
checkpoints/
├── hf/
│   ├── pipeline.yaml
│   ├── ss_generator.yaml
│   ├── slat_generator.yaml
│   └── ... other configs and weights referenced by pipeline.yaml
└── moge-vitl/
    └── model.pt
```

- The [DINOv2 checkout](https://github.com/facebookresearch/dinov2) must contain `hubconf.py`. You can omit `FASTSAM3D_DINO_REPO` if it is already under `$TORCH_HOME/hub/facebookresearch_dinov2_main`. The CLI defaults `TORCH_HOME` to `$FASTSAM3D_CHECKPOINTS/torch-cache`.
- A local [MoGe](https://huggingface.co/Ruicheng/moge-vitl) checkpoint at `moge-vitl/model.pt` overrides the depth model path in the pipeline.
- If the accelerated generator YAML files are absent, the [configuration loader](sam3d_objects/pipeline/runtime.py) derives them in memory from the original files. This leaves the original generator YAML files unchanged.

### 3. Generate a single object

Place an RGB image and a matching grayscale mask in `sample/`. Use white pixels for the foreground and black for the background. To try the example from the original repository, [download the image and mask](https://github.com/wlfeng0509/Fast-SAM3D/tree/main/notebook/images/shutterstock_stylish_kidsroom_1640806567) and use `--mask_index 14` for `14.png`.

```text
sample/
├── image.png
├── 0.png      # First object
└── 1.png      # Optional second object
```

```bash
CUDA_VISIBLE_DEVICES=0 bash infer.sh \
  --image_path sample/image.png --mask_index 0 \
  --seed 42 --output_dir outputs/single
```

[Single-object inference](notebook/infer.py) writes a colored mesh to `splat-faster-0.glb` and an RGB point cloud to `splat-faster-0.ply`. The PLY contains the Gaussian centers and their colors.

### 4. Generate a multi-object scene

Use one mask per object from the **same image**. Number masks consecutively from `0.png`. The loader stops at the first missing index.

```bash
CUDA_VISIBLE_DEVICES=0 bash infer_scene.sh \
  --image_dir sample --output_dir outputs/scene \
  --objects_dir outputs/objects
```

[Scene inference](notebook/infer_scene.py) exports a merged point cloud and an orbit preview. The optional `--objects_dir` saves each mesh separately. MP4 export requires FFmpeg.

<a id="demo"></a>
### 🖥️ Gradio demo

```bash
python -m pip install -r requirements.inference.txt
CUDA_VISIBLE_DEVICES=0 bash demo.sh
```

Open [127.0.0.1:7864](http://127.0.0.1:7864) and choose **Single Object** or **Multi-Object Scene**. The [demo](gradio_demo.py) stores each run under `demo_outputs/`. Use `GRADIO_SERVER_PORT` to change the port. Set `FASTSAM3D_EXAMPLES` to a directory of scenes to preload an example.

<a id="method"></a>
## 🔍 Method

<p align="center">
  <a href="assets/overview.png"><img src="assets/overview.png" width="100%" alt="Fast-SAM3Dv2 pipeline showing occupancy feedback to the sparse structure generator, damped predictions in both stages and spectral routing in the sparse latent generator."></a>
</p>

The sparse structure generator (SSG) predicts the coarse geometry and pose. The sparse latent generator (SLaT) refines the occupied regions before the decoders produce the final asset. [Figure 1](https://arxiv.org/pdf/2612.25956#page=4) shows where each of the three mechanisms acts.

### When can we reuse a cached state?

**Temporal-Structural Sensitivity-Aware Cache (TS-Cache)** tracks how features change in a shallow SSG block. On full steps, it also checks how much the decoded occupancy has changed. When the coarse shape is still evolving, that feedback makes the scheduler refresh the cache sooner. [SSG scheduler](sam3d_objects/model/backbone/generator/shortcut/model.py) · [SS configuration](configs/ss_accel.yaml)

### How far should we extrapolate?

**Evolution-Risk-Aware Damped Extrapolation (ERDE)** measures variation, curvature and the distance to the last full step. A sharp turn or a longer prediction horizon reduces the weight of the extrapolated update. SSG predicts hidden residuals and SLaT predicts velocity. [Damping rule](sam3d_objects/model/backbone/generator/damping.py) · [SLaT solver](sam3d_objects/model/backbone/generator/flow_matching/solver.py)

### Which regions should attend to each other?

**Spectral-Rank Block-Sparse Attention (SRB-Attn)** ranks spatial blocks using the high-frequency content of the coarse structure. Each query block keeps its own tokens and two nearby blocks, then samples one global block by spectral rank. The global connection can change across layers. All tokens remain available for refinement.

<p align="center">
  <a href="assets/spectral-routing.png"><img src="assets/spectral-routing.png" width="70%" alt="A toy cat and a table, their high-frequency energy maps and the block sampling probabilities used by SRB-Attn."></a>
</p>

[Figure 8](https://arxiv.org/pdf/2612.25956#page=8) illustrates how local spectral energy translates into block selection probabilities. See the [spectral scores](sam3d_objects/acceleration/spectrum_3d.py), [routing layout](sam3d_objects/model/backbone/tdfy_dit/modules/sparse/attention/block_sparse/layout.py) and [Triton kernels](sam3d_objects/model/backbone/tdfy_dit/modules/sparse/attention/block_sparse/_triton.py).

<a id="results"></a>
## 📊 Results

### SAM3D inference time and computation

All values in both tables below come from [Table II of Fast-SAM3Dv2](https://arxiv.org/pdf/2612.25956#page=10). Both speedup columns use the original SAM3D as the baseline.

| Method | Object time ↓ | Speedup ↑ | Scene time ↓ | Speedup ↑ | FLOPs (T) ↓ |
|:--|--:|--:|--:|--:|--:|
| SAM3D | 31.04 s | 1.00× | 462.3 s | 1.00× | 639.99 |
| Fast-SAM3D | 11.60 s | 2.67× | 229.7 s | 2.01× | 201.78 |
| **Fast-SAM3Dv2** | **10.10 s** | **3.08×** | **218.8 s** | **2.11×** | **187.92** |

### Reconstruction quality

The paper evaluates visual alignment on ISO3D, object geometry on Toys4K and scene layout on SA-3DAO.

| Method | Uni3D ↑ | CD ↓ | F1@0.05 ↑ | vIoU ↑ | 3D-IoU ↑ | ICP-rot ↓ | ADD-S@0.1 ↑ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SAM3D | **0.369** | **0.022** | **91.52** | 0.531 | 0.396 | 16.73 | **0.688** |
| Fast-SAM3D | 0.342 | **0.022** | 91.06 | 0.535 | 0.375 | 15.47 | 0.657 |
| **Fast-SAM3Dv2** | 0.358 | **0.022** | 91.50 | **0.544** | **0.397** | **15.11** | 0.668 |

### Qualitative comparison

<p align="center">
  <a href="assets/comparison.png"><img src="assets/comparison.png" width="100%" alt="Figure 10 compares SAM3D, Fast-SAM3Dv2, Fast-SAM3D, DiCache, Fast3Dcache and TaylorSeer on the full toy scene and five objects."></a>
</p>

[Figure 10](https://arxiv.org/pdf/2612.25956#page=12) shows the full scene above five individual reconstructions. Look at the edges of the drawers, the gap between the cat's paws and the ladder on the fire truck.

<details>
<summary><strong>Configuration, paper settings and profiling</strong></summary>

The paper uses 25 denoising steps and two warm-up steps in both stages, a block size of 128 after SLaT downsampling and five seeds unless otherwise specified. See [Section V-A](https://arxiv.org/pdf/2612.25956#page=9). The released inference defaults use adaptive block sizing and separate warm-up settings. To match the paper's schedule, set `dicache_warmup: 2` in [ss_accel.yaml](configs/ss_accel.yaml), then set `step_cache.warmup: 2`, `sparse_attention.block_size: 128` and `sparse_attention.dynamic_block_size.enabled: false` in [slat_accel.yaml](configs/slat_accel.yaml).

The shell launchers enable all three acceleration modules. Direct Python invocations read the YAML defaults, where [mesh aggregation](configs/mesh_accel.yaml) is opt-in. Explicit `--disable_ss_faster`, `--disable_slat_token` and `--disable_mesh_aggregation` take precedence.

| Option | Behavior |
|:--|:--|
| `FASTSAM3D_SPARSE_KERNEL=auto` | Select the indexed Triton kernel when supported and fall back to packed attention. |
| `FASTSAM3D_SPARSE_KERNEL=triton` | Require Triton on sparse layers. Use SM80 or newer, FP16/BF16 and head dimension 32, 64 or 128. |
| `FASTSAM3D_SPARSE_KERNEL=packed` | Gather K/V for FlashAttention or use the selected SDPA or xFormers backend. |
| `FASTSAM3D_SHARE_DINO=0` | Keep separate frozen DINOv2 backbones. |
| `FASTSAM3D_MESH=dense` | Use full-grid surface extraction independently of mesh aggregation. |
| `FASTSAM3D_VERBOSE=1` | Show step-level diagnostics. |

The [runtime](sam3d_objects/pipeline/runtime.py) checks frozen encoder weights before sharing them and reuses features only within a request. The indexed attention kernel reads selected K/V rows directly. A separate kernel fuses Q/K normalization and scaling after projection. Small token sets use dense attention.

```bash
python -B -m unittest discover -s tests -v
python tests/test_sparse_attention.py -v --benchmark
bash infer.sh --image_path sample/image.png --mask_index 0 \
  --seed 42 --warmup 1 --repeat 3 --output_dir outputs/benchmark
```

The CLI's `--warmup` counts full untimed model calls. It is independent of denoising warm-up steps. The CLI synchronizes CUDA around inference and excludes initialization and file export. The separate attention benchmark measures a single synthetic layer with a precomputed layout.

</details>

<a id="citation"></a>
## 📄 Citation

If you use Fast-SAM3Dv2 in your research, please cite the [paper](https://arxiv.org/abs/2612.25956).

```bibtex
@misc{wu2026fastsam3dv23dfyimagesfaster,
  title = {Fast-SAM3Dv2: 3Dfy Anything in Images Faster with High-Fidelity Reconstruction},
  author = {Mingqiang Wu and Chuanguang Yang and Weilun Feng and Zhiliang Chen
            and Yuqi Li and Guoxin Fan and Jitao Lu and Zhulin An and Libo Huang
            and Boyu Diao and Fei Wang and Yingli Tian and Tingwen Huang and Yongjun Xu},
  year = {2026},
  eprint = {2612.25956},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.25956}
}
```

## 🙏 Acknowledgements and licenses

We thank the teams behind [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), [DINOv2](https://github.com/facebookresearch/dinov2), [MoGe](https://github.com/microsoft/MoGe), PyTorch3D, FlexiCubes, gsplat, FlashAttention and Triton.

See the [SAM License](LICENSE-SAM), the [Gaussian Splatting license](licenses/LicenseRef-Inria.md) and the [third-party notices](NOTICE). Model weights are obtained separately.

## 📧 Contact

**Mingqiang Wu** · [Homepage](https://mingqiangwu.github.io/) · [wumingqiang25e@ict.ac.cn](mailto:wumingqiang25e@ict.ac.cn)
