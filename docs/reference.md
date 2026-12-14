# Reference configuration

The bundled configuration uses Gemma 4 12B for planning and dedicated local models for generation. The [project guide](../README.md) explains how to substitute either side.

Use `omni-models init models.toml` to copy these reference selections into an editable file. See [Choose models in a config file](../README.md#choose-models-in-a-config-file) for switching checkpoints and backends.

## Start the studio

Use Python 3.11+, Node.js with npm for the 3D viewer, and FFmpeg with ffprobe for audio/video inputs and video output. The GPU workers target Linux with NVIDIA CUDA. Install a PyTorch build compatible with your GPU and driver before installing the requirements.

```bash
git clone https://github.com/peytontolbert/omni-llm.git
cd omni-llm
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[studio,models,gemma]"
omni-studio --install-viewer
omni-models list
omni-models fetch planner
omni-studio
```

Open **http://127.0.0.1:7878/** and send a text question in **Auto**. The planner loads on its first text request. Its download is about 7 GB. The GGUF loader expands matrices to FP16 in memory, so allow roughly 24 GB for weights plus working memory. Set `OMNI_PLANNER_DEVICES=cuda:0,cuda:1` to split the planner across GPUs. To use the studio with only explicit media tools, install `.[studio,models]`, run `omni-studio --install-viewer`, and start `omni-studio --tools-only`. Each specialist still needs its own runtime.

### Try a foreground mask

```bash
python -m pip install torch onnxruntime
omni-models list
omni-models check mask
omni-models fetch mask
```

Accept the publisher’s access terms if prompted and authenticate with `hf auth login` before downloading a gated model. Select the foreground mask in the composer, attach a photo with **＋**, and send “extract the foreground.” The worker returns a binary mask, 16-bit alpha and transparent PNG. The RMBG ONNX worker can run on CPU.

## Install a capability

`omni-models list` shows the GB required for each capability on an empty model library. `omni-models fetch TOOL` downloads only the files selected for that tool, at the catalog revisions, and checks their SHA-256 hashes. Shared files in the same upstream model directory are reused. The [reference catalog](../src/omni_llm/catalog/models.json) lists the publisher, revision and files. Model licenses and access conditions apply separately. `omni-models check TOOL` checks Python imports, CUDA and expected source folders. It does not download packages or validate inference quality.

| Chat output | Fetch these tool IDs | Inputs or output |
| --- | --- | --- |
| Image generation | `image` (FLUX.2 klein 9B) or `z-image` (Z-Image Turbo) | Text to PNG |
| Wan2.1 AnyFlow or FAR | `video` for text, `far` for image | Caption or image and motion prompt to MP4 |
| Wan2.2 | `flf`, `animate` or `s2v` | First/last images, aligned pose and face clips, or an image and audio |
| TRELLIS.2 | `mask` and `mesh` | Image to textured GLB. A caption-only mesh also needs `image` to make the reference. |
| Hunyuan3D-2mv | `hunyuan` | Front image and optional left, back and right views to GLB |
| Named or categorical masks | `segment` (SAM 3.1), `detect` (PE Mask R-CNN), `parts` (Sapiens2) | Named instances, COCO instances, or human body part IDs |
| Matting | `mask` (RMBG), `biref` (BiRefNet), `matte` (Sapiens2) | Foreground or person alpha and cutout |
| Depth, normals and point clouds | `metric`, `normal`, `relative` | The combined maps mode needs both `metric` and `normal`. Metric scale is a model estimate. |
| Spatial features | `features` (DINOv3) | Image to a NumPy grid |
| Audio and music | `sound` (AudioGen), `music` (MusicGen), `separate` (SAM Audio) | Sound effect, music, or target and residual stems |
| Reference speech | `speech` (F5-TTS) | Supply reference audio you have permission to use, its transcript, and the words to synthesize. |

Select the specialist before attaching extra views, audio or driving clips. **Use previous media** reuses inputs from the same conversation. For large tasks, put the planner and media worker on separate GPUs or start the explicit-tools-only server to leave the GPU available for generation.

## Specialist runtimes

Install dependencies for the workers you select into the Python environment that starts the studio. The workers use local checkpoints. For a tool that needs upstream code, clone the indicated repository under `OMNI_SOURCES`, check out the revision, and follow its inference dependency instructions, including any native extension builds.

| Tool | Source checkout directory and tested revision |
| --- | --- |
| Wan2.1 | [NVlabs/AnyFlow](https://github.com/NVlabs/AnyFlow) as `AnyFlow` at `4574824f514f` |
| Wan2.2 | [ModelTC/LightX2V](https://github.com/ModelTC/LightX2V) as `LightX2V` at `863c9e848f8e` |
| Hunyuan / TRELLIS | [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) as `Hunyuan3D-2` at `f8db63096c82`, or [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) as `TRELLIS.2` at `75fbf0183001` including its compiled mesh extensions |
| SAM / PE detection | [sam3](https://github.com/facebookresearch/sam3) as `sam3` at `2345a4ad109a`, or [perception_models](https://github.com/facebookresearch/perception_models) as `perception_models` at `3e352cca6606` with Detectron2 |
| Sapiens2 / HyDEN | [sapiens2](https://github.com/facebookresearch/sapiens2) as `sapiens2` at `7e5bae88456a`, or [metadepth](https://github.com/facebookresearch/metadepth) as `metadepth` at `810b77c3e567`. Metric point-cloud export also uses trimesh. |
| SAM Audio | [sam-audio](https://github.com/facebookresearch/sam-audio) as `sam-audio` at `bb4c6999d267`, [dacvae](https://github.com/facebookresearch/dacvae) as `dacvae` at `414c20785fc3`, and `perception_models` as above |
| AudioGen | [julius](https://github.com/adefossez/julius) as `julius` at `2ff87901b084`, or install julius into the environment |

The FLUX and Z-Image workers need a Diffusers build that exposes `Flux2KleinPipeline` and `ZImagePipeline` respectively. Other reference versions used by the media integrations include Transformers 4.57.6, Accelerate 1.5.2, F5-TTS 0.6.2 and Vocos 0.1.0. For example, for MusicGen install `transformers==4.57.6 sentencepiece torch` and run `omni-models check music`.

## Storage and configuration

The default base is `$XDG_DATA_HOME/omni-llm`, or `~/.local/share/omni-llm`. Set overrides before starting the studio or fetching models.

| Variable | Default or purpose |
| --- | --- |
| `OMNI_MODELS` | `models/` under the base. Checkpoints follow `<publisher>/<repository>/...` inside it. |
| `OMNI_SOURCES` | `sources/` under the base for optional specialist checkouts |
| `OMNI_CHAT_DATA` | `studio/` under the base. Contains conversations, uploads, generated artifacts, job logs and caches. |
| `OMNI_GGUF`, `OMNI_TOKENIZER` | Override the planner checkpoint and matching tokenizer installed by `fetch planner`. |
| `OMNI_PLANNER_DEVICES` | Comma-separated PyTorch devices. Defaults to the first CUDA device when available, otherwise CPU. |
| `OMNI_CHAT_GPU` | Visible CUDA device(s) for specialist processes. Defaults to the launching environment. |
| `OMNI_CHAT_PORT`, `OMNI_PLANNER_PORT` | Loopback ports 7878 and 7880 |
| `OMNI_THREE_DIR` | Override the Three.js package installed by `omni-studio --install-viewer`. |

Each conversation is stored locally. The browser keeps recent conversation IDs and titles in local storage. Run this as a single-user loopback application. The specialist workers and planner run inference locally after you download the selected checkpoints. The media workers retain their upstream license notices in [licenses](../licenses/).
