# Synthos

Give Z-Image a picture through its text conditioning path. Start from noise to make a variation, or give it a rough collage as a starting point to keep more of the layout. No training, adapter or caption is required.

[Latent Scaffolding](https://somepago.github.io/posts/latent-scaffolding-series/) by Gowthami and Sravani Somepalli · [The splice](https://somepago.github.io/posts/latent-scaffolding-part1/) · [Vision token dropout](https://somepago.github.io/posts/latent-scaffolding-part2/)

## Try one picture

Use a fresh Python environment with a BF16-capable CUDA device. Install a PyTorch build for your device, then run these commands from the checkout.

```sh
python -m pip install -e .
python -m synthos photo.jpg --out outputs/first
python -m synthos.gallery outputs/first/photo
```

The first run fetches [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) and [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct). For local weights pass `--offline --model /path/to/turbo --vl-model /path/to/qwen`. Supply the full model directories, including the Z-Image text encoder and Qwen processor.

Each input gets its own directory containing the output PNGs and a `run.json` with the input hashes, model identifiers, versions, prompt, noise and mask seeds, layer, token counts and full shifted sigma schedule. The gallery command writes a labeled `comparison.jpg`. Use a fresh output directory for each sweep. Existing scenes are protected against overwrites.

## What does the collage contribute?

Flatten the layers of a rough collage into an RGB image. Try one seed with both routes on and off.

```sh
python -m synthos collage.png --mode both --skip 0 3 5 --dropout 0 .85 \
    --seed 42 --mask-seed 7 --size 768 --vl-size 640 --out outputs/composition
python -m synthos.gallery outputs/composition/collage --columns 3
```

The command makes nine images. Read across a row to change how much of the collage initializes the latent. Read down a column to compare the empty prompt, all image tokens and 15% of image tokens.

| Conditioning | Start from noise, skip 0 | Start from the noised collage, skip 3 or 5 |
| --- | --- | --- |
| Text, empty by default | No image information | Layout through the VAE alone |
| Vision | Image variation | Layout plus the spliced encoder |
| Vision with dropout | Variation with fewer image tokens | Layout plus a sparse visual reference |

**Why two seeds?** `--seed` controls Gaussian noise. `--mask-seed` chooses which visual rows survive. Change one at a time. The same noise is regenerated for each condition of a given shape and seed.

**What does skip mean?** Turbo uses eight Euler updates. We drop the first *k* steps of the unshifted grid and let the checkpoint scheduler apply its shift once. At skip 3, five updates remain and the initial noise coefficient is 0.8333. At skip 5, three remain and the coefficient is 0.6429. The initial latent is `(1 - sigma) * VAE_mode(image) + sigma * noise`, with the VAE's shift and scale applied to its mode. This is an [SDEdit](https://arxiv.org/abs/2108.01073)-style initialization for a flow model. A grid index and a noise coefficient are different quantities.

## Revisit the earlier experiments

```sh
# Compare the original VL weights with the splice in separate output directories.
python -m synthos photo.jpg --native-vl --out outputs/native
python -m synthos photo.jpg --out outputs/splice

# Several layers and seeds reuse a single vision forward per image.
python -m synthos a.png b.png --layer 24 34 35 --seed 42 314159 \
    --dropout 0 .85 .95 --out outputs/layers

# Multiple references share a single context. Only the primary image sets the spatial start.
python -m synthos photo.jpg --reference palette.png --dropout .95 --out outputs/palette
python -m synthos photo.jpg --prompt "a woodcut" --out outputs/woodcut
python -m synthos --prompt "a green chair" --out outputs/text

# Base uses 50 steps and Diffusers guidance 4 by default. Turbo uses 8 and 0.
python -m synthos collage.png --base --skip 0 20 --out outputs/base
```

[Conditioning](synthos/conditioning.py) loads the Z-Image language weights into Qwen3-VL with strict key and shape checks, retaining the visual front end and multimodal positions. The default decoder block 34 maps to `hidden_states[35]`, or `[-2]` in this 36-block model. After encoding, dropout removes only image-pad rows and preserves their sequence order. The surviving text rows can still carry visual context, so 100% dropout differs from a text-only forward. [Sampling](synthos/engine.py) uses the same Diffusers pipeline in every cell.

The image long edge defaults to 768 pixels, rounded to the VAE and patch stride. The independent VL pixel budget defaults to 768² per image. One 768² square gives 576 visual rows in this processor. A 640² cap gives 400. See `python -m synthos --help` for all flags.

## Reproduction and migration

Tested with Python 3.12, PyTorch 2.11, torchvision 0.26, Diffusers 0.37.1, Transformers 5.8.0 and Pillow 12.1.1. Run `python -m pip install pytest` and `python -m pytest -q` for CPU checks without weights. The tests check the controls and output bookkeeping. They do not evaluate image quality.

| Earlier workflow | Current location |
| --- | --- |
| Single and batch inference, layer and dropout sweeps, SDEdit | `python -m synthos` with image paths and lists of settings |
| Streamlit comparison tabs | `python -m synthos.gallery` for current runs |
| Projection, DiffusionNFT and GRPO training | [Legacy training directory](legacy/) |
| Historical viewers, metrics, model surgery, weighted blends and original CLI | [Complete March checkout](https://github.com/somepago/synthos/tree/24be5b49388bd5d0018252aefe54bbfddbd39ab5) |

The [research log](DISCUSSION.md) preserves the original experiments. To rerun those scripts with their original relative paths, use `git worktree add --detach ../synthos-march 24be5b49388bd5d0018252aefe54bbfddbd39ab5`. The old evaluation images and model weights were never tracked. The new runner uses a fixed schedule tail, posterior mode, CPU float32 noise and the installed processor's chat template. Expect differences from the original DiffSynth renders.
