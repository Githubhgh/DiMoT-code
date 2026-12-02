<div align="center">

# DiMoT
### Improving the Diffusability of Motion Tokenizer

<a href="https://arxiv.org/abs/2611.10160"><img src="https://img.shields.io/badge/NeurIPS_2026-%E2%98%85_Spotlight-F4B942?style=for-the-badge&amp;labelColor=1F2937" alt="NeurIPS 2026 — Spotlight" height="30"></a>

Guanhe Huang\* · Songqiao Han\* · Tangzheng Lian · Oya Celiktutan  
King's College London · \*Equal contribution

[**Paper**](https://arxiv.org/abs/2611.10160) · [**Project Page**](https://githubhgh.github.io/dimot/)

</div>

> Training, inference and evaluation code for InterHuman, with pretrained weights.

![DiMoT overview](assets/overview.png)

<table>
  <tr>
    <td width="50%" align="center"><img src="https://githubhgh.github.io/dimot/static/gifs/latin-dance.gif" width="320" alt="latin dance"><br>They are dancing latin, stomping their feet and swaying their hips.</td>
    <td width="50%" align="center"><img src="https://githubhgh.github.io/dimot/static/gifs/playful-nudge.gif" width="320" alt="playful nudge"><br>One person sneaks up behind the other person and playfully nudges them.</td>
  </tr>
</table>

## Setup

```bash
conda create -n dimot python=3.9 -y && conda activate dimot
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

- Data: [InterHuman](https://github.com/tr3e/InterGen) → `datasets/InterHuman/`; evaluator (InterCLIP) → `checkpoints/eval/interclip.ckpt`.
- Checkpoints: [Google Drive](https://drive.google.com/open?id=1yLAje-7Hs5Fdt1HPsAjnKwhhXH0Sqcqn) → `checkpoints/`.

## Inference

```bash
cd amd
python sample.py --cfg configs/stage3_sdl25.yaml --ckpt ../checkpoints/amd_sdl25_e1399.ckpt \
    --latent_flow ../checkpoints/csa_dmhf_latent_flow_e474.ckpt --text "Two people greet each other and shake hands." --length 120 --out ../experiments/samples/demo.npz
```

## Demo

```bash
cd amd
python demo.py        # type a sentence, optionally "<sentence> | <frames>"; videos are saved to experiments/demo/
```

Rendering `sample.py` output: [docs/RENDER.md](docs/RENDER.md).

## Evaluation

```bash
cd amd
python eval_t2m.py --cfg configs/stage3_sdl25.yaml --ckpt ../checkpoints/amd_sdl25_e1399.ckpt \
    --latent_flow ../checkpoints/csa_dmhf_latent_flow_e474.ckpt --out ../experiments/eval/dimot.json
```

## Training

```bash
bash scripts/train_latent_flow.sh          # latent flow
bash scripts/train_amd.sh                  # AMD
bash scripts/train_csa_dmhf.sh             # CSA (adapter -> latent flow)
```

Append `debug` for a smoke test.

## Citation

```bibtex
@article{huang2026dimot,
  title={Improving the Diffusability of Motion Tokenizer},
  author={Huang, Guanhe and Han, Songqiao and Lian, Tangzheng and Celiktutan, Oya},
  journal={arXiv preprint arXiv:2611.10160},
  year={2026},
  url={https://arxiv.org/abs/2611.10160}
}
```

## Contact

For questions about the paper or release, please open an issue or contact [Guanhe Huang](mailto:guanhe.huang@kcl.ac.uk).

The paper is available under CC BY 4.0 on arXiv. The code is released under the MIT License (see `LICENSE`); it builds on [MLD](https://github.com/ChenFengYe/motion-latent-diffusion) (MIT) and uses the InterHuman data and evaluator of [InterGen](https://github.com/tr3e/InterGen), which have their own licenses. Licensing for model weights will be specified with their release.
