<h1 align="center">ICA Lens</h1>

<p align="center">
  <strong>Non-Gaussianity Reveals Interpretable Directions in Language Models</strong>
</p>


<p align="center">
  <a href="https://arxiv.org/abs/2606.11722"><img alt="Accepted at ICLR 2027" src="https://img.shields.io/badge/ICLR_2027-Accepted-315FA5?style=flat-square"></a>
  <a href="https://www.neuronpedia.org/icalens"><img alt="Explore on Neuronpedia" src="https://img.shields.io/badge/Neuronpedia-Explore-7353BA?style=flat-square"></a>
  <a href="https://pypi.org/project/icalens/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/icalens?style=flat-square&amp;label=PyPI&amp;color=277A95"></a>
  <a href="https://github.com/liusida/ica-lens-paper/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-28755D?style=flat-square"></a>
</p>


<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="https://liusida.github.io/ica-lens-paper/">Project page</a> ·
  <a href="https://arxiv.org/abs/2606.11722">Paper</a> ·
  <a href="https://icalens.readthedocs.io/en/latest/">Docs</a> ·
  <a href="https://icalens.readthedocs.io/zh_CN/latest/">中文文档</a> ·
  <a href="https://colab.research.google.com/drive/1n1loME2voyOdeiLdaLRJw41bTJL7qUgQ">Colab</a> ·
  <a href="https://huggingface.co/collections/sida/ica-lens">Hugging Face</a> ·
  <a href="#citation">Cite</a>
</p>


**ICA Lens** uses independent component analysis (ICA) to find interpretable
directions in the residual stream of a language model. You can inspect which
tokens activate a direction, steer generation along it, or fit a lens on your
own data without training a sparse autoencoder (SAE).

[![GPT-2 layer 0 activations projected onto a random direction and an ICA direction. The ICA projection separates a small group of related tokens in its right tail.](https://raw.githubusercontent.com/liusida/ica-lens-paper/gh-pages/assets/v2/non-gaussian-intuition.png)](https://liusida.github.io/ica-lens-paper/)

**What does ICA find?** At GPT-2 layer 0, tokens from *either*, *neither*,
*both*, and *between* stand out in one tail of the ICA projection. Along the
random direction, they blend in with the rest of the vocabulary.

## Explore on Neuronpedia

[ICA Lens is live on Neuronpedia](https://www.neuronpedia.org/icalens) across
six models. Open any example below to see the text that activates a component.
Where live inference is available, you can also test your own prompts or steer the model.

| Model           | Layers available | Example feature                                              | Live inference |
| --------------- | ---------------- | ------------------------------------------------------------ | :------------: |
| GPT-2 Small     | All 12           | [US states](https://www.neuronpedia.org/gpt2-small/6-icalens-res/31) |      Yes       |
| Gemma 2 2B      | All 26           | [Months](https://www.neuronpedia.org/gemma-2-2b/12-icalens-res/65) |      Yes       |
| Gemma 2 2B IT   | All 26           | [Possessive pronouns](https://www.neuronpedia.org/gemma-2-2b-it/12-icalens-res/19) |      Yes       |
| Qwen3.5 2B Base | 6 (every 4th)    | [First names](https://www.neuronpedia.org/qwen3.5-2b-pt/12-icalens-res/74) |       No       |
| Qwen3.5 9B Base | 8 (every 4th)    | [Music](https://www.neuronpedia.org/qwen3.5-9b-pt/16-icalens-res/352) |       No       |
| Qwen3.6 27B     | 16 (every 4th)   | [Cost and price](https://www.neuronpedia.org/qwen3.6-27b/32-icalens-res/77) |      Yes       |

Try [steering GPT-2 toward legal language](https://www.neuronpedia.org/gpt2-small/steer?index=51&saved=cmw8mpwvb001qhnlw96cvp9o5&source=8-icalens-res&strength=208.98)
or read the [Neuronpedia guide](https://docs.neuronpedia.org/research-releases/ica-lens).

## Quickstart

[Open the notebook in Colab](https://colab.research.google.com/drive/1n1loME2voyOdeiLdaLRJw41bTJL7qUgQ)
or install the package locally with Python 3.10 or later.

```bash
pip install icalens
```

Load a pretrained lens and inspect the word **bank** in context.

```python
from icalens import ICALens

lens = ICALens.from_pretrained("sida/icalens-gpt2-small-pile10k")
result = lens.analyze("She deposited the check at the bank.", layer=6)
result
```

![Notebook view showing the top three ICA components for each token. Component 543 has the highest score for bank.](https://raw.githubusercontent.com/liusida/ica-lens-paper/main/docs/assets/text-analysis-notebook.png)

In Jupyter or Colab, select a component to highlight it across tokens. Switch
between **Score** and **Energy** to compare signed scores with each component’s
share of token energy. To share the interactive view, save it as a standalone file.

```python
result.to_html("analysis.html")
```

**Try a second context.** In the example above, component 543 ranks first for
`bank`. Does it still rank first when the word refers to a riverbank?

```python
lens.analyze("She sat on the bank of the river.", layer=6)
```

The first call loads the language model and the requested lens layer. Subsequent
calls reuse the model. With `device="auto"`, ICA Lens uses CUDA when available
and falls back to CPU.

## Analyze and steer conversations

Pass a completed conversation to an instruction-tuned model. ICA Lens applies
the chat template and groups the output by message turn and template tokens.

```python
from icalens import ICALens

chat_lens = ICALens.from_pretrained("sida/icalens-qwen3.5-2b-ultrachat-1m")
conversation = [
    {"role": "user", "content": "What is the most interesting science?"},
    {"role": "assistant", "content": "Physics."},
]
result = chat_lens.analyze(conversation, layer=16)
result
```

### Compare baseline and steered generations

Use the same lens to shift component 188 by −12 at layer 5. The component
index, sign, and magnitude are specific to this lens and layer. Follow the
[steering tutorial](https://icalens.readthedocs.io/en/latest/steering/) to
calibrate an intervention for another model or concept.

```python
messages = [
    {
        "role": "user",
        "content": "If you had to pick one, what is the most interesting science? Be brief.",
    }
]

baseline = chat_lens.generate(messages, max_new_tokens=16)
steered = chat_lens.generate(
    messages, layer=5, steer=(188, -12.0), max_new_tokens=16
)
print("Baseline:", baseline)
print("Steered:", steered)
```

| Argument                          | Effect                                                       |
| --------------------------------- | ------------------------------------------------------------ |
| `steer=(component, delta)`        | Add an offset to the signed score at the current position on each generation step. |
| `clamp=(component, target_score)` | Set the score to a fixed value.                              |
| `steering_scope="all-positions"`  | Also edit every prompt position during prefill.              |

## Fit your own lens

ICA Lens runs FastICA in PyTorch. It can capture one layer at a time and fit
in blocks to limit memory use. It does not require SciPy or scikit-learn.

In our [benchmarks](https://liusida.github.io/ica-lens-paper/), full-width
lenses used **7–43× less parameter memory** than the matched SAEs.
Fitting one layer on a single NVIDIA GB10 took **under a minute** for GPT-2
Small, **5.5 minutes** for Gemma 2 2B, and **12–13 minutes** for Qwen3.5 9B Base
with one million activations and 50 FastICA iterations.

Start with a small CLI run to check the workflow on GPT-2. The reduced token
budget and iteration count are for this demo.

```bash
icalens fit text \
  --model openai-community/gpt2 \
  --dataset NeelNanda/pile-10k \
  --layers 6 \
  --token-budget 1000 \
  --max-iter 20 \
  --output icalens-output/gpt2-demo
```

<details>
<summary><strong>Fit a chat model on UltraChat</strong></summary>


```bash
icalens fit chat \
  --model Qwen/Qwen3.5-2B \
  --dataset HuggingFaceH4/ultrachat_200k \
  --layers 12 \
  --token-budget 100000 \
  --output icalens-output/qwen-demo
```

</details>

<details>
<summary><strong>Profile the fitted GPT-2 components</strong></summary>


```bash
icalens profile \
  --lens icalens-output/gpt2-demo \
  --layers all \
  --dataset NeelNanda/pile-10k \
  --split train \
  --max-tokens 10000
```

Profiling adds sign statistics, high-scoring examples, Logit Lens tokens,
and optional R-Lens readouts to the lens directory. It leaves the fitted
directions unchanged.

</details>

<details>
<summary><strong>Publish the GPT-2 lens to Hugging Face</strong></summary>


Sign in with `hf auth login` using a write-enabled token, or set `HF_TOKEN`
in your environment or a local `.env` file. Keep credentials out of version
control. Replace `username` with your Hugging Face username.

```bash
icalens publish \
  --lens icalens-output/gpt2-demo \
  username/icalens-gpt2-demo
```

The published lens records the model, activation site, layers, preprocessing,
profiles, and fitting and profiling settings. ICA Lens downloads layer and
profile files on demand.

</details>

## Documentation

| Task                   | Guides                                                       |
| ---------------------- | ------------------------------------------------------------ |
| Run an analysis        | [Getting started](https://icalens.readthedocs.io/en/latest/getting-started/) · [Text and chat](https://icalens.readthedocs.io/en/latest/text-and-chat/) |
| Interpret the results  | [Component profiles](https://icalens.readthedocs.io/en/latest/component-profiles/) · [Scores and energy](https://icalens.readthedocs.io/en/latest/scores-and-energy/) |
| Work with activations  | [Steering](https://icalens.readthedocs.io/en/latest/steering/) · [Reconstruction](https://icalens.readthedocs.io/en/latest/reconstruction/) |
| Build and share lenses | [Fitting and publishing](https://icalens.readthedocs.io/en/latest/fit-and-publish/) · [Python API](https://icalens.readthedocs.io/en/latest/api/) |

## Community

Browse the [official checkpoints](https://huggingface.co/collections/sida/ica-lens)
or [open an issue](https://github.com/liusida/ica-lens-paper/issues) to report
a bug, ask a question, or share a new lens.

**Community checkpoint.** [lmxxf](https://huggingface.co/lmxxf) contributed a
[bilingual Qwen3.8-27B lens](https://huggingface.co/lmxxf/Qwen3.8-27B-ica-lens)
covering all 64 layers, with component profiles and J-Lens readouts.
See the [checkpoint guide](https://github.com/liusida/ica-lens-paper/blob/main/community-checkpoints/qwen3.8-27b.md)
and [issue #4](https://github.com/liusida/ica-lens-paper/issues/4) for reproduction details.

## Citation

[**ICA Lens: Non-Gaussianity Reveals Interpretable Directions in Language Models**](https://arxiv.org/abs/2606.11722)  
[Sida Liu](https://liusida.com/)<sup>\*</sup>, [Feijiang Han](https://feijianghan.com/)<sup>\*</sup>, Sarah Wiegreffe, and Furong Huang  
**ICLR 2027** · <sup>\*</sup>Equal contribution

```bibtex
@inproceedings{liu2027icalens,
  title     = {{ICA Lens}: Non-Gaussianity Reveals Interpretable Directions in Language Models},
  author    = {Liu, Sida and Han, Feijiang and Wiegreffe, Sarah and Huang, Furong},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2606.11722}
}
```

## License

ICA Lens is released under the [MIT License](https://github.com/liusida/ica-lens-paper/blob/main/LICENSE).
