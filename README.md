# CORNER

Code for the paper *CORNER: Sample-Efficient Assignment of Language Models in Agentic Workflows*, by Aymen Echarghaoui, Ramesh Johari and Emily Fox.

An agentic workflow splits a problem into stages, and each stage can run a different language model. With $K$ stages and $L+1$ models there are $(L+1)^K$ assignments of models to stages. CORNER runs only $O(KL\log(KL))$ of them per task, and predicts the quality of all the others from their end-to-end scores. You can then choose the best assignment within a cost budget.

## Install

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AymenEcharghaoui/CORNER && cd CORNER
uv sync --extra notebook
uv run jupyter lab example.ipynb
```

## Use it on your workflow

[`example.ipynb`](example.ipynb) runs CORNER on a small workflow with 4 stages and 3 models. To use your own workflow, replace the function `run_workflow(assignment, task)`, which returns the score of one run, and the list of edges.

## Layout

| Path | Content |
|---|---|
| `corner/` | The method. `sampled.py` works for any number of stages. `exact.py` replaces sampling by exact sums, when the number of stages is relatively small. |
| `example.ipynb` | The example above |

## Citation

```bibtex
@misc{echarghaoui2026corner,
  title  = {CORNER: Sample-Efficient Assignment of Language Models in Agentic Workflows},
  author = {Echarghaoui, Aymen and Johari, Ramesh and Fox, Emily},
  year   = {2026}
}
```

## License

The code is under the [MIT license](LICENSE).
