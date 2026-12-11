# Leading spaces at the first constrained token

Follow-up measurement for [issue 277](https://github.com/guidance-ai/llguidance/issues/277), using the two grammars from [PR 412](https://github.com/guidance-ai/llguidance/pull/412). The CSV records 64 paired observations across two pinned instruct models, eight short voice commands and four prompt boundaries. Both masks see the same next-token logits in each pair.

The table reports the median additional percentage points of original next-token probability admitted when the grammar allows an initial ASCII space. Parentheses give the number of commands (out of eight) for which the highest-probability allowed token ID changed.

| Prompt ending | TinyLlama 1.1B Chat | SmolLM2 135M Instruct |
| --- | ---: | ---: |
| `Intent:` | 98.01 (8) | 96.61 (8) |
| `Intent:` and a space | 19.20 (8) | 20.09 (0) |
| `Intent:` and a newline | 2.81 (2) | 0.56 (0) |
| Native chat generation prompt | 0.03 (0) | 0.23 (0) |

The three raw prompts differ only in their final whitespace. Chat uses the same instruction and command in a user message and the model's own generation template, without the raw prompt's final label cue. The chat condition therefore changes more than whitespace. The strict and optional grammars allow 10,283 and 24,151 initial token IDs for TinyLlama, and 15,510 and 47,105 for SmolLM2. A change of token ID can preserve the label text. This experiment measures the first decoding position only. It does not evaluate intent accuracy or isolate a causal effect of tokenizer preprocessing.

## Reproduce

On macOS arm64 with Python 3.12.3, from this directory:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.15.0 transformers==4.57.6 tokenizers==0.22.2 llguidance==1.9.1 numpy==2.5.5 safetensors==0.8.0 sentencepiece==0.2.3
.venv/bin/python measure.py reproduced.csv
```

The first run downloads the two pinned public checkpoints. The model revisions, prompts and grammars are in measure.py. In results.csv each mass is a fraction of the full unmasked softmax, and prompt_ids are the actual encoded inputs. Inference uses float32 on CPU, and probabilities are normalized and summed in float64. The script cross-checks each packed mask against the per-token byte mask and checks the probability difference against the direct sum for newly admitted tokens.
