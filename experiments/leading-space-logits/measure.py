"""Measure first-token mass for the two grammars compared in llguidance PR 412."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from llguidance import LLMatcher, grammar_from
from llguidance.hf import from_tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
}
BODY = r"/[a-zA-Z0-9_]+( [a-zA-Z0-9_]+)*!?/"
GRAMMARS = ["start: " + BODY, 'start: " "? ' + BODY]
UTTERANCES = ["pause the music", "stop recording", "play my playlist", "resume playback",
              "play some jazz", "pause this song", "record my voice", "stop the music"]
INSTRUCTION = "Classify the voice command. Answer with one label: play, pause, record, or stop."


@torch.inference_mode()
def measure(name, revision):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32).eval()
    size = model.get_output_embeddings().weight.shape[0]
    vocab = from_tokenizer(tokenizer, n_vocab=size)
    masks = []
    for grammar in GRAMMARS:
        matcher = LLMatcher(vocab, grammar_from("lark", grammar))
        bits = np.unpackbits(np.frombuffer(matcher.compute_bitmask(), np.uint8), bitorder="little")
        mask = torch.tensor(bits[:size], dtype=torch.bool)
        assert not matcher.is_error() and len(mask) == size and mask.any()
        byte_mask = np.frombuffer(matcher.compute_logit_bias(), np.uint8)
        assert np.array_equal(mask.numpy(), byte_mask[:size] != 0)
        masks.append(mask)
    strict, optional = masks
    assert (optional | ~strict).all()
    for utterance in UTTERANCES:
        content = f"{INSTRUCTION}\nCommand: {utterance}"
        contexts = {label: tokenizer.encode(content + "\nIntent:" + suffix)
                    for label, suffix in [("colon", ""), ("space", " "), ("newline", "\n")]}
        contexts["chat"] = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True)
        for boundary, ids in contexts.items():
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].double()
            prob = logits.softmax(dim=-1)
            assert prob.isfinite().all() and abs(prob.sum().item() - 1) < 1e-10
            mass = [prob[m].sum().item() for m in masks]
            extra = prob[optional & ~strict].sum().item()
            assert abs(mass[1] - mass[0] - extra) < 1e-10
            best = [int(logits.masked_fill(~m, -torch.inf).argmax()) for m in masks]
            yield dict(model=name, revision=revision, utterance=utterance, boundary=boundary,
                       prompt_ids=" ".join(map(str, ids)), strict_tokens=int(strict.sum()),
                       optional_tokens=int(optional.sum()), strict_mass=mass[0],
                       optional_mass=mass[1], extra_mass=extra, original_argmax=int(logits.argmax()),
                       strict_argmax=best[0], optional_argmax=best[1])


if __name__ == "__main__":
    torch.set_num_threads(4)
    with Path(sys.argv[1]).open("w", newline="") as stream:
        writer = None
        for model_name, model_revision in MODELS.items():
            for row in measure(model_name, model_revision):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()
