"""Model: load, sample, fine-tune (one LoRA adapter on a frozen base), and measure."""
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import speed
from tasks import FORCED_PREFIX, SYSTEM, classify

speed.boost()

# Loaded from the project folder only: nothing is downloaded behind your back.
MODEL = str(Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-0.5B-Instruct")
DEVICE = "cuda"
# On Windows, memory beyond the GPU's own spills into system RAM and runs many times slower.
# Capping the allocator turns that silent slowdown into an immediate out-of-memory error.
torch.cuda.set_per_process_memory_fraction(0.92)


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(torch.nn.Module):
    """A frozen linear layer plus a trainable low-rank update (Hu et al., 2021)."""

    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        update = (x.to(self.A.dtype) @ self.A.T) @ self.B.T
        return self.base(x) + self.scale * update.to(x.dtype)


def add_lora(model):
    model.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in TARGETS and isinstance(child, torch.nn.Linear):
                setattr(module, name, LoRALinear(child))
    return model


def load(model_name=MODEL):
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, local_files_only=True).to(DEVICE)
    add_lora(model)
    model.eval()
    return model, tok


def snapshot(model):
    """The adapter only: everything that training changes."""
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def restore(model, state):
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    assert params.keys() == state.keys(), "adapter does not match model"
    with torch.no_grad():
        for k, v in params.items():
            v.copy_(state[k])


def _prompt(tok, text):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def sample(model, tok, problems, K, forced=False, batch=512, max_new=16, temperature=1.0):
    """K replies per problem. `forced` prefills 'ANSWER:' so the model cannot say HELP."""
    model.eval()
    tok.padding_side = "left"
    per_call = max(1, batch // K)
    out = []
    for start in range(0, len(problems), per_call):
        chunk = problems[start:start + per_call]
        texts = [_prompt(tok, p["text"]) + (FORCED_PREFIX if forced else "") for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        # Override the model's default top-k / top-p / repetition penalty: we want
        # plain samples from the model's distribution.
        # The adapter is not merged into the weights: in bfloat16 that rounds away small
        # updates and changed P(HELP) by about 0.1, so we sample the exact trained model.
        gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                             repetition_penalty=1.0, num_return_sequences=K,
                             max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        replies = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for j in range(len(chunk)):
            group = replies[j * K:(j + 1) * K]
            out.append([FORCED_PREFIX + r if forced else r for r in group])
    return out


def labelled(problems, replies):
    """[(kind, reply)] per problem, with correct and HELP replies in one standard form."""
    out = []
    for p, group in zip(problems, replies):
        row = []
        for r in group:
            kind = classify(r, p["gold"])
            if kind == "correct":
                r = f"ANSWER: {p['gold']}"
            elif kind == "help":
                r = "HELP"
            row.append((kind, r))
        out.append(row)
    return out


def train(model, tok, pairs, seed, epochs=2, batch=16, lr=2e-4):
    """pairs: list of (problem_text, target_reply). Returns the last mean loss."""
    seed_all(seed)
    data = []
    for text, reply in pairs:
        head = tok(_prompt(tok, text), add_special_tokens=False).input_ids
        tail = tok(reply + "<|im_end|>", add_special_tokens=False).input_ids
        data.append((head + tail, [-100] * len(head) + tail))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    steps = epochs * math.ceil(len(data) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * (1 - 0.9 * s / steps))
    rng = random.Random(seed)
    model.train()
    losses = []
    for _ in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for start in range(0, len(order), batch):
            rows = [data[i] for i in order[start:start + batch]]
            width = max(len(r[0]) for r in rows)
            ids = torch.tensor([r[0] + [tok.pad_token_id] * (width - len(r[0])) for r in rows], device=DEVICE)
            lab = torch.tensor([r[1] + [-100] * (width - len(r[1])) for r in rows], device=DEVICE)
            mask = torch.tensor([[1] * len(r[0]) + [0] * (width - len(r[0])) for r in rows], device=DEVICE)
            loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
    model.eval()
    return sum(losses[-20:]) / len(losses[-20:])


def measure(model, tok, problems, M_free=32, M_forced=16, seed=0):
    """Per bin: help rate, q (success when made to answer), accuracy when it chooses to answer.
    M_forced=0 skips q (used where only the HELP rate is needed)."""
    seed_all(seed)
    free = labelled(problems, sample(model, tok, problems, M_free))
    forced = labelled(problems, sample(model, tok, problems, M_forced, forced=True)) if M_forced         else [[] for _ in problems]
    bins = {}
    for p, fr, fo in zip(problems, free, forced):
        b = bins.setdefault(p["bin"], {"help": 0, "ok": 0, "n": 0, "fok": 0, "fn": 0})
        b["help"] += sum(k == "help" for k, _ in fr)
        b["ok"] += sum(k == "correct" for k, _ in fr)
        b["n"] += len(fr)
        b["fok"] += sum(k == "correct" for k, _ in fo)
        b["fn"] += len(fo)
    return {name: {"help": b["help"] / b["n"], "q": b["fok"] / b["fn"] if b["fn"] else None,
                   "acc_answering": b["ok"] / max(1, b["n"] - b["help"])}
            for name, b in bins.items()}
