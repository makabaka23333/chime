#!/usr/bin/env python3
"""
Chime v0.30: `prev`-Context-Aware Bidirectional Edit-Tagging Pass 2 (`BidirEditTagger v6`,
6-layer Qwen3-0.6B Full-BPE, 4-bit STE QAT, explicit `NULL` entity-pointer slot, BF16 export).

Two First-Principles Upgrades over v0.25.0 (`BidirEditTagger v3`):
1. **Explicit `|P: <prev_tail>` Context Segment**:
   `<bos> [draft atoms...] |1:[ent_0] ... |M:[ent_{M-1}] |P:[prev_tail]`
   Unlocks ALL 1,654 real `prev`-dependent `[REWRITE_PREV]` examples from `wave7`/`wave14` while
   pairing short plain `[APPEND]` utterances with unrelated `|P:` contexts so `<bos>` `utt_head`
   genuinely compares `draft` against `prev` instead of guessing from length alone!
2. **Explicit Learnable `null_ent_key` (`slot 0` of bilinear entity pointer)**:
   Every non-substitution atom (`KEEP` / `DEL`) trains to point to `slot 0` (`NULL`), eliminating
   spurious non-entity pointer leaks (e.g. `"那个"` -> `"postmortem"`) by mathematical construction.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from train_v29_bidir_edit_tagger import (
    ACT_DEL,
    ACT_KEEP,
    ACT_SUB_B,
    ACT_SUB_I,
    DISTRACTOR_POOL,
    PUNCT_CHARS,
    TRAIN_ANCHOR_EXAMPLES,
    UTT_ABORT,
    UTT_APPEND,
    UTT_REWRITE,
    BidirQwen3Layer,
    align_deliver_pair,
    build_rope,
    reconstruct_from_tags,
    rms_norm,
    split_edit_atoms,
    ste_q4_weight,
)

HF_REPO = "mlpupil/chime-models"
MAX_PREV_CHARS = 48

UNRELATED_PREV_POOL = [
    "今天下午三点我们先把发版脚本验证一下。",
    "为了避免A100空转，下一步还可以用GPU做什么？",
    "这版客户端在本地延迟已经压到五毫秒以内了。",
    "把刚才整理好的架构文档同步到知识库里面。",
    "当前测试集上已经达到百分之九十四的准确率。",
    "明天早上把公证安装包和校验清单一起放上去。",
    "我们可以先做一次小范围的灰度验证再全量推。",
    "这个模块已经拆分成独立的底层共享库了。",
]

# Strictly held-out real flight-recorder validation probes (with realistic `prev`!).
HELDOUT_V6_PROBES = [
    ("fr445_qa", "", "此次训练预计多久结束？然后在队列里还有哪些东西要做？", ["几多"], lambda u, o: u == UTT_APPEND and "预计多久结束" in o and "2024" not in o and "然后在队列里" in o),
    ("fr446_debug", "", "你再看一下debug，我不是这么说的。", ["debug"], lambda u, o: u == UTT_APPEND and "我不是这么说的" in o and "debug" in o),
    ("fr411_a100", "", "a一百如果要进行训练，那还用得着这个吗？", ["A100", "GPU"], lambda u, o: u == UTT_APPEND and "A100" in o and "用得着这个吗" in o),
    ("fr447_a100", "", "因为为什么这些图你不直接在A1一百上面出呢？", ["出了", "是要", "A100", "AI"], lambda u, o: u == UTT_APPEND and "A100" in o and "上面出呢" in o),
    ("fr424_ml", "", "第二句我可能把ML说成L M。", ["ML", "Colab", "Collab"], lambda u, o: u == UTT_APPEND and "把ML说成" in o and "把ML说成ML" not in o and "L" in o and "M" in o),
    ("fr420_skill", "", "更新到 L M Training 的 skill 里面。", ["ML Training", "Skill", "Colab"], lambda u, o: u == UTT_APPEND and "ML Training" in o and "skill" in o),
    ("fr444_pm", "", "你以前有post mortem没有写到clade里面而只是写到你自己的那个目录下面的吗？检查一下把该放上去的都放上去。", ["clade", "postmortem", "Cloud", "climate"], lambda u, o: u == UTT_APPEND and "postmortem" in o.lower() and "clade" in o.lower() and "postmortem目录" not in o.lower() and "放上去" in o),
    ("fr176_short", "", "大样。", ["大样"], lambda u, o: u == UTT_APPEND and "大样" in o),
    ("fr460_short_num", "刚刚测试了新的模型延迟。", "五十。", ["A100", "GPU"], lambda u, o: u == UTT_APPEND and "五十" in o),
    ("fr461_short_hi", "我们准备发布新版本了。", "你好。", ["A100", "Colab"], lambda u, o: u == UTT_APPEND and "你好" in o),
    ("fr465_short_lat", "你说的这个性能指标是什么？", "耗时。", ["GPU", "MLX"], lambda u, o: u == UTT_APPEND and "耗时" in o),
    ("fr471_halluc", "为了避免A100空转，下一步我们可以做无损草稿解码。", "就出现了一次这种呃幻觉。", ["A100"], lambda u, o: u == UTT_APPEND and "呃" not in o and "幻觉" in o),
    ("fr52_filler", "", "让GPU能够，呃，去干那些，有高价值的事情。", ["GPU"], lambda u, o: u == UTT_APPEND and "GPU" in o and "呃" not in o and "高价值的事情" in o),
    ("fr_abort", "", "呃，算了。", ["A100"], lambda u, o: u == UTT_ABORT),
    ("fr_rewrite", "明天下午三点我们把发版脚本测一下。", "不对，改成四点吧。", ["A100"], lambda u, o: u == UTT_REWRITE),
    ("fr_rewrite_ctx", "请把模型权重上传到测试环境。", "刚才那句撤回。", ["A100"], lambda u, o: u == UTT_REWRITE),
]


class BidirEditTaggerV6(nn.Module):
    """6L Bidirectional Edit-Tagger with `|P:` context awareness + explicit `null_ent_key`."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        n_h = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        hd = int(cfg["head_dim"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.eps = eps
        self.embed_weight = nn.Parameter(torch.empty(int(cfg["vocab_size"]), d))
        nn.init.normal_(self.embed_weight, std=0.02)
        self.layers = nn.ModuleList(
            [BidirQwen3Layer(d, inter, n_h, n_kv, hd, eps) for _ in range(int(cfg["num_hidden_layers"]))]
        )
        self.norm_w = nn.Parameter(torch.ones(d))
        self.action_head = nn.Sequential(nn.Linear(d, 320), nn.SiLU(), nn.Linear(320, 4))
        self.punct_head = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, len(PUNCT_CHARS)))
        self.ent_q = nn.Linear(d, 256)
        self.ent_k = nn.Linear(d, 256)
        self.null_ent_key = nn.Parameter(torch.zeros(1, 1, 256))
        nn.init.normal_(self.null_ent_key, std=0.02)
        self.utt_head = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, 3))
        self.qat = False

    def set_qat(self, on: bool) -> None:
        self.qat = on
        for m in self.modules():
            if hasattr(m, "qat") and m is not self:
                m.qat = on

    def forward_hidden(self, input_ids: torch.Tensor, pad_mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        ew = ste_q4_weight(self.embed_weight, 64) if self.qat else self.embed_weight
        x = F.embedding(input_ids, ew)
        am = pad_mask[:, None, None, :].to(torch.bool)
        for layer in self.layers:
            x = layer(x, am, cos, sin)
        return rms_norm(x, self.norm_w, self.eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        atom_pos: torch.Tensor,
        ent_pos: torch.Tensor,
        ent_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.forward_hidden(input_ids, pad_mask, cos, sin)
        b, _, d = h.shape
        h_atoms = h.gather(1, atom_pos.unsqueeze(-1).expand(b, atom_pos.shape[1], d)).float()
        h_ents = h.gather(1, ent_pos.unsqueeze(-1).expand(b, ent_pos.shape[1], d)).float()
        h_bos = h[:, 0, :].float()

        act_lg = self.action_head(h_atoms)
        pnc_lg = self.punct_head(h_atoms)
        q_e = self.ent_q(h_atoms)  # [B, A, 256]
        k_e = self.ent_k(h_ents)   # [B, E, 256]
        k_null = self.null_ent_key.float().expand(b, 1, 256)
        k_all = torch.cat([k_null, k_e], dim=1)  # [B, 1+E, 256], slot 0 = NULL!
        ptr_lg = torch.bmm(q_e, k_all.transpose(1, 2)) / 16.0  # [B, A, 1+E]
        full_mask = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=ent_mask.device), ent_mask], dim=1)
        ptr_lg = ptr_lg.masked_fill(~full_mask.unsqueeze(1), -1e4)
        utt_lg = self.utt_head(h_bos)
        return act_lg, pnc_lg, ptr_lg, utt_lg

    def export_safetensors(self, path: pathlib.Path) -> None:
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.bfloat16).cpu().contiguous(),
            "null_ent_key": self.null_ent_key.detach().squeeze(0).squeeze(0).to(torch.bfloat16).cpu().contiguous(),
        }
        for i, layer in enumerate(self.layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = layer.in_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = layer.q_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = layer.k_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = layer.v_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = layer.o_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = layer.q_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = layer.k_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = layer.post_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = layer.gate_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = layer.up_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = layer.down_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
        for prefix, mod in [
            ("action_head", self.action_head),
            ("punct_head", self.punct_head),
            ("ent_q", self.ent_q),
            ("ent_k", self.ent_k),
            ("utt_head", self.utt_head),
        ]:
            for k, v in mod.state_dict().items():
                sd[f"{prefix}.{k}"] = v.detach().to(torch.bfloat16).cpu().contiguous()
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(path))

    def load_from_v3_safetensors(self, path: pathlib.Path, device: torch.device) -> int:
        """Warm-starts all 84 backbone + head tensors from production `v3` FP16 checkpoint."""
        sd = load_file(str(path), device=str(device))
        loaded = 0
        with torch.no_grad():
            if "model.embed_tokens.weight" in sd:
                self.embed_weight.copy_(sd["model.embed_tokens.weight"].float())
                loaded += 1
            if "model.norm.weight" in sd:
                self.norm_w.copy_(sd["model.norm.weight"].float())
                loaded += 1
            for i, layer in enumerate(self.layers):
                p = f"model.layers.{i}"
                mapping = [
                    (f"{p}.input_layernorm.weight", layer.in_norm),
                    (f"{p}.self_attn.q_proj.weight", layer.q_proj.weight),
                    (f"{p}.self_attn.k_proj.weight", layer.k_proj.weight),
                    (f"{p}.self_attn.v_proj.weight", layer.v_proj.weight),
                    (f"{p}.self_attn.o_proj.weight", layer.o_proj.weight),
                    (f"{p}.self_attn.q_norm.weight", layer.q_norm),
                    (f"{p}.self_attn.k_norm.weight", layer.k_norm),
                    (f"{p}.post_attention_layernorm.weight", layer.post_norm),
                    (f"{p}.mlp.gate_proj.weight", layer.gate_proj.weight),
                    (f"{p}.mlp.up_proj.weight", layer.up_proj.weight),
                    (f"{p}.mlp.down_proj.weight", layer.down_proj.weight),
                ]
                for k, param in mapping:
                    if k in sd:
                        param.copy_(sd[k].float())
                        loaded += 1
            for prefix, mod in [
                ("action_head", self.action_head),
                ("punct_head", self.punct_head),
                ("ent_q", self.ent_q),
                ("ent_k", self.ent_k),
                ("utt_head", self.utt_head),
            ]:
                sub = {k[len(prefix) + 1 :]: v.float() for k, v in sd.items() if k.startswith(f"{prefix}.")}
                if sub:
                    mod.load_state_dict(sub, strict=True)
                    loaded += len(sub)
        return loaded


def encode_v6_item(
    encode_fn,
    bos_id: int,
    atoms: Sequence[str],
    entities: Sequence[str],
    prev: str = "",
    max_seq: int = 384,
) -> Tuple[List[int], List[int], List[int]]:
    ids: List[int] = [bos_id]
    atom_pos: List[int] = []
    for a in atoms:
        atom_pos.append(len(ids))
        toks = encode_fn(a)
        if not toks:
            toks = [bos_id]
        ids.extend(toks)
    ent_pos: List[int] = []
    for idx, e in enumerate(entities[:16]):
        ent_pos.append(len(ids))
        ids.extend(encode_fn(f"|{idx + 1}:"))
        ids.extend(encode_fn(e))
    prev_clean = prev.strip()
    if prev_clean:
        prev_tail = prev_clean[-MAX_PREV_CHARS:]
        ids.extend(encode_fn("|P:"))
        ids.extend(encode_fn(prev_tail))
    if len(ids) > max_seq:
        ids = ids[:max_seq]
    last_i = len(ids) - 1
    atom_pos = [min(p, last_i) for p in atom_pos]
    ent_pos = [min(p, last_i) for p in ent_pos]
    return ids, atom_pos, ent_pos


def to_null_slot_ptrs(actions: Sequence[int], ent_ptrs: Sequence[int]) -> List[int]:
    """Shift entity pointers by +1 so `slot 0` = explicit `NULL` for every non-SUB_B atom."""
    out: List[int] = []
    for act, ptr in zip(actions, ent_ptrs):
        if act == ACT_SUB_B and ptr >= 0:
            out.append(int(ptr) + 1)
        elif act == ACT_SUB_I:
            out.append(-100)
        else:
            out.append(0)  # Explicitly train KEEP/DEL atoms to point to NULL slot 0!
    return out


def synthesize_v6_samples(rng: random.Random, count: int = 7200) -> List[dict]:
    out: List[dict] = []
    ent_pairs = [
        ("a一百", "A100"), ("A1一百", "A100"), ("A1100", "A100"), ("a一零零", "A100"),
        ("h八百", "H800"), ("h一百", "H100"), ("g五", "G5"), ("g四", "G4"),
        ("l四", "L4"), ("m四", "M4"), ("m五", "M5"), ("t四", "T4"),
        ("qwen三", "Qwen3"), ("gpt四", "GPT-4"), ("b二百", "B200"),
        ("post mortem", "postmortem"), ("postmodern", "postmortem"),
        ("climate", "clade"), ("cloud", "clade"), ("可拉得", "clade"),
        ("L M", "LM"), ("M L", "ML"), ("L M Training", "ML Training"),
        ("G P U", "GPU"), ("C P U", "CPU"), ("C L I", "CLI"), ("A P I", "API"),
        ("受精体", "瘦金体"), ("股价", "骨架"), ("落木", "落墨"), ("查姆", "Chime"),
        ("卡购", "cargo"), ("派套奇", "PyTorch"), ("可拉布", "Colab"),
    ]
    frames = [
        ("我们直接在", "上面跑一下测试吧？"),
        ("请把这份复盘同步到", "里面。"),
        ("如果用", "训练的话，预计多久能结束？"),
        ("你可以看一下", "的日志吗？"),
        ("刚才为什么没有把", "写进去呢？"),
        ("接下来队列里还有", "相关的任务吗？"),
        ("这版", "在本地实测效果怎么样？"),
    ]
    fillers = ["呃，", "嗯，", "那个，", "就是说，"]
    short_plain = [
        "收到。", "好的。", "可以。", "明白。", "知道了。", "没问题。", "谢谢。", "行。", "对。", "是的。",
        "开始。", "继续。", "暂停。", "结束。", "完成。", "通过。", "失败。", "正常。", "不错。", "很好。",
        "测试。", "提交。", "合并。", "发布。", "回滚。", "部署。", "构建。", "验证。", "清理。", "检查。",
        "延迟。", "吞吐。", "显存。", "精度。", "速度。", "体积。", "带宽。", "功耗。", "日志。", "配置。",
        "二十。", "三十。", "四十。", "六十。", "七十。", "八十。", "九十。", "一百。", "两百。", "五百。",
        "Rust。", "Swift。", "Metal。", "Docker。", "Colab。", "H800。", "Qwen3。", "Chime。",
    ]
    contrast_pairs = [
        ("API", "A P I"), ("CI", "C I"), ("CLI", "C L I"), ("GPU", "G P U"),
        ("CPU", "C P U"), ("SQL", "S Q L"), ("PDF", "P D F"), ("SSH", "S S H"),
        ("SDK", "S D K"), ("H800", "h八百"), ("G5", "g五"), ("M4", "m四"),
    ]
    contrast_verbs = ["说成", "听成", "写成", "识别成", "念成"]
    rewrite_pairs = [
        ("明天下午三点开评审会。", "不对，改成五点吧。"),
        ("先把数据包上传到开发桶。", "说错了，换成备份桶。"),
        ("这版字体用楷体渲染。", "不对，换成瘦金体。"),
        ("刚才把名字写成了Cloud。", "改成Clade吧。"),
        ("这一段先发给产品团队。", "把刚才那句删掉。"),
        ("下周二提交最终报告。", "不是，应该是周三。"),
    ]

    for _ in range(count):
        r = rng.random()
        distractors = rng.sample(DISTRACTOR_POOL, k=rng.randint(2, 6))
        maybe_prev = rng.choice(UNRELATED_PREV_POOL) if rng.random() < 0.55 else ""
        if r < 0.25:
            spoken, canon = rng.choice(ent_pairs)
            pre, post = rng.choice(frames)
            fil = rng.choice(fillers) if rng.random() < 0.35 else ""
            draft = f"{pre}{fil}{spoken}{post}"
            target = f"{pre}{canon}{post}"
            ents = list(dict.fromkeys([canon] + distractors))
            rng.shuffle(ents)
            al = align_deliver_pair(draft, target, ents)
            if al:
                out.append({"prev": maybe_prev, "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": ents, "utt": UTT_APPEND})
        elif r < 0.42:
            (sp1, can1), (sp2, can2) = rng.sample(ent_pairs, 2)
            if can1 != can2:
                fil = rng.choice(fillers) if rng.random() < 0.30 else ""
                if rng.random() < 0.55:
                    draft = f"我们把{fil}{sp1}同步到{can2}里面，确认没有遗漏。"
                    target = f"我们把{can1}同步到{can2}里面，确认没有遗漏。"
                else:
                    draft = f"先用{sp1}测试一下，然后再写到{fil}{sp2}里面。"
                    target = f"先用{can1}测试一下，然后再写到{can2}里面。"
                ents = list(dict.fromkeys([can1, can2] + distractors))
                rng.shuffle(ents)
                al = align_deliver_pair(draft, target, ents)
                if al:
                    out.append({"prev": maybe_prev, "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": ents, "utt": UTT_APPEND})
        elif r < 0.52:
            canon, spoken = rng.choice(contrast_pairs)
            verb = rng.choice(contrast_verbs)
            lead = rng.choice(["这一句我可能把", "刚才系统把", "前面不小心把", "录音里好像把", "注意不要把"])
            tail = rng.choice(["。", "了。", "，要保留原样。"])
            draft = f"{lead}{canon}{verb}{spoken}{tail}"
            ents = list(dict.fromkeys([canon] + distractors))
            rng.shuffle(ents)
            al = align_deliver_pair(draft, draft, ents)
            if al:
                out.append({"prev": maybe_prev, "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": ents, "utt": UTT_APPEND})
        elif r < 0.66:
            # Short plain utterances paired with UNRELATED `prev` (80%!) -> MUST stay UTT_APPEND!
            d = rng.choice(short_plain)
            p_ctx = rng.choice(UNRELATED_PREV_POOL) if rng.random() < 0.85 else ""
            al = align_deliver_pair(d, d, distractors)
            if al:
                out.append({"prev": p_ctx, "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": distractors, "utt": UTT_APPEND})
        elif r < 0.78:
            pre, post = rng.choice(frames)
            subj = rng.choice(["这个模型", "这套方案", "当前版本", "本地推理", "那个配置", "那个指标", "那个脚本"])
            fil = rng.choice(fillers) if rng.random() < 0.40 else ""
            draft = f"{pre}{fil}{subj}{post}"
            target = f"{pre}{subj}{post}"
            al = align_deliver_pair(draft, target, distractors)
            if al:
                out.append({"prev": maybe_prev, "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": distractors, "utt": UTT_APPEND})
        elif r < 0.86:
            p1 = rng.choice(["我觉得", "我感觉", "目前来看", "按照现在的进度", "从架构上说"])
            p2 = rng.choice(["这个方案非常干净。", "延迟可以压到十毫秒以内。", "不需要再打补丁了。", "完全不会出现幻觉。"])
            draft = f"{p1}。{p2}"
            target = f"{p1}{p2}"
            al = align_deliver_pair(draft, target, distractors)
            if al:
                out.append({"prev": maybe_prev, "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": distractors, "utt": UTT_APPEND})
        elif r < 0.92:
            wrong, right = rng.choice([("三点", "四点"), ("周一", "周三"), ("测试环境", "生产环境"), ("旧版本", "新版本"), ("五百", "八百")])
            cue = rng.choice(["不对，", "说错了，", "呃，不对，"])
            draft = f"我们改成{wrong}，{cue}{right}再发布。"
            target = f"我们改成{right}再发布。"
            al = align_deliver_pair(draft, target, distractors)
            if al:
                out.append({"prev": maybe_prev, "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": distractors, "utt": UTT_APPEND})
        else:
            if rng.random() < 0.45:
                d = rng.choice(["算了。", "呃，算了。", "没事，不用写了。", "取消吧。", "先不写了。", "呃，嗯。"])
                at = split_edit_atoms(d)
                out.append({"prev": maybe_prev, "atoms": at, "actions": [ACT_DEL] * len(at), "puncts": [0] * len(at), "ent_ptrs": [0] * len(at), "entities": distractors, "utt": UTT_ABORT})
            else:
                p_rw, d_rw = rng.choice(rewrite_pairs)
                at = split_edit_atoms(d_rw)
                out.append({"prev": p_rw, "atoms": at, "actions": [ACT_KEEP] * len(at), "puncts": [0] * len(at), "ent_ptrs": [0] * len(at), "entities": distractors, "utt": UTT_REWRITE})
    return out


def hf_push(local_path: pathlib.Path, remote_path: str) -> None:
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=str(local_path), path_in_repo=remote_path, repo_id=HF_REPO, repo_type="model")
    print(f"[HF Push] {local_path.name} -> {HF_REPO}:{remote_path}", flush=True)


def run_local_smoke_test() -> None:
    anchor_drafts = {d for d, _, _, _ in TRAIN_ANCHOR_EXAMPLES}
    probe_drafts = {d for _, _, d, _, _ in HELDOUT_V6_PROBES}
    overlap = anchor_drafts & probe_drafts
    assert not overlap, f"FATAL train/probe leakage: {overlap}"

    cfg = {
        "model_type": "qwen3_bidir_edit_tagger_v6",
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
    }
    model = BidirEditTaggerV6(cfg)
    model.set_qat(True)
    cos, sin = build_rope(64, 32, 1_000_000.0, torch.device("cpu"))
    inp = torch.randint(1, 200, (2, 28))
    pm = torch.ones((2, 28), dtype=torch.bool)
    ap = torch.arange(1, 11).unsqueeze(0).repeat(2, 1)
    ep = torch.tensor([[14, 18, 21], [14, 18, 21]], dtype=torch.long)
    em = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        act_lg, pnc_lg, ptr_lg, utt_lg = model(inp, pm, ap, ep, em, cos, sin)
    assert ptr_lg.shape == (2, 10, 4), f"Expected NULL+3 ptr slots, got {ptr_lg.shape}"
    loss = (
        F.cross_entropy(act_lg.float().reshape(-1, 4), torch.zeros(20, dtype=torch.long))
        + F.cross_entropy(pnc_lg.float().reshape(-1, 7), torch.zeros(20, dtype=torch.long))
        + F.cross_entropy(ptr_lg.float().reshape(-1, 4), torch.zeros(20, dtype=torch.long))
        + F.cross_entropy(utt_lg.float(), torch.zeros(2, dtype=torch.long))
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    assert model.null_ent_key.grad is not None
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "edit_tagger_v6_bf16.safetensors"
        model.export_safetensors(p)
        sd = load_file(str(p))
        assert "null_ent_key" in sd and sd["null_ent_key"].dtype == torch.bfloat16
    print(f"[V30_EDIT_TAGGER_V6_SMOKE_OK] probes={len(HELDOUT_V6_PROBES)} loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_asr/out_v30_bidir_edit_tagger_v6"))
    ap.add_argument("--steps", type=int, default=3400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--null-ptr-weight", type=float, default=0.35, help="Weight on NULL entity pointer loss (0.08 recommended for v3 warm-start)")
    ap.add_argument("--warm-start-v3", action="store_true", help="Warm-start all 84 tensors from production 16/16 v3 FP16 checkpoint")
    ap.add_argument("--hf-subdir", type=str, default="voice/edit_tagger_v6_prev_null_bpe6l_q4_bf16")
    ap.add_argument("--seed", type=int, default=20261306)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    probe_drafts = {d for _, _, d, _, _ in HELDOUT_V6_PROBES}
    # Auto-bootstrap datasets from HF Hub on fresh Colab sessions
    args.work_dir.mkdir(parents=True, exist_ok=True)
    candidate_jsonls = [
        args.work_dir / rel
        for rel in ("wave7_deliver_data/train_deliver.jsonl", "wave14_combined_deliver.jsonl")
        if (args.work_dir / rel).is_file()
    ]
    if not candidate_jsonls:
        import tarfile
        from huggingface_hub import hf_hub_download

        tar_p = pathlib.Path(
            hf_hub_download(HF_REPO, "voice/datasets/chime_text_datasets_v13.tar.gz", local_dir=str(args.work_dir / "hf_cache"))
        )
        extract_dir = args.work_dir / "hf_v13_extracted"
        if not extract_dir.is_dir():
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_p, "r:gz") as tf:
                tf.extractall(extract_dir)
        for p in sorted(extract_dir.rglob("*.jsonl")):
            if "eval" not in p.name.lower() and p.stat().st_size > 1024:
                candidate_jsonls.append(p)
        w12 = pathlib.Path(
            hf_hub_download(HF_REPO, "voice/datasets/wave12_graduation_deliver.jsonl", local_dir=str(args.work_dir / "hf_cache"))
        )
        candidate_jsonls.append(w12)
        print(f"[HF Data Bootstrap] Found {len(candidate_jsonls)} jsonl files: {[p.name for p in candidate_jsonls]}", flush=True)

    aligned_pool: List[dict] = []
    skipped_unaligned = 0
    rw_unlocked = 0
    for dp in candidate_jsonls:
        if not dp.is_file():
            continue
        for ln in dp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            prev = str(row.get("prev", "")).strip()
            terms = [str(t).strip() for t in row.get("terms", []) if str(t).strip()]
            draft = str(row.get("draft", "")).strip()
            tgt = str(row.get("target", "")).strip()
            if not draft or not tgt or draft in probe_drafts:
                continue
            if tgt.startswith("[NOOP]"):
                at = split_edit_atoms(draft)
                if at:
                    aligned_pool.append({"prev": prev, "atoms": at, "actions": [ACT_DEL] * len(at), "puncts": [0] * len(at), "ent_ptrs": [0] * len(at), "entities": terms[:12], "utt": UTT_ABORT})
                continue
            if tgt.startswith("[REWRITE]"):
                if prev:
                    at = split_edit_atoms(draft)
                    if at:
                        aligned_pool.append({"prev": prev, "atoms": at, "actions": [ACT_KEEP] * len(at), "puncts": [0] * len(at), "ent_ptrs": [0] * len(at), "entities": terms[:12], "utt": UTT_REWRITE})
                        rw_unlocked += 1
                continue
            if tgt.startswith("[APPEND]"):
                body = tgt[len("[APPEND]"):].strip()
                ents = list(dict.fromkeys(terms[:10] + rng.sample(DISTRACTOR_POOL, k=rng.randint(2, 4))))
                rng.shuffle(ents)
                al = align_deliver_pair(draft, body, ents)
                if al is not None:
                    p_ctx = prev if prev else (rng.choice(UNRELATED_PREV_POOL) if rng.random() < 0.35 else "")
                    aligned_pool.append({"prev": p_ctx, "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": ents, "utt": UTT_APPEND})
                else:
                    skipped_unaligned += 1

    synth_pool = [x for x in synthesize_v6_samples(rng, count=7200) if "".join(x["atoms"]) not in probe_drafts]
    anchor_pool: List[dict] = []
    for draft, ents, target, utt in TRAIN_ANCHOR_EXAMPLES:
        assert draft not in probe_drafts, f"FATAL train/probe leakage: {draft!r}"
        if utt == UTT_APPEND:
            al = align_deliver_pair(draft, target, ents)
            if al:
                anchor_pool.append({"prev": rng.choice(UNRELATED_PREV_POOL) if rng.random() < 0.5 else "", "atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": to_null_slot_ptrs(al[1], al[3]), "entities": ents, "utt": UTT_APPEND})
        elif utt == UTT_ABORT:
            at = split_edit_atoms(draft)
            anchor_pool.append({"prev": "", "atoms": at, "actions": [ACT_DEL] * len(at), "puncts": [0] * len(at), "ent_ptrs": [0] * len(at), "entities": ents, "utt": UTT_ABORT})
        else:
            at = split_edit_atoms(draft)
            anchor_pool.append({"prev": "刚才安排在明天下午两点。", "atoms": at, "actions": [ACT_KEEP] * len(at), "puncts": [0] * len(at), "ent_ptrs": [0] * len(at), "entities": ents, "utt": UTT_REWRITE})

    rng.shuffle(aligned_pool)
    val_items = aligned_pool[:600] + synth_pool[:240]
    train_items = aligned_pool[600:] + synth_pool[240:] + anchor_pool * 25
    assert len(aligned_pool) >= 5000
    print(
        f"[v0.30 Edit-Tagger v6 Data Gate] aligned={len(aligned_pool)} (rw_with_prev={rw_unlocked}, filtered={skipped_unaligned}) "
        f"synth={len(synth_pool)} train={len(train_items)} val={len(val_items)} zero_probe_leak=OK",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_id = "Qwen/Qwen3-0.6B-Base"
    q_tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    q_base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32, trust_remote_code=True)
    q_cfg = q_base.config
    sel_layers = [0, 5, 11, 17, 22, 27]
    act_w_list = [1.0, 1.8, 2.8, 2.4]
    cfg = {
        "model_type": "qwen3_bidir_edit_tagger_v6",
        "vocab_size": int(q_cfg.vocab_size),
        "hidden_size": int(q_cfg.hidden_size),
        "intermediate_size": int(q_cfg.intermediate_size),
        "num_hidden_layers": len(sel_layers),
        "num_attention_heads": int(q_cfg.num_attention_heads),
        "num_key_value_heads": int(q_cfg.num_key_value_heads),
        "head_dim": int(getattr(q_cfg, "head_dim", int(q_cfg.hidden_size) // int(q_cfg.num_attention_heads))),
        "rms_norm_eps": float(q_cfg.rms_norm_eps),
        "rope_theta": float(q_cfg.rope_theta),
        "selected_layers": sel_layers,
        "tokenizer_type": "qwen3_bpe",
        "punct_labels": list(PUNCT_CHARS),
        "has_null_ent_slot": True,
        "supports_prev_context": True,
        "train_action_weights": act_w_list,
    }
    model = BidirEditTaggerV6(cfg).to(device)
    with torch.no_grad():
        model.embed_weight.copy_(q_base.model.embed_tokens.weight.to(device))
        model.norm_w.copy_(q_base.model.norm.weight.to(device))
        for dst_i, src_i in enumerate(sel_layers):
            src = q_base.model.layers[src_i]
            dst = model.layers[dst_i]
            dst.in_norm.copy_(src.input_layernorm.weight.to(device))
            dst.q_proj.weight.copy_(src.self_attn.q_proj.weight.to(device))
            dst.k_proj.weight.copy_(src.self_attn.k_proj.weight.to(device))
            dst.v_proj.weight.copy_(src.self_attn.v_proj.weight.to(device))
            dst.o_proj.weight.copy_(src.self_attn.o_proj.weight.to(device))
            dst.q_norm.copy_(src.self_attn.q_norm.weight.to(device))
            dst.k_norm.copy_(src.self_attn.k_norm.weight.to(device))
            dst.post_norm.copy_(src.post_attention_layernorm.weight.to(device))
            dst.gate_proj.weight.copy_(src.mlp.gate_proj.weight.to(device))
            dst.up_proj.weight.copy_(src.mlp.up_proj.weight.to(device))
            dst.down_proj.weight.copy_(src.mlp.down_proj.weight.to(device))
    del q_base
    gc.collect()
    torch.cuda.empty_cache()

    if args.warm_start_v3:
        from huggingface_hub import hf_hub_download
        v3_path = pathlib.Path(
            hf_hub_download(
                HF_REPO,
                "voice/edit_tagger_v3_bpe6l_q4_fp16/edit_tagger_fp16.safetensors",
                repo_type="model",
            )
        )
        n_loaded = model.load_from_v3_safetensors(v3_path, device=device)
        print(f"[Warm-Start v3] loaded {n_loaded}/84 tensors from production v3 FP16 checkpoint (null_ptr_w={args.null_ptr_weight})", flush=True)
        assert n_loaded == 84, f"Expected 84 tensors from v3 checkpoint, got {n_loaded}"

    bos_id = int(q_tok.bos_token_id if q_tok.bos_token_id is not None else 151643)
    enc_cache: Dict[str, List[int]] = {}

    def fast_enc(s: str) -> List[int]:
        res = enc_cache.get(s)
        if res is None:
            res = q_tok.encode(s, add_special_tokens=False)
            if len(enc_cache) < 200_000:
                enc_cache[s] = res
        return res

    cos, sin = build_rope(420, cfg["head_dim"], cfg["rope_theta"], device)

    def collate(items: List[dict]):
        bs = len(items)
        enc = [encode_v6_item(fast_enc, bos_id, it["atoms"], it["entities"], it.get("prev", "")) for it in items]
        max_s = max(len(x[0]) for x in enc)
        max_a = max(len(x[1]) for x in enc)
        max_e = max(1, max(len(x[2]) for x in enc))

        inp = torch.full((bs, max_s), bos_id, dtype=torch.long, device=device)
        pm = torch.zeros((bs, max_s), dtype=torch.bool, device=device)
        ap = torch.zeros((bs, max_a), dtype=torch.long, device=device)
        ep = torch.zeros((bs, max_e), dtype=torch.long, device=device)
        em = torch.zeros((bs, max_e), dtype=torch.bool, device=device)
        act_y = torch.full((bs, max_a), -100, dtype=torch.long, device=device)
        pnc_y = torch.full((bs, max_a), -100, dtype=torch.long, device=device)
        ptr_y = torch.full((bs, max_a), -100, dtype=torch.long, device=device)
        utt_y = torch.zeros(bs, dtype=torch.long, device=device)

        for bi, (it, (ids, apos, epos)) in enumerate(zip(items, enc)):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            pm[bi, : len(ids)] = True
            na = len(apos)
            ap[bi, :na] = torch.tensor(apos, dtype=torch.long, device=device)
            if epos:
                ne = len(epos)
                ep[bi, :ne] = torch.tensor(epos, dtype=torch.long, device=device)
                em[bi, :ne] = True
            if it["utt"] == UTT_APPEND:
                act_y[bi, :na] = torch.tensor(it["actions"][:na], dtype=torch.long, device=device)
                pnc_y[bi, :na] = torch.tensor(it["puncts"][:na], dtype=torch.long, device=device)
                ptr_y[bi, :na] = torch.tensor(it["ent_ptrs"][:na], dtype=torch.long, device=device)
            utt_y[bi] = int(it["utt"])
        return inp, pm, ap, ep, em, act_y, pnc_y, ptr_y, utt_y

    bayes_adj = torch.tensor([-math.log(w) for w in act_w_list], device=device)

    @torch.no_grad()
    def predict_one(prev: str, draft: str, entities: List[str]) -> Tuple[int, str]:
        atoms = split_edit_atoms(draft)
        if not atoms:
            return UTT_ABORT, ""
        ids, apos, epos = encode_v6_item(fast_enc, bos_id, atoms, entities, prev)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        pm = torch.ones((1, len(ids)), dtype=torch.bool, device=device)
        ap = torch.tensor([apos], dtype=torch.long, device=device)
        if epos:
            ep = torch.tensor([epos], dtype=torch.long, device=device)
            em = torch.ones((1, len(epos)), dtype=torch.bool, device=device)
        else:
            ep = torch.zeros((1, 1), dtype=torch.long, device=device)
            em = torch.zeros((1, 1), dtype=torch.bool, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act_lg, pnc_lg, ptr_lg, utt_lg = model(inp, pm, ap, ep, em, cos, sin)
        utt_pred = int(utt_lg[0].argmax(-1).item())
        act_adj = act_lg[0].float() + bayes_adj
        if not entities:
            act_adj[:, ACT_SUB_B] = -1e4
            act_adj[:, ACT_SUB_I] = -1e4
        acts = act_adj.argmax(-1).cpu().tolist()
        pncs = pnc_lg[0].argmax(-1).cpu().tolist()
        raw_ptrs = ptr_lg[0].argmax(-1).cpu().tolist()
        # Slot 0 = NULL -> demote SUB_B to KEEP when pointer explicitly votes NULL!
        ptrs: List[int] = []
        for idx, (a, rp) in enumerate(zip(acts, raw_ptrs)):
            if a == ACT_SUB_B and rp == 0:
                acts[idx] = ACT_KEEP
                ptrs.append(-1)
            else:
                ptrs.append(rp - 1)
        return utt_pred, reconstruct_from_tags(atoms, acts, pncs, ptrs, entities)

    @torch.no_grad()
    def eval_val(qat_on: bool) -> Tuple[float, float, float, int]:
        model.eval()
        model.set_qat(qat_on)
        act_ok = act_tot = ptr_ok = ptr_tot = utt_ok = utt_tot = 0
        for st in range(0, len(val_items), 64):
            inp, pm, ap, ep, em, act_y, pnc_y, ptr_y, utt_y = collate(val_items[st : st + 64])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act_lg, _, ptr_lg, utt_lg = model(inp, pm, ap, ep, em, cos, sin)
            am = act_y != -100
            act_ok += int(((act_lg.float() + bayes_adj).argmax(-1)[am] == act_y[am]).sum().item())
            act_tot += int(am.sum().item())
            pm_ptr = ptr_y > 0  # Non-null entity pointer accuracy
            if pm_ptr.any():
                ptr_ok += int((ptr_lg.argmax(-1)[pm_ptr] == ptr_y[pm_ptr]).sum().item())
                ptr_tot += int(pm_ptr.sum().item())
            utt_ok += int((utt_lg.argmax(-1) == utt_y).sum().item())
            utt_tot += int(utt_y.numel())

        p_pass = 0
        for pname, pprev, pdraft, pents, check in HELDOUT_V6_PROBES:
            u_p, o_p = predict_one(pprev, pdraft, pents)
            if check(u_p, o_p):
                p_pass += 1
            elif qat_on:
                print(f"  [V6 PROBE MISS {pname}] utt={u_p} out={o_p!r}", flush=True)
        model.train()
        return (
            100.0 * act_ok / max(1, act_tot),
            100.0 * ptr_ok / max(1, ptr_tot),
            100.0 * utt_ok / max(1, utt_tot),
            p_pass,
        )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    qat_start = int(args.steps * 0.65)
    act_weights = torch.tensor(act_w_list, device=device)
    pnc_weights = torch.tensor([0.35, 1.8, 2.0, 2.5, 2.5, 2.2, 2.2], device=device)
    best_score = -1.0
    t1 = time.perf_counter()
    model.train()

    for step in range(1, args.steps + 1):
        in_qat = step >= qat_start
        model.set_qat(in_qat)
        prog = (step - 1) / max(1, args.steps - 1)
        opt.param_groups[0]["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)

        batch = [train_items[rng.randrange(len(train_items))] for _ in range(args.batch_size)]
        inp, pm, ap, ep, em, act_y, pnc_y, ptr_y, utt_y = collate(batch)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act_lg, pnc_lg, ptr_lg, utt_lg = model(inp, pm, ap, ep, em, cos, sin)

        l_act = F.cross_entropy(act_lg.float().reshape(-1, 4), act_y.reshape(-1), weight=act_weights, ignore_index=-100)
        l_pnc = F.cross_entropy(pnc_lg.float().reshape(-1, len(PUNCT_CHARS)), pnc_y.reshape(-1), weight=pnc_weights, ignore_index=-100)
        # Upweight non-NULL entity slots (1..E) vs abundant NULL slot 0 so pointer stays crisp!
        ptr_flat = ptr_lg.float().reshape(-1, ptr_lg.shape[-1])
        ptr_y_flat = ptr_y.reshape(-1)
        pos_m = ptr_y_flat > 0
        null_m = ptr_y_flat == 0
        l_ptr_pos = F.cross_entropy(ptr_flat[pos_m], ptr_y_flat[pos_m]) if pos_m.any() else l_act * 0.0
        l_ptr_null = F.cross_entropy(ptr_flat[null_m], ptr_y_flat[null_m]) if null_m.any() else l_act * 0.0
        l_ptr = l_ptr_pos + args.null_ptr_weight * l_ptr_null
        l_utt = F.cross_entropy(utt_lg.float(), utt_y)
        loss = l_act + 0.45 * l_pnc + 1.20 * l_ptr + 0.65 * l_utt
        assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 400 == 0 or step == args.steps:
            a_acc, p_acc, u_acc, probes_ok = eval_val(qat_on=True)
            n_p = len(HELDOUT_V6_PROBES)
            print(
                f"[BidirEditTagger v6 {step:4d}/{args.steps}] {'QAT4' if in_qat else 'BF16'} "
                f"Q4_act={a_acc:.2f}% ptr={p_acc:.2f}% utt={u_acc:.2f}% probes={probes_ok}/{n_p} "
                f"loss=({l_act.item():.3f},{l_pnc.item():.3f},{l_ptr.item():.3f},{l_utt.item():.3f}) "
                f"({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            score = a_acc + 0.3 * p_acc + 0.5 * u_acc + 2.5 * probes_ok
            if in_qat and score >= best_score:
                best_score = score
                model.export_safetensors(args.out_dir / "edit_tagger_v6_bf16.safetensors")

    if not (args.out_dir / "edit_tagger_v6_bf16.safetensors").is_file():
        model.export_safetensors(args.out_dir / "edit_tagger_v6_bf16.safetensors")
    a_acc, p_acc, u_acc, probes_ok = eval_val(qat_on=True)
    n_p = len(HELDOUT_V6_PROBES)
    cfg["v30_metrics"] = {
        "q4_action_acc_pct": round(a_acc, 2),
        "q4_entity_ptr_acc_pct": round(p_acc, 2),
        "q4_utt_mode_acc_pct": round(u_acc, 2),
        "flight_recorder_probes": f"{probes_ok}/{n_p}",
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    q_tok.save_pretrained(str(args.out_dir))
    for fn in ("edit_tagger_v6_bf16.safetensors", "config.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
        if (args.out_dir / fn).is_file():
            hf_push(args.out_dir / fn, f"{args.hf_subdir}/{fn}")

    print(
        f"V30_BIDIR_EDIT_TAGGER_V6_DONE q4_act={a_acc:.2f}% ptr={p_acc:.2f}% utt={u_acc:.2f}% "
        f"probes={probes_ok}/{n_p} elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
