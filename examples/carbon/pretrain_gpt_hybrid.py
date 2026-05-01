"""Pretrain GPT with Hybrid BP Loss for DNA+NL training.

Custom training script that overrides Megatron's standard CE loss with a hybrid loss:
- Standard CE for natural language tokens
- Base-pair (BP) marginal loss for DNA k-mer tokens

The token_mask is loaded from pre-computed mask .bin/.idx files that live alongside
the token data. Set MASK_DATA_BASE env var if masks are in a different directory tree.
"""

import time
_PROGRAM_START_TIME = time.time()

import os
import sys
import warnings

rank = int(os.environ.get('RANK', 0))
if rank != 0:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

from functools import partial
from typing import Dict, List, Optional, Tuple

import numpy
import torch
import torch.distributed as dist

# Add Megatron-LM to path so we can import gpt_builders and model_provider
MEGATRON_PATH = "/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/Megatron-LM-trackio"
sys.path.insert(0, MEGATRON_PATH)

from gpt_builders import gpt_builder
from megatron.core import parallel_state, tensor_parallel
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, MockGPTDataset, _get_ltor_masks_and_position_ids
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.utils import Split
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
from megatron.core.utils import (
    get_attr_wrapped_model,
    get_thd_batch_on_this_cp_rank,
    get_batch_on_this_hybrid_cp_rank,
    StragglerDetector,
)
from megatron.training import (
    get_args,
    get_timers,
    inprocess_restart,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.core.transformer.multi_token_prediction import mtp_on_this_rank, get_mtp_ranks
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.utils import (
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    get_blend_and_blend_per_split,
    is_first_or_last_pipeline_stage,
)
from model_provider import model_provider

stimer = StragglerDetector()

# ============================================================================
# Hybrid BP Loss Configuration
# ============================================================================
# All DNA vocab constants are derived from the tokenizer at runtime.
# This makes the code robust to any hybrid DNA tokenizer (SmolLM3, Qwen3, etc.)
# regardless of overlap deduplication or vocab layout differences.

# Loss weights (configurable via env vars)
BP_WEIGHT = float(os.environ.get("HYBRID_BP_WEIGHT", "1.0"))
NL_WEIGHT = float(os.environ.get("HYBRID_NL_WEIGHT", "0.15"))
# BP loss mode: "unconditional" (full-vocab softmax, original nanotron)
#               "conditional" (kmer-only softmax, cleaner optimization)
BP_LOSS_MODE = os.environ.get("HYBRID_BP_LOSS_MODE", "conditional")
EPS = 1e-9

# ============================================================================
# Load tokenizer and derive DNA vocab constants
# ============================================================================
from transformers import AutoTokenizer as _AutoTokenizer

# Tokenizer name is read from --tokenizer-model arg at runtime, but we need
# constants at import time. Use env var with fallback to default.
_TOKENIZER_NAME = os.environ.get(
    "HYBRID_BP_TOKENIZER", "hf-carbon/smollm3-hybrid-dna-tokenizer-128"
)
_tok = _AutoTokenizer.from_pretrained(_TOKENIZER_NAME, trust_remote_code=True)

K = _tok.k
DNA_START_ID = _tok.dna_start_id
DNA_SPECIAL_TOKENS = len(_tok.dna_special_tokens)
DNA_KMER_START_ID = DNA_START_ID + DNA_SPECIAL_TOKENS
DNA_KMER_END_ID = DNA_START_ID + _tok.dna_vocab_size  # exclusive
DNA_OOV_ID = _tok.dna_token_to_id.get("<oov>", DNA_START_ID + 2)

# Optional: mask metadata tag IDs from loss (env var, default off keeps original behavior)
MASK_METADATA_TAGS = os.environ.get("MASK_METADATA_TAGS", "0") == "1"
_METADATA_TAG_IDS = set(getattr(_tok, "metadata_tag_ids", [])) if MASK_METADATA_TAGS else set()

if rank == 0:
    print(f"[HybridBP] Tokenizer: {_TOKENIZER_NAME}")
    print(f"[HybridBP] BP_WEIGHT={BP_WEIGHT}, NL_WEIGHT={NL_WEIGHT}, BP_LOSS_MODE={BP_LOSS_MODE}")
    print(f"[HybridBP] K={K}, DNA_START_ID={DNA_START_ID}, "
          f"DNA_KMER_START_ID={DNA_KMER_START_ID}, DNA_KMER_END_ID={DNA_KMER_END_ID}")
    _overlaps = getattr(_tok, 'overlapping_tokens', set())
    if _overlaps:
        print(f"[HybridBP] WARNING: {len(_overlaps)} overlapping token(s): {_overlaps}")
        print(f"[HybridBP]   These get CE loss (outside kmer ID range), not BP loss.")

# ============================================================================
# Precompute kmer -> nucleotide table (from actual tokenizer mapping)
# ============================================================================
NUM_KMERS = DNA_KMER_END_ID - DNA_KMER_START_ID
_NT_TABLE = torch.zeros(NUM_KMERS, K, dtype=torch.long)

_BASE_TO_IDX = {'A': 0, 'T': 1, 'C': 2, 'G': 3}
_populated = 0
for _kmer_str, _kmer_id in _tok.dna_token_to_id.items():
    if _kmer_id >= DNA_KMER_START_ID and _kmer_id < DNA_KMER_END_ID:
        if len(_kmer_str) == K and all(_b in _BASE_TO_IDX for _b in _kmer_str):
            _idx = _kmer_id - DNA_KMER_START_ID
            for _pos, _base in enumerate(_kmer_str):
                _NT_TABLE[_idx, _pos] = _BASE_TO_IDX[_base]
            _populated += 1

if rank == 0:
    print(f"[HybridBP] NT_TABLE: {_populated} k-mers populated out of {NUM_KMERS} slots")
del _tok, _AutoTokenizer, _BASE_TO_IDX, _populated

# Will be moved to device on first use
_NT_TABLE_DEVICE = None
_NT_TABLE_DEVICE_ID = None


def _get_nt_table(device):
    global _NT_TABLE_DEVICE, _NT_TABLE_DEVICE_ID
    dev_id = (device.type, device.index)
    if _NT_TABLE_DEVICE is None or _NT_TABLE_DEVICE_ID != dev_id:
        _NT_TABLE_DEVICE = _NT_TABLE.to(device)
        _NT_TABLE_DEVICE_ID = dev_id
    return _NT_TABLE_DEVICE


# ============================================================================
# Mask data path resolution
# ============================================================================
# Masks live alongside tokens with _tokens -> _mask suffix replacement.
# If masks are in a different tree (e.g. /fsx/kashif/... instead of /fsx/loubna/...),
# set MASK_DATA_BASE to the mask root dir (replaces MEG_DATA prefix).

_MASK_DATA_BASE = os.environ.get("MASK_DATA_BASE", None)
_TOKEN_DATA_BASE = os.environ.get("TOKEN_DATA_BASE", None)


def _token_path_to_mask_path(token_path_prefix: str) -> str:
    """Convert a token data path prefix to the corresponding mask path prefix.

    E.g. /fsx/loubna/.../gener_metadata_100k_fungi_qwen3h_00000_tokens
      -> /fsx/kashif/.../gener_metadata_100k_fungi_qwen3h_00000_mask
    """
    # Replace _tokens suffix with _mask
    if token_path_prefix.endswith('_tokens'):
        mask_path = token_path_prefix[:-7] + '_mask'
    else:
        mask_path = token_path_prefix + '_mask'

    # If masks are in a different directory tree, swap the base
    if _MASK_DATA_BASE and _TOKEN_DATA_BASE:
        mask_path = mask_path.replace(_TOKEN_DATA_BASE, _MASK_DATA_BASE, 1)

    return mask_path


# ============================================================================
# HybridGPTDataset — GPTDataset with pre-computed token_mask
# ============================================================================

class HybridGPTDataset(GPTDataset):
    """GPTDataset that also loads pre-computed token_mask from parallel mask files.

    The mask .bin/.idx files must have the exact same document/sequence structure
    as the token files (same num_seqs, same sequence lengths, same doc indices).
    """

    def __init__(
        self,
        indexed_dataset: IndexedDataset,
        dataset_path: Optional[str],
        indexed_indices: numpy.ndarray,
        num_samples: Optional[int],
        index_split: Split,
        config: GPTDatasetConfig,
    ) -> None:
        # Load the parallel mask indexed dataset before calling super().__init__
        # because super().__init__ calls _build_document_sample_shuffle_indices
        mask_path = _token_path_to_mask_path(dataset_path) if dataset_path else None
        if mask_path and os.path.exists(mask_path + '.bin'):
            self.mask_dataset = IndexedDataset(
                mask_path,
                multimodal=False,
                mmap=config.mmap_bin_files,
            )
            if rank == 0:
                print(f"[HybridGPTDataset] Loaded mask dataset: {mask_path}")
        else:
            self.mask_dataset = None
            if rank == 0:
                print(f"[HybridGPTDataset] WARNING: No mask file at {mask_path}, "
                      f"will derive token_mask at runtime")

        super().__init__(
            indexed_dataset, dataset_path, indexed_indices, num_samples, index_split, config
        )

    def _query_document_sample_shuffle_indices_with_mask(
        self, idx: int
    ) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Get text (token ids), document ids, AND mask values for a given index.

        Uses the exact same document/offset/length as the token query to ensure alignment.
        """
        if self.shuffle_index is None:
            self.shuffle_index = numpy.load(
                self.path_to_shuffle_index, allow_pickle=True, mmap_mode='r'
            )
            self.sample_index = numpy.load(
                self.path_to_sample_index, allow_pickle=True, mmap_mode='r'
            )
            self.document_index = numpy.load(
                self.path_to_document_index, allow_pickle=True, mmap_mode='r'
            )

        idx = self.shuffle_index[idx]

        doc_index_beg, doc_index_beg_offset = self.sample_index[idx]
        doc_index_end, doc_index_end_offset = self.sample_index[idx + 1]

        document_ids = []
        sample_parts = []
        mask_parts = []

        if doc_index_beg == doc_index_end:
            document_ids.append(self.document_index[doc_index_beg])
            doc_id = self.document_index[doc_index_beg]
            offset = int(doc_index_beg_offset)
            length = doc_index_end_offset - doc_index_beg_offset + self.config.add_extra_token_to_sequence

            sample_parts.append(self.dataset.get(doc_id, offset=offset, length=length))
            if self.mask_dataset is not None:
                mask_parts.append(self.mask_dataset.get(doc_id, offset=offset, length=length))
        else:
            for i in range(doc_index_beg, doc_index_end + 1):
                document_ids.append(self.document_index[i])
                doc_id = self.document_index[i]
                offset = 0 if i > doc_index_beg else doc_index_beg_offset
                length = (
                    None if i < doc_index_end
                    else doc_index_end_offset + self.config.add_extra_token_to_sequence
                )
                sample_parts.append(self.dataset.get(doc_id, offset=int(offset), length=length))
                if self.mask_dataset is not None:
                    mask_parts.append(self.mask_dataset.get(doc_id, offset=int(offset), length=length))

        total_length = sum(map(len, sample_parts))

        # Pad if necessary
        seq_plus = self.config.sequence_length + self.config.add_extra_token_to_sequence
        if total_length < seq_plus:
            pad_len = seq_plus - total_length
            sample_parts.append([self._pad_token_id] * pad_len)
            if self.mask_dataset is not None:
                mask_parts.append([-2] * pad_len)  # -2 = padding mask

        text = numpy.concatenate(sample_parts, dtype=numpy.int64)
        doc_ids = numpy.array(document_ids, dtype=numpy.int64)

        if self.mask_dataset is not None:
            mask = numpy.concatenate(mask_parts, dtype=numpy.int16)
        else:
            mask = None

        return text, doc_ids, mask

    def __getitem__(self, idx: Optional[int]) -> Dict[str, torch.Tensor]:
        """Override to include token_mask in the returned batch."""
        if idx is None:
            text, _, mask = self._query_document_sample_shuffle_indices_with_mask(0)
        else:
            text, _, mask = self._query_document_sample_shuffle_indices_with_mask(idx)

        text = torch.from_numpy(text).long()
        if self.config.add_extra_token_to_sequence:
            tokens = text[:-1].contiguous()
            labels = text[1:].contiguous()
        else:
            tokens = text
            labels = torch.roll(text, shifts=-1, dims=0)
            labels[-1] = self._pad_token_id

        if (
            not self.masks_and_position_ids_are_cacheable
            or not self.masks_and_position_ids_are_cached
        ):
            attention_mask, loss_mask, position_ids = _get_ltor_masks_and_position_ids(
                tokens,
                self.config.tokenizer.eod,
                self.config.reset_position_ids,
                self.config.reset_attention_mask,
                self.config.eod_mask_loss,
                self.config.create_attention_mask,
            )
            if self.masks_and_position_ids_are_cacheable:
                self.cached_attention_mask = attention_mask
                self.cached_loss_mask = loss_mask
                self.cached_position_ids = position_ids
                self.masks_and_position_ids_are_cached = True
        else:
            attention_mask = self.cached_attention_mask
            loss_mask = self.cached_loss_mask.clone()
            position_ids = self.cached_position_ids

        loss_mask[labels == self._pad_token_id] = 0.0
        tokens[tokens == self._pad_token_id] = 0
        labels[labels == self._pad_token_id] = 0

        if idx is None:
            loss_mask = torch.zeros_like(loss_mask)

        # Build token_mask: use pre-computed if available, else derive from labels
        if mask is not None:
            mask = torch.from_numpy(mask.astype(numpy.int64)).long()
            # mask aligns with text, labels align with text[1:], so shift mask too
            if self.config.add_extra_token_to_sequence:
                token_mask = mask[1:].contiguous()
            else:
                token_mask = torch.roll(mask, shifts=-1, dims=0)
                token_mask[-1] = -2  # padding
        else:
            token_mask = _derive_token_mask(labels)

        result = {
            "tokens": tokens,
            "labels": labels,
            "loss_mask": loss_mask,
            "position_ids": position_ids,
            "token_mask": token_mask,
        }
        if self.config.create_attention_mask:
            result["attention_mask"] = attention_mask
        return result


def _derive_token_mask(labels):
    """Fallback: derive token_mask from label token IDs when no pre-computed mask."""
    token_mask = torch.full_like(labels, -1)  # default: NL
    is_dna_special = (labels >= DNA_START_ID) & (labels < DNA_KMER_START_ID)
    token_mask[is_dna_special] = 0
    is_kmer = (labels >= DNA_KMER_START_ID) & (labels < DNA_KMER_END_ID)
    token_mask[is_kmer] = K
    if _METADATA_TAG_IDS:
        for meta_id in _METADATA_TAG_IDS:
            token_mask[labels == meta_id] = 0
    return token_mask


# ============================================================================
# TP-aware BP marginal loss
# ============================================================================

from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region


def _all_reduce_sum(tensor, group):
    """TP-safe all_reduce SUM without gradient doubling.
    Uses Megatron's _ReduceFromModelParallelRegion: all_reduce in forward, identity in backward."""
    return reduce_from_tensor_model_parallel_region(tensor, group)


def bp_nll_sum_and_count(logits_dna, label_ids_dna, valid_len):
    """Compute BP marginal NLL over DNA positions (TP-aware).

    Supports two modes (controlled by BP_LOSS_MODE env var):
    - "unconditional": softmax over full vocab (original nanotron formulation)
    - "conditional": softmax over kmer tokens only, P(base|DNA)

    Args:
        logits_dna: [N, V_local] TP-sharded logits for DNA positions
        label_ids_dna: [N] target k-mer IDs (global vocab IDs)
        valid_len: [N] in [1..K], number of valid bases per k-mer

    Returns:
        total_sum: scalar, sum of per-base NLL
        total_count: scalar, total supervised bases
    """
    device = logits_dna.device
    N, V_local = logits_dna.shape
    nt_table = _get_nt_table(device)
    tp_group = parallel_state.get_tensor_model_parallel_group()
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()

    # Compute vocab_start for this TP rank
    vocab_start = tp_rank * V_local
    vocab_end = vocab_start + V_local

    # Determine if this TP rank has kmer logits
    kmer_local_start = max(0, DNA_KMER_START_ID - vocab_start)
    kmer_local_end = max(0, min(V_local, DNA_KMER_END_ID - vocab_start))
    has_local_kmers = kmer_local_end > kmer_local_start

    logits_f = logits_dna.float()

    # Conditional softmax over kmer tokens only (or full vocab for unconditional).
    # Uses in-place -inf masking on logits_f (already a .float() copy, no extra alloc).
    # Uniform code path for all TP ranks — no branching on has_local_kmers.
    kmer_mask = torch.zeros(V_local, dtype=torch.bool, device=device)
    if has_local_kmers:
        kmer_mask[kmer_local_start:kmer_local_end] = True

    if BP_LOSS_MODE == "conditional":
        logits_f[:, ~kmer_mask] = float('-inf')

    local_max = logits_f.max(dim=-1).values  # [N]
    # MAX reduce for numerical stability — detach from autograd (no gradient needed)
    global_max = local_max.clone().detach()
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=tp_group)

    exp_logits = torch.exp(logits_f - global_max.unsqueeze(-1))  # [N, V_local]
    local_sumexp = exp_logits.sum(dim=-1)  # [N]
    global_sumexp = _all_reduce_sum(local_sumexp, tp_group)
    log_denom = torch.log(global_sumexp.clamp_min(EPS))  # [N]

    if has_local_kmers:
        exp_kmer = exp_logits[:, kmer_local_start:kmer_local_end]  # [N, num_local_kmers]
    else:
        exp_kmer = None

    del exp_logits

    # Global kmer indices for this TP rank's slice
    if has_local_kmers:
        global_kmer_offset_start = max(DNA_KMER_START_ID, vocab_start) - DNA_KMER_START_ID
        global_kmer_offset_end = min(DNA_KMER_END_ID, vocab_end) - DNA_KMER_START_ID
        local_nt = nt_table[global_kmer_offset_start:global_kmer_offset_end]  # [num_local_kmers, K]
    else:
        local_nt = None

    kmer_idx = (label_ids_dna - DNA_KMER_START_ID).clamp(min=0, max=NUM_KMERS - 1)  # [N]

    total_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
    total_count = torch.tensor(0, device=device, dtype=torch.long)

    for pos in range(K):
        pos_mask = (valid_len > pos)
        if not pos_mask.any():
            continue

        marg = torch.zeros((N, 4), device=device, dtype=torch.float32)
        if has_local_kmers:
            nt_at_pos = local_nt[:, pos]  # [num_local_kmers] in {0,1,2,3}
            marg.scatter_add_(
                dim=1,
                index=nt_at_pos.unsqueeze(0).expand(N, -1),
                src=exp_kmer,
            )
        marg = _all_reduce_sum(marg, tp_group)
        marg = marg.clamp_min(EPS)
        log_marg = torch.log(marg) - log_denom.unsqueeze(-1)  # [N, 4]

        target_nt = nt_table[kmer_idx, pos]  # [N] in {0,1,2,3}
        nll = -log_marg.gather(dim=1, index=target_nt.unsqueeze(1)).squeeze(1)  # [N]
        m = pos_mask.float()
        total_sum = total_sum + (nll * m).sum()
        total_count = total_count + pos_mask.sum()

    return total_sum, total_count


# ============================================================================
# Hybrid loss function (replaces Megatron's loss_func)
# ============================================================================

SPIKY_LOSS_FACTOR = 10


def hybrid_loss_func(
    loss_mask: torch.Tensor,
    labels: torch.Tensor,
    token_mask: torch.Tensor,
    output_tensor: torch.Tensor,
    model: Optional[GPTModel] = None,
):
    """Hybrid BP + CE loss function.

    Args:
        loss_mask: [B, S] from Megatron (1 for supervised, 0 for padding)
        labels: [B, S] target token IDs
        token_mask: [B, S] derived from labels (-1=NL, 0=DNA special, K=DNA kmer)
        output_tensor: [B, S, V_local] TP-sharded logits (labels=None in forward)
        model: optional model reference
    """
    args = get_args()
    device = output_tensor.device

    # output_tensor is [B, S, V_local] from model with labels=None
    logits = output_tensor
    B, S, V_local = logits.shape

    # Ensure correct dtypes (Megatron data may be int32)
    labels = labels.long()
    lm = loss_mask.view(B, S).bool()
    tm = token_mask.long()

    nl_pos = lm & (tm == -1)  # NL positions
    dna_pos = lm & (tm >= 1) & (tm <= K)  # DNA k-mer positions

    # 1) NL: vocab-parallel cross entropy (full vocab, masked to NL positions only)
    #    NOTE: Always call unconditionally to avoid TP collective mismatch.
    #    DNA positions are zeroed out by nl_pos mask.
    nl_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
    nl_count = torch.tensor(0, device=device, dtype=torch.long)

    logits_sb = logits.transpose(0, 1).contiguous()  # [S, B, V_local]
    labels_sb = labels.transpose(0, 1).contiguous()  # [S, B]
    ce_per_token = tensor_parallel.vocab_parallel_cross_entropy(logits_sb, labels_sb)  # [S, B]
    ce_per_token = ce_per_token.transpose(0, 1).contiguous()  # [B, S]
    nl_sum = (ce_per_token.float() * nl_pos.float()).sum()
    nl_count = nl_pos.sum()

    # 2) DNA: BP marginal loss (conditional softmax over kmers only)
    bp_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
    bp_count = torch.tensor(0, device=device, dtype=torch.long)

    if dna_pos.any():
        logits_dna = logits[dna_pos]  # [N_dna, V_local]
        labels_dna = labels[dna_pos]  # [N_dna]
        valid_len = tm[dna_pos]  # [N_dna] in [1..K]
        bp_sum, bp_count = bp_nll_sum_and_count(logits_dna, labels_dna, valid_len)

    # 3) Combine — average each component separately, then weight (matches nanotron)
    nl_avg = nl_sum / nl_count.clamp(min=1) if nl_count > 0 else torch.tensor(0.0, device=device)
    bp_avg = bp_sum / bp_count.clamp(min=1) if bp_count > 0 else torch.tensor(0.0, device=device)
    loss = NL_WEIGHT * nl_avg + BP_WEIGHT * bp_avg
    # Megatron divides loss by num_tokens; set to 1 since we already averaged
    num_tokens = torch.tensor(1, device=device, dtype=torch.int)

    # Reporting: Megatron expects [sum, count] pairs and computes sum/count for display.
    report = {}
    report['lm loss'] = torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])
    report['nl ce loss'] = torch.cat([
        nl_sum.detach().view(1),
        torch.clamp(nl_count, min=1).view(1),
    ])
    report['bp loss'] = torch.cat([
        bp_sum.detach().view(1),
        torch.clamp(bp_count, min=1).view(1),
    ])

    # Validate loss
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,
            fatal=True,
        )
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss,
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,
            fatal=False,
        )

    return loss, num_tokens, report


# ============================================================================
# Forward step (overrides Megatron's to return logits + token_mask)
# ============================================================================

_last_token_mask = None  # global buffer for token_mask from TP rank 0 data peek


class _TokenMaskCapture:
    """Wraps a data iterator to capture token_mask from each batch.

    get_batch_on_this_tp_rank only extracts known keys (tokens, labels, etc.)
    and drops unknown ones. This wrapper intercepts __next__ to save token_mask
    before Megatron processes the batch.
    """

    def __init__(self, iterator):
        self._iterator = iterator

    def __next__(self):
        global _last_token_mask
        data = next(self._iterator)
        _last_token_mask = data.get("token_mask", None)
        return data

    def __iter__(self):
        return self


def get_batch(data_iterator, vp_stage: Optional[int] = None):
    """Generate a batch, including token_mask from pre-computed mask data.

    token_mask is handled separately from Megatron's standard batch processing
    since get_batch_on_this_tp_rank doesn't know about it. We capture it via
    _TokenMaskCapture and broadcast it across TP ranks ourselves.
    """
    global _last_token_mask
    args = get_args()
    config = core_transformer_config_from_args(args)
    if not is_first_or_last_pipeline_stage(vp_stage) and (
        not mtp_on_this_rank(config, ignore_virtual=False, vp_stage=vp_stage)
    ):
        return None, None, None, None, None, None, None

    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_group = parallel_state.get_tensor_model_parallel_group()
    tp_src = parallel_state.get_tensor_model_parallel_src_rank()

    # Wrap iterator to capture token_mask on TP rank 0
    _last_token_mask = None
    if tp_rank == 0 and data_iterator is not None:
        wrapped_iterator = _TokenMaskCapture(data_iterator)
    else:
        wrapped_iterator = data_iterator

    batch = get_batch_on_this_tp_rank(
        wrapped_iterator,
        mtp_on_this_rank=mtp_on_this_rank(config, ignore_virtual=False, vp_stage=vp_stage),
    )

    # Broadcast token_mask across TP ranks
    if tp_rank == 0 and _last_token_mask is not None:
        token_mask = _last_token_mask.cuda(non_blocking=True)
        dist.broadcast(token_mask, src=tp_src, group=tp_group)
    elif tp_rank == 0:
        # No pre-computed mask available — will derive from labels in forward_step
        token_mask = None
    else:
        # Non-TP-rank-0: allocate and receive
        token_mask = torch.empty(
            (args.micro_batch_size, args.seq_length),
            dtype=torch.int64,
            device=torch.cuda.current_device(),
        )
        dist.broadcast(token_mask, src=tp_src, group=tp_group)

    cu_seqlens = batch.pop('cu_seqlens', None)
    cu_seqlens_padded = batch.pop('cu_seqlens_padded', None)
    max_seqlen = batch.pop('max_seqlen', None)
    local_cp_size = batch.pop('local_cp_size', None)
    if local_cp_size is not None:
        local_cp_size = int(local_cp_size.item())

    if cu_seqlens is None and local_cp_size is None:
        batch = get_batch_on_this_cp_rank(batch)
        packed_seq_params = None
    elif local_cp_size is None:
        assert max_seqlen.dim() == 1
        batch, packed_seq_params = get_thd_batch_on_this_cp_rank(
            batch, cu_seqlens, cu_seqlens_padded, max_seqlen
        )
    else:
        batch, packed_seq_params = get_batch_on_this_hybrid_cp_rank(batch, local_cp_size)

    # Unpack: tokens, labels, loss_mask, [attention_mask], position_ids
    batch_values = list(batch.values())
    return (*batch_values, token_mask, packed_seq_params)


def forward_step(data_iterator, model: GPTModel, return_schedule_plan: bool = False):
    """Forward training step with hybrid loss.

    Key difference from Megatron's forward_step:
    - Passes labels=None to model to get TP-sharded logits instead of per-token CE
    - Uses pre-computed token_mask from the batch (loaded from mask .bin/.idx files)
    - Passes labels and token_mask to hybrid_loss_func via partial
    """
    args = get_args()
    timers = get_timers()

    timers('batch-generator', log_level=2).start()
    global stimer
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        batch_values = get_batch(data_iterator, vp_stage)
        # get_batch returns: tokens, labels, loss_mask, attention_mask, position_ids,
        #                    token_mask, packed_seq_params
        tokens, labels, loss_mask, attention_mask, position_ids, token_mask, packed_seq_params = batch_values
    timers('batch-generator').stop()

    # Fallback: derive token_mask from labels if not provided by dataset
    if token_mask is None and labels is not None:
        token_mask = _derive_token_mask(labels)

    with stimer:
        # Pass labels=None to get logits [B, S, V_local] instead of per-token losses
        output_tensor = model(
            tokens,
            position_ids,
            attention_mask,
            labels=None,  # <-- key difference: get logits back
            loss_mask=loss_mask,
            packed_seq_params=packed_seq_params,
        )

    return output_tensor, partial(
        hybrid_loss_func, loss_mask, labels, token_mask, model=model
    )


# ============================================================================
# Dataset provider (same as Megatron's)
# ============================================================================

def is_dataset_built_on_rank(vp_stage=None):
    args = get_args()
    config = core_transformer_config_from_args(args)
    return (
        is_first_or_last_pipeline_stage(vp_stage)
        or mtp_on_this_rank(config, ignore_virtual=False, vp_stage=vp_stage)
    ) and parallel_state.get_tensor_model_parallel_rank() == 0


def core_gpt_dataset_config_from_args(args):
    tokenizer = build_tokenizer(args)
    blend, blend_per_split = get_blend_and_blend_per_split(args)

    sequences_per_dataset = None
    if args.per_dataset_sequences_path is not None:
        import json
        with open(args.per_dataset_sequences_path, "r") as f:
            sequences_per_dataset = json.load(f)

    return GPTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=blend,
        blend_per_split=blend_per_split,
        split=args.split,
        multiple_validation_sets=args.multiple_validation_sets,
        full_validation=args.full_validation,
        num_dataset_builder_threads=args.num_dataset_builder_threads,
        path_to_cache=args.data_cache_path,
        mmap_bin_files=args.mmap_bin_files,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        create_attention_mask=args.create_attention_mask_in_dataloader,
        object_storage_cache_path=args.object_storage_cache_path,
        mid_level_dataset_surplus=args.mid_level_dataset_surplus,
        allow_ambiguous_pad_tokens=args.allow_ambiguous_pad_tokens,
        fast_cache_load=args.dataloader_fast_cache_load,
        sequences_per_dataset=sequences_per_dataset,
        defer_npy_index_mmap=args.dataloader_defer_npy_index_mmap,
        context_parallel_size=args.context_parallel_size,
        data_parallel_size=args.data_parallel_size,
        sequence_parallel_size=args.tensor_model_parallel_size * args.sequence_parallel,
        hybrid_context_parallel=args.hybrid_context_parallel,
    )


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train test and validation datasets using HybridGPTDataset."""
    args = get_args()
    config = core_gpt_dataset_config_from_args(args)

    if args.mock_data:
        dataset_type = MockGPTDataset
    else:
        dataset_type = HybridGPTDataset

    print_rank_0("> building train, validation, and test datasets for GPT (hybrid loss) ...")

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type,
        train_val_test_num_samples,
        partial(is_dataset_built_on_rank, vp_stage=vp_stage),
        config,
    ).build()

    print_rank_0("> finished creating GPT datasets ...")
    return train_ds, valid_ds, test_ds


# ============================================================================
# Embedding ranks (same as Megatron's)
# ============================================================================

def get_embedding_ranks(pp_ranks: List[int]):
    embedding_ranks = [pp_ranks[0]]
    if len(pp_ranks) > 1:
        args = get_args()
        if not args.untie_embeddings_and_output_weights:
            embedding_ranks.append(pp_ranks[-1])
        config = core_transformer_config_from_args(args)
        mtp_ranks = get_mtp_ranks(pp_ranks, config)
        embedding_ranks.extend(mtp_ranks)
    embedding_ranks = list(set(embedding_ranks))
    embedding_ranks = sorted(embedding_ranks)
    return embedding_ranks


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    _MAIN_ENTRY_TIME = time.time()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    train_valid_test_datasets_provider.is_distributed = True

    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    pretrain(
        train_valid_test_datasets_provider,
        partial(model_provider, gpt_builder),
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
        store=store,
        get_embedding_ranks=get_embedding_ranks,
    )
