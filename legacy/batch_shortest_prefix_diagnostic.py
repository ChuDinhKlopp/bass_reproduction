"""Historical shortest-prefix BATCH decoder used only as a diagnostic control.

This module is not part of the PAD/SPLIT implementation submitted for BASS.
It preserves the earlier batch-wide minimum-acceptance reference so old
comparison experiments remain reproducible.
"""

import copy
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional

import torch
from transformers.cache_utils import Cache, StaticCache
from transformers.generation.candidate_generator import (
    AssistedCandidateGenerator,
    MTPCandidateGenerator,
    _prepare_attention_mask,
    _prepare_position_ids,
    _prepare_token_type_ids,
)
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.generation.utils import ALL_CACHE_NAMES, _split_model_outputs
from transformers.utils import ModelOutput

# Optional trace-only observer for the historical shortest-prefix control.
BATCH_ASSISTED_DECODING_TRACE = None
BATCH_PROFILE_RANGES = False

@dataclass
class GenerateEncoderDecoderOutput(ModelOutput):
    """
    Outputs of encoder-decoder generation models, when using non-beam methods.

    Args:
        sequences (`torch.LongTensor` of shape `(batch_size*num_return_sequences, sequence_length)`):
            The generated sequences. The second dimension (sequence_length) is either equal to `max_length` or shorter
            if all batches finished early due to the `eos_token_id`.
        scores (`tuple(torch.Tensor)` *optional*, returned when `output_scores=True`):
            Processed prediction scores of the language modeling head (scores for each vocabulary token before SoftMax)
            at each generation step. Tuple of `torch.Tensor` with up to `max_new_tokens` elements (one element for
            each generated token), with each tensor of shape `(batch_size, config.vocab_size)`.
        logits (`tuple(torch.Tensor)` *optional*, returned when `output_logits=True`):
            Unprocessed prediction scores of the language modeling head (scores for each vocabulary token before SoftMax)
            at each generation step. Tuple of `torch.Tensor` with up to `max_new_tokens` elements (one element for
            each generated token), with each tensor of shape `(batch_size, config.vocab_size)`.
        encoder_attentions (`tuple(torch.Tensor)`, *optional*, returned when `output_attentions=True`):
            Tuple of `torch.Tensor` (one for each layer of the decoder) of shape `(batch_size, num_heads,
            sequence_length, sequence_length)`.
        encoder_hidden_states (`tuple(torch.Tensor)`, *optional*, returned when `output_hidden_states=True`):
            Tuple of `torch.Tensor` (one for the output of the embeddings + one for the output of each layer) of
            shape `(batch_size, sequence_length, hidden_size)`.
        decoder_attentions (`tuple(tuple(torch.Tensor))`, *optional*, returned when `output_attentions=True`):
            Tuple (one element for each generated token) of tuples (one element for each layer of the decoder) of
            `torch.Tensor` of shape `(batch_size, num_heads, generated_length, sequence_length)`.
        cross_attentions (`tuple(tuple(torch.Tensor))`, *optional*, returned when `output_attentions=True`):
            Tuple (one element for each generated token) of tuples (one element for each layer of the decoder) of
            `torch.Tensor` of shape `(batch_size, num_heads, generated_length, sequence_length)`.
        decoder_hidden_states (`tuple(tuple(torch.Tensor))`, *optional*, returned when `output_hidden_states=True`):
            Tuple (one element for each generated token) of tuples (one element for each layer of the decoder) of
            `torch.Tensor` of shape `(batch_size, generated_length, hidden_size)`.
        past_key_values (`Cache`, *optional*, returned when `use_cache=True`):
            Returns the model cache, used to speed up decoding. Different models have a different cache format, check
            the model's documentation. Usually, a [`~cache_utils.Cache`] instance.
    """

    sequences: torch.LongTensor
    scores: tuple[torch.Tensor] | None = None
    logits: tuple[torch.Tensor] | None = None
    encoder_attentions: tuple[torch.Tensor] | None = None
    encoder_hidden_states: tuple[torch.Tensor] | None = None
    decoder_attentions: tuple[tuple[torch.Tensor]] | None = None
    cross_attentions: tuple[tuple[torch.Tensor]] | None = None
    decoder_hidden_states: tuple[tuple[torch.Tensor]] | None = None
    past_key_values: Cache | None = None


@dataclass
class GenerateDecoderOnlyOutput(ModelOutput):
    """
    Outputs of decoder-only generation models, when using non-beam methods.

    Args:
        sequences (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The generated sequences. The second dimension (sequence_length) is either equal to `max_length` or shorter
            if all batches finished early due to the `eos_token_id`.
        scores (`tuple(torch.Tensor)` *optional*, returned when `output_scores=True`):
            Processed prediction scores of the language modeling head (scores for each vocabulary token before SoftMax)
            at each generation step. Tuple of `torch.Tensor` with up to `max_new_tokens` elements (one element for
            each generated token), with each tensor of shape `(batch_size, config.vocab_size)`.
        logits (`tuple(torch.Tensor)` *optional*, returned when `output_logits=True`):
            Unprocessed prediction scores of the language modeling head (scores for each vocabulary token before SoftMax)
            at each generation step. Tuple of `torch.Tensor` with up to `max_new_tokens` elements (one element for
            each generated token), with each tensor of shape `(batch_size, config.vocab_size)`.
        attentions (`tuple(tuple(torch.Tensor))`, *optional*, returned when `output_attentions=True`):
            Tuple (one element for each generated token) of tuples (one element for each layer of the decoder) of
            `torch.Tensor` of shape `(batch_size, num_heads, generated_length, sequence_length)`.
        hidden_states (`tuple(tuple(torch.Tensor))`, *optional*, returned when `output_hidden_states=True`):
            Tuple (one element for each generated token) of tuples (one element for each layer of the decoder) of
            `torch.Tensor` of shape `(batch_size, generated_length, hidden_size)`.
        past_key_values (`Cache`, *optional*, returned when `use_cache=True`):
            Returns the model cache, used to speed up decoding. Different models have a different cache format, check
            the model's documentation. Usually, a [`~cache_utils.Cache`] instance.
    """

    sequences: torch.LongTensor
    scores: tuple[torch.Tensor] | None = None
    logits: tuple[torch.Tensor] | None = None
    attentions: tuple[tuple[torch.Tensor]] | None = None
    hidden_states: tuple[tuple[torch.Tensor]] | None = None
    past_key_values: Cache | None = None


# Typing shortcuts
GenerateNonBeamOutput = GenerateDecoderOnlyOutput | GenerateEncoderDecoderOutput

def _speculative_sampling(
    candidate_input_ids,
    candidate_logits,
    candidate_length,
    new_logits,
    assistant_ensemble_weight: float | None = None,
):
    """
    Applies sampling as in the speculative decoding paper (https://huggingface.co/papers/2211.17192, algorithm 1). Returns
    the selected tokens, as well as the number of candidate matches.

    When `assistant_ensemble_weight` is set to a value in (0, 1), applies static ensemble verification from
    DIVERSE (https://arxiv.org/abs/2604.07622), which relaxes the verification distribution to
    v(x) = w * p(x) + (1 - w) * q(x), increasing acceptance rate at the cost of controlled distributional bias.

    NOTE: Unless otherwise stated, the variable names match those in the paper.
    """
    new_candidate_input_ids = candidate_input_ids[:, -candidate_length:]
    # Gets the probabilities from the logits. q_i and p_i denote the assistant and model probabilities of the tokens
    # selected by the assistant, respectively.
    q = candidate_logits.softmax(dim=-1)
    q_i = q[:, torch.arange(candidate_length), new_candidate_input_ids].squeeze(0, 1)
    p = new_logits.softmax(dim=-1)
    p_i = p[:, torch.arange(candidate_length), new_candidate_input_ids].squeeze(0, 1)

    # Compute acceptance ratio. With ensemble weight w < 1, use v(x)/q(x) = 1 - w + w*(p(x)/q(x))
    if assistant_ensemble_weight is not None:
        probability_ratio = 1.0 - assistant_ensemble_weight + assistant_ensemble_weight * (p_i / q_i)
    else:
        probability_ratio = p_i / q_i

    # When probability_ratio > 1 (i.e. q_i(x) < p_i(x), or "assistant probability of the candidate token is smaller
    # than the model probability for the same token"), keep the token. Otherwise reject with p = 1 - probability_ratio
    # (= keep with p = probability_ratio). Keep all the tokens until the first rejection
    r_i = torch.rand_like(probability_ratio)
    is_accepted = r_i <= probability_ratio
    n_matches = ((~is_accepted).cumsum(dim=-1) < 1).sum()  # this is `n` in algorithm 1

    # Next token selection: if there is a rejection, adjust the distribution from the main model before sampling.
    gamma = candidate_logits.shape[1]
    p_n_plus_1 = p[:, n_matches, :]
    if n_matches < gamma:
        q_n_plus_1 = q[:, n_matches, :]
        # Note: with ensemble weight w < 1, the fallback [v-q]+ = w*[p-q]+ normalizes to the same
        # distribution as [p-q]+, so we compute the standard fallback directly for numerical stability.
        p_prime = torch.clamp((p_n_plus_1 - q_n_plus_1), min=0)
        p_prime_sum = p_prime.sum()
        if assistant_ensemble_weight is not None and p_prime_sum <= torch.finfo(p_prime.dtype).tiny:
            # Ensemble-only fallback: when `p ≈ q` the residual is numerically zero, so we fall
            # back to the target distribution. Standard (lossless) SD keeps its original behavior.
            p_prime = p_n_plus_1
        else:
            p_prime.div_(p_prime_sum)
    else:
        p_prime = p_n_plus_1
    t = torch.multinomial(p_prime, num_samples=1).squeeze(1)[None, :]

    # The selected tokens include the matches (if any) plus the next sampled tokens
    if n_matches > 0:
        valid_tokens = torch.cat((new_candidate_input_ids[:, :n_matches], t), dim=-1)
    else:
        valid_tokens = t

    return valid_tokens, n_matches


def _batch_speculative_decoding(
        self: "GenerativePreTrainedModel",
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        synced_gpus: bool = False,
        streamer: Optional["BaseStreamer"] = None,
        inputs_tensor: torch.Tensor | None = None,
        assistant_model: Optional["PreTrainedModel"] = None,
        assistant_tokenizer: Optional["PreTrainedTokenizerBase"] = None,
        tokenizer: Optional["PreTrainedTokenizerBase"] = None,
        **model_kwargs,
) -> GenerateNonBeamOutput | torch.LongTensor:

    # The cache must be dynamic for assisted generation, and the check must happen AFTER preparing cache
    if not model_kwargs["use_cache"]:
        raise ValueError("assisted generate requires `use_cache=True`")
    if (
        generation_config.cache_implementation in ["static", "hybrid", "sliding_window"]
        or type(model_kwargs.get("past_key_values")) is StaticCache
    ):
        raise ValueError("assisted generate is not supported with Static cache classes`")

    # Same tensor the stopping criteria are built from
    eos_token_id = getattr(generation_config, "_eos_token_tensor", None)

    # Make sure we can record past on the cache
    cache = model_kwargs.get("past_key_values")
    if cache is None:
        raise RuntimeError("assisted decoding requires a cache")
    cache.activate_past_recording()

    # Get the candidate generator, given the parameterization
    candidate_generator = self._get_candidate_generator(
        generation_config=generation_config,
        input_ids=input_ids,
        inputs_tensor=inputs_tensor,
        assistant_model=assistant_model,
        logits_processor=logits_processor,
        target_tokenizer=tokenizer,
        assistant_tokenizer=assistant_tokenizer,
        model_kwargs=model_kwargs,
    )
    # init values
    do_sample = generation_config.do_sample
    output_attentions = generation_config.output_attentions
    output_hidden_states = generation_config.output_hidden_states
    output_scores = generation_config.output_scores
    output_logits = generation_config.output_logits
    return_dict_in_generate = generation_config.return_dict_in_generate

    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    # TODO: handle batch speculative decoding here, currently accept single sequence only
    batch_size, cur_len = input_ids.shape[:2]
    # if batch_size > 1:
    #     raise ValueError("assisted generate is only supported for batch_size = 1")
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)

    this_peer_finished = False
    is_first_iteration = True  # to preserve the same API in the output as other generation methods
    outputs = None
    n_matches = 0
    # TODO: the parts we need to modify in the generation loop are:
    #     - candidate_generator.get_candidates: develop attention on ragged KV tensor using PAD and SPLIT
    #         - The target candidate_generator is AssistedCandidateGenerator, its get_candidates() internally calls to
    #           transformers.generation.utils.generate() -> we need to change the generate() function to support
    #           PAD and SPLIT on generation_mode=SAMPLE path
    #         - This means we need to modify GenerationMixin._sample(), by replace it with a monkey patch supporting PAD and SPLIT
    #     - candidate_generator's cache (draft cache): is rectangular, doesn't support ragged tensor during draft phase
    #         - Before generating draft tokens, the draft cache is updated in AssistedCandidateGenerator.get_candidates (
    #             - self._update_past_and_masks(input_ids) modifies assistant_kwargs["past_key_values"]
    #             - therefore we need to change assistant_kwargs["past_key_values"] and the managing around it.
    #     - original model's cache (target cache): is rectangular, doesn't support ragged tensor during verification phase
    #     - For PAD, the changes would be made in _assisted_decoding and _sample.
    #         - I figure that the changes would introduce something that padding the ragged KV tensor
    #         - Once we've obtained the rectangular KV tensor, we can reuse the LLM forward pass without having to modify
    #           anything related to attention.
    #     - For SPLIT, which launches in parallel different attention kernels for different sequences
    #         - I figure that this would require changes to the attention layer of the LLM.
    #
    # Q: How is the cache currently managed?
    # A: - The cache is accessed via model_kwargs["past_key_values"]. Its default implementation is DynamicCache.
    #    - Qwen2.5 -> layer_types = [DynamicLayer for all layers]
    #    - DynamicCache organizes the KV cache in a list of DynamicLayer
    #    - Each DynamicLayer maintains 2 tensors named self.keys and self.values, representing the KV cache.
    #        - The shapes of 2 tensors are the same, which is [batch_size, num_kv_heads, num_tokens, head_dim]
    #            - For example, the Qwen2.5-1.5B has hidden_size=1536, num_attention_heads=12 -> head_dim=1536/14=128
    #            - For example, the Qwen2.5-0.5B has hidden_size=896, num_attention_heads=14 -> head_dim=1536/14=64
    #
    # Q: How is the kv cache updated?
    # A: - _sample()
          # └─ model forward (prefill or decode step)
          #    └─ Qwen2Model.forward()
          #         └─ Qwen2DecoderLayer.forward()
          #              └─ Qwen2Attention.forward()
          #                   └─ past_key_values.update(...)
          #                        └─ Cache.update(...)
          #                             └─ self.layers[layer_idx].update(...)
          #                                  └─ DynamicLayer.update()

          # _assisted_decoding()
          #   └─ target model forward on candidate IDs
          #        └─ same Qwen2 → attention → cache update path
    #    - _assisted_decoding() currently supports single sequence only -> how to update the kv cache for batch of
    #      sequences with different acceptance length is up to us to define.
    #
    # Q: How do we change the rectangular keys and values tensors to a ragged one?
    # A: - first, how to update RaggedDynamicCache
    #    - Pad the ragged keys and values tensors of RaggedDynamicCache
    #    - pass the padded keys and values tensors + mask to the existing attention backend, no need to change
    iter = 0
    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        cur_len = input_ids.shape[1]

        #  1. Fetch candidate sequences from a `CandidateGenerator` and move to the correct device
        if candidate_generator.requires_model_outputs:
            candidate_input_ids, candidate_logits = candidate_generator.get_candidates(
                input_ids,
                model_kwargs=model_kwargs,
                model_outputs=outputs,
                is_first_iteration=is_first_iteration,
                n_last_matches=n_matches,
            )
        else:
            candidate_input_ids, candidate_logits = candidate_generator.get_candidates(input_ids)
        candidate_input_ids = candidate_input_ids.to(self.device)
        if candidate_logits is not None:
            candidate_logits = candidate_logits.to(self.device)

        candidate_length = candidate_input_ids.shape[1] - input_ids.shape[1]


        # 2. Use the original model to obtain the next token logits given the candidate sequence. We obtain
        # `candidate_length + 1` relevant logits from this process: in the event that all candidates are correct,
        # we use this forward pass to also pick the subsequent logits in the original model.

        # 2.1. Prepare the model inputs
        candidate_kwargs = copy.copy(model_kwargs)
        candidate_kwargs = _prepare_attention_mask(
            candidate_kwargs, candidate_input_ids.shape[1], self.config.is_encoder_decoder
        )
        candidate_kwargs = _prepare_token_type_ids(candidate_kwargs, candidate_input_ids.shape[1])
        if (position_ids := candidate_kwargs.get("position_ids")) is not None and candidate_length > 0:
            new_length = candidate_length + position_ids.shape[-1]
            candidate_kwargs = _prepare_position_ids(candidate_kwargs, new_length, self.config.is_encoder_decoder)

        next_sequence_length = candidate_length + 1 if not is_first_iteration else None
        model_inputs = self.prepare_inputs_for_generation(
            candidate_input_ids,
            next_sequence_length=next_sequence_length,
            is_first_iteration=is_first_iteration,
            **candidate_kwargs,
        )

        if "logits_to_keep" in model_inputs:
            model_inputs["logits_to_keep"] = candidate_length + 1

        # We usually need to force returning hidden_states and some others if the candidate_generator requires the model's outputs
        if candidate_generator.requires_model_outputs:
            model_inputs |= candidate_generator.model_kwargs_overrides

        # 2.2. Run a forward pass on the candidate sequence
        outputs = self(**model_inputs)

        # 2.3. Process the new logits
        # .float() is needed to retain precision for later logits manipulations
        new_logits = outputs.logits[:, -candidate_length - 1 :].to(
            dtype=torch.float32, device=input_ids.device
        )  # excludes the input prompt if present
        next_token_logits = new_logits.clone()
        if len(logits_processor) > 0:
            for i in range(candidate_length + 1):
                new_logits[:, i, :] = logits_processor(candidate_input_ids[:, : cur_len + i], new_logits[:, i, :])

        # 3. Select the accepted tokens. There are two possible cases:
        # Case 1: `do_sample=True` and we have logits for the candidates (originally from speculative decoding)
        # 👉 Apply algorithm 1 from the speculative decoding paper (https://huggingface.co/papers/2211.17192).
        assistant_ensemble_weight = generation_config.assistant_ensemble_weight
        if do_sample and candidate_logits is not None:
            valid_tokens, n_matches = _speculative_sampling(
                candidate_input_ids,
                candidate_logits,
                candidate_length,
                new_logits,
                assistant_ensemble_weight=assistant_ensemble_weight,
            )

        # Case 2: all other cases (originally from assisted generation) 👉 Compare the tokens selected from the
        # original model logits with the candidate tokens. We can keep the candidate tokens until the first
        # mismatch, or until the max length is reached.
        else:
            if do_sample:
                probs = new_logits.softmax(dim=-1)
                selected_tokens = torch.multinomial(probs[0, :, :], num_samples=1).squeeze(1)[None, :]
            else:
                # Greedy decoding: with ensemble weight, compare against argmax(v) instead of argmax(p)
                if assistant_ensemble_weight is not None and candidate_logits is not None:
                    p_probs = new_logits[:, :candidate_length, :].softmax(dim=-1)
                    q_probs = candidate_logits.softmax(dim=-1)
                    nu_probs = assistant_ensemble_weight * p_probs + (1.0 - assistant_ensemble_weight) * q_probs
                    # For the bonus token position (candidate_length), use target distribution
                    bonus_logits = new_logits[:, candidate_length:, :]
                    selected_tokens = torch.cat([nu_probs.argmax(dim=-1), bonus_logits.argmax(dim=-1)], dim=-1)
                else:
                    selected_tokens = new_logits.argmax(dim=-1)

            candidate_new_tokens = candidate_input_ids[:, cur_len:]
            n_matches = ((~(candidate_new_tokens == selected_tokens[:, :-1])).cumsum(dim=-1) < 1).sum()
            # Select all matching candidate tokens, + the new "bonus" token from the logits after the last validated token
            valid_tokens = selected_tokens[:, : n_matches + 1]

        # Whenever we are drafting several tokens at once with the candidate without capping its draft (e.g. MTP), we need to
        # make sure that we did not just validate tokens outside the max length, or outside an eos token
        # Note that we should technically crop based on other stopping criteria as well in all generality, not only EOS and Length
        tokens_budget = generation_config.max_length - input_ids.shape[1]
        # This is for the max length
        if valid_tokens.shape[1] > tokens_budget:
            valid_tokens = valid_tokens[:, :tokens_budget]
        # This is for eos tokens
        if eos_token_id is not None:
            # We are restricted to batch_size == 1, so we can squeeze the batch dim to simplify
            eos_positions = torch.isin(valid_tokens.squeeze(0), eos_token_id.to(valid_tokens.device)).nonzero()
            if eos_positions.numel() > 0:
                num_drafted = eos_positions[0].item() + 1
                valid_tokens = valid_tokens[:, :num_drafted]
        # Recompute how many matches we accepted if we just cropped above due to length/eos
        n_matches = valid_tokens.shape[1] - 1

        # 4. Update variables according to the number of matching assistant tokens. Remember: the token generated
        # by the model after the last candidate match is also valid, as it is generated from a correct sequence.
        # Because of this last token, assisted generation search reduces to a normal greedy search/sample if there
        # is no match.

        # 4.1. Get the valid continuation, after the matching tokens
        input_ids = torch.cat((input_ids, valid_tokens), dim=-1)
        if streamer is not None:
            streamer.put(valid_tokens.cpu())
        new_cur_len = input_ids.shape[1]

        # 4.2. Discard past key values relative to unused assistant tokens if any - if `number_of_tokens_to_crop == 0`, `crop` will
        # still take care of shrinking back sliding window or linear attention cache layers back to their max size, so it's important
        # to call it still
        number_of_tokens_to_crop = candidate_length - n_matches
        outputs.past_key_values.crop(-number_of_tokens_to_crop)

        # 5. Update the candidate generation strategy if needed
        candidate_generator.update_candidate_strategy(input_ids, new_logits, n_matches)

        # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=self.config.is_encoder_decoder,
            num_new_tokens=n_matches + 1,
        )
        # Target KV cache and mask at the end of this iteration
        cache = model_kwargs["past_key_values"]
        T = cache.layers[0].keys.shape[-2]

        if synced_gpus and this_peer_finished:
            continue

        # Store scores, attentions and hidden_states when required
        # Assistant: modified to append one tuple element per token, as in the other generation methods.
        if return_dict_in_generate:
            newly_added_length = n_matches + 1
            if output_scores:
                scores += tuple(new_logits[:, i, :] for i in range(newly_added_length))
            if output_logits:
                raw_logits += tuple(next_token_logits[:, i, :] for i in range(newly_added_length))

            newly_added_length = new_cur_len if is_first_iteration else newly_added_length
            if output_attentions:
                if self.config.is_encoder_decoder:
                    cross_attentions = _split_model_outputs(
                        cross_attentions, outputs.cross_attentions, cur_len, newly_added_length
                    )
                    decoder_attentions = _split_model_outputs(
                        decoder_attentions,
                        outputs.decoder_attentions,
                        cur_len,
                        newly_added_length,
                        is_decoder_attention=True,
                    )
                # some (V)LLMs have hard requirement on SDPA and thus never return attn
                elif outputs.attentions[0] is not None:
                    decoder_attentions = _split_model_outputs(
                        decoder_attentions,
                        outputs.attentions,
                        cur_len,
                        newly_added_length,
                        is_decoder_attention=True,
                    )
            if output_hidden_states:
                if self.config.is_encoder_decoder:
                    decoder_hidden_states = _split_model_outputs(
                        decoder_hidden_states, outputs.decoder_hidden_states, cur_len, newly_added_length
                    )
                else:
                    decoder_hidden_states = _split_model_outputs(
                        decoder_hidden_states, outputs.hidden_states, cur_len, newly_added_length
                    )

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished_sequences.max() == 0
        is_first_iteration = False

    if streamer is not None:
        streamer.end()

    if (
        isinstance(candidate_generator, AssistedCandidateGenerator)
        and not isinstance(candidate_generator, MTPCandidateGenerator)
        and candidate_generator.assistant_model.generation_config.num_assistant_tokens_schedule == "heuristic"
    ):
        candidate_generator.assistant_model.generation_config.num_assistant_tokens = (
            candidate_generator.num_assistant_tokens
        )
    if return_dict_in_generate:
        cache = None
        if any(cache_key in model_kwargs for cache_key in ALL_CACHE_NAMES):
            cache_key = next(cache_key for cache_key in ALL_CACHE_NAMES if cache_key in model_kwargs)
            cache = model_kwargs[cache_key]
        if self.config.is_encoder_decoder:
            return GenerateEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=cache,
            )
        else:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=cache,
            )
    else:
        return input_ids



def _batch_speculative_sampling_shortest(
    candidate_input_ids,
    candidate_logits,
    candidate_length,
    new_logits,
    unfinished_sequences,
    assistant_ensemble_weight=None,
):
    """Batched speculative sampling; commit only the shortest accepted prefix.

    At the shared boundary, a row that accepted *more* candidates commits
    its accepted draft token, while a rejecting row samples from the residual
    distribution. Fully accepted rows use the target bonus distribution.
    """
    draft_tokens = candidate_input_ids[:, -candidate_length:]
    q = candidate_logits.softmax(dim=-1)
    p = new_logits.softmax(dim=-1)
    # Qwen2.5-7B and 0.5B share token IDs but pad their embedding tables to
    # different widths. The shared-vocabulary processor sets extra mass to 0.
    common_width = max(p.shape[-1], q.shape[-1])
    if p.shape[-1] < common_width:
        p = torch.nn.functional.pad(p, (0, common_width - p.shape[-1]))
    if q.shape[-1] < common_width:
        q = torch.nn.functional.pad(q, (0, common_width - q.shape[-1]))
    p_i = p[:, :candidate_length].gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
    q_i = q.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
    ratio = p_i / q_i.clamp_min(torch.finfo(q_i.dtype).tiny)
    if assistant_ensemble_weight is not None:
        ratio = 1.0 - assistant_ensemble_weight + assistant_ensemble_weight * ratio
    accepted = torch.rand_like(ratio) <= ratio
    row_matches = ((~accepted).cumsum(-1) == 0).sum(-1)
    active_matches = row_matches[unfinished_sequences.bool()]
    n_matches = int(active_matches.min().item()) if active_matches.numel() else 0

    if n_matches == candidate_length:
        next_probs = p[:, n_matches, :]
        next_token = torch.multinomial(next_probs, 1)
    else:
        p_next = p[:, n_matches, :]
        q_next = q[:, n_matches, :]
        residual = (p_next - q_next).clamp_min(0)
        mass = residual.sum(-1, keepdim=True)
        # Can arise from floating point roundoff (or w=0 ensemble).
        normalized = torch.where(
            mass > torch.finfo(residual.dtype).tiny,
            residual / mass.clamp_min(torch.finfo(residual.dtype).tiny),
            p_next,
        )
        sampled = torch.multinomial(normalized, 1)
        next_token = torch.where(
            (row_matches > n_matches).unsqueeze(-1),
            draft_tokens[:, n_matches : n_matches + 1],
            sampled,
        )

    return torch.cat((draft_tokens[:, :n_matches], next_token), dim=-1), n_matches, row_matches


def _batch_assisted_decoding(
        self: "GenerativePreTrainedModel",
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        synced_gpus: bool = False,
        streamer: Optional["BaseStreamer"] = None,
        inputs_tensor: torch.Tensor | None = None,
        assistant_model: Optional["PreTrainedModel"] = None,
        assistant_tokenizer: Optional["PreTrainedTokenizerBase"] = None,
        tokenizer: Optional["PreTrainedTokenizerBase"] = None,
        **model_kwargs,
) -> GenerateNonBeamOutput | torch.LongTensor:

    # The cache must be dynamic for assisted generation, and the check must happen AFTER preparing cache
    if not model_kwargs["use_cache"]:
        raise ValueError("assisted generate requires `use_cache=True`")
    if (
        generation_config.cache_implementation in ["static", "hybrid", "sliding_window"]
        or type(model_kwargs.get("past_key_values")) is StaticCache
    ):
        raise ValueError("assisted generate is not supported with Static cache classes`")

    # Same tensor the stopping criteria are built from
    eos_token_id = getattr(generation_config, "_eos_token_tensor", None)

    # Make sure we can record past on the cache
    cache = model_kwargs.get("past_key_values")
    if cache is None:
        raise RuntimeError("assisted decoding requires a cache")
    cache.activate_past_recording()

    # Get the candidate generator, given the parameterization
    candidate_generator = self._get_candidate_generator(
        generation_config=generation_config,
        input_ids=input_ids,
        inputs_tensor=inputs_tensor,
        assistant_model=assistant_model,
        logits_processor=logits_processor,
        target_tokenizer=tokenizer,
        assistant_tokenizer=assistant_tokenizer,
        model_kwargs=model_kwargs,
    )
    # init values
    do_sample = generation_config.do_sample
    output_attentions = generation_config.output_attentions
    output_hidden_states = generation_config.output_hidden_states
    output_scores = generation_config.output_scores
    output_logits = generation_config.output_logits
    return_dict_in_generate = generation_config.return_dict_in_generate

    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    # BATCH: All rows advance by the shortest accepted draft prefix in the batch.
    # This preserves rectangular KV caches; no left-packing is required.
    batch_size, cur_len = input_ids.shape[:2]
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)

    if self.config.is_encoder_decoder:
        raise NotImplementedError("_batch_assisted_decoding currently supports decoder-only models")
    if not isinstance(candidate_generator, AssistedCandidateGenerator):
        raise NotImplementedError(
            "_batch_assisted_decoding currently supports AssistedCandidateGenerator "
            "with the same tokenizer only."
        )
    if isinstance(candidate_generator, MTPCandidateGenerator):
        raise NotImplementedError("_batch_assisted_decoding does not yet support MTP candidates")

    # Sync the assistant's single shared batch cache with the common target prefix.
    # No per-row KV repacking or assistant-cache monkey-patching is necessary.

    this_peer_finished = False
    is_first_iteration = True
    outputs = None
    n_matches = 0
    iter = 0
    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        cur_len = input_ids.shape[1]

        #  1. Fetch candidate sequences from a `CandidateGenerator` and move to the correct device
        with torch.profiler.record_function("bass.batch.assistant_drafting") if BATCH_PROFILE_RANGES else nullcontext():
            if candidate_generator.requires_model_outputs:
                candidate_input_ids, candidate_logits = candidate_generator.get_candidates(
                    input_ids,
                    model_kwargs=model_kwargs,
                    model_outputs=outputs,
                    is_first_iteration=is_first_iteration,
                    n_last_matches=n_matches,
                )
            else:
                candidate_input_ids, candidate_logits = candidate_generator.get_candidates(input_ids)
        candidate_input_ids = candidate_input_ids.to(self.device)
        if candidate_logits is not None:
            candidate_logits = candidate_logits.to(self.device)

        candidate_length = candidate_input_ids.shape[1] - input_ids.shape[1]


        # 2. Use the original model to obtain the next token logits given the candidate sequence. We obtain
        # `candidate_length + 1` relevant logits from this process: in the event that all candidates are correct,
        # we use this forward pass to also pick the subsequent logits in the original model.

        # 2.1. Prepare the model inputs
        candidate_kwargs = copy.copy(model_kwargs)
        candidate_kwargs = _prepare_attention_mask(
            candidate_kwargs, candidate_input_ids.shape[1], self.config.is_encoder_decoder
        )
        candidate_kwargs = _prepare_token_type_ids(candidate_kwargs, candidate_input_ids.shape[1])
        if (position_ids := candidate_kwargs.get("position_ids")) is not None and candidate_length > 0:
            new_length = candidate_length + position_ids.shape[-1]
            candidate_kwargs = _prepare_position_ids(candidate_kwargs, new_length, self.config.is_encoder_decoder)

        next_sequence_length = candidate_length + 1 if not is_first_iteration else None
        model_inputs = self.prepare_inputs_for_generation(
            candidate_input_ids,
            next_sequence_length=next_sequence_length,
            is_first_iteration=is_first_iteration,
            **candidate_kwargs,
        )

        if "logits_to_keep" in model_inputs:
            model_inputs["logits_to_keep"] = candidate_length + 1

        # We usually need to force returning hidden_states and some others if the candidate_generator requires the model's outputs
        if candidate_generator.requires_model_outputs:
            model_inputs |= candidate_generator.model_kwargs_overrides

        # 2.2. Run a forward pass on the candidate sequence
        with torch.profiler.record_function("bass.batch.target_verification") if BATCH_PROFILE_RANGES else nullcontext():
            outputs = self(**model_inputs)

        # 2.3. Process the new logits
        # .float() is needed to retain precision for later logits manipulations
        new_logits = outputs.logits[:, -candidate_length - 1 :].to(
            dtype=torch.float32, device=input_ids.device
        )  # excludes the input prompt if present
        next_token_logits = new_logits.clone()
        if len(logits_processor) > 0:
            for i in range(candidate_length + 1):
                new_logits[:, i, :] = logits_processor(candidate_input_ids[:, : cur_len + i], new_logits[:, i, :])

        # 3. Select the accepted tokens. There are two possible cases:
        # Case 1: `do_sample=True` and we have logits for the candidates (originally from speculative decoding)
        # 👉 Apply algorithm 1 from the speculative decoding paper (https://huggingface.co/papers/2211.17192).
        assistant_ensemble_weight = generation_config.assistant_ensemble_weight
        if do_sample and candidate_logits is not None:
            # BATCH: Each sequence has its own acceptance boundary, but only
            # the shortest accepted prefix is committed for the entire batch.
            with torch.profiler.record_function("bass.batch.acceptance") if BATCH_PROFILE_RANGES else nullcontext():
                valid_tokens, n_matches, row_matches = _batch_speculative_sampling_shortest(
                    candidate_input_ids,
                    candidate_logits,
                    candidate_length,
                    new_logits,
                    unfinished_sequences=unfinished_sequences,
                    assistant_ensemble_weight=assistant_ensemble_weight,
                )

        # Case 2: all other cases (originally from assisted generation) 👉 Compare the tokens selected from the
        # original model logits with the candidate tokens. We can keep the candidate tokens until the first
        # mismatch, or until the max length is reached.
        else:
            if do_sample:
                probs = new_logits.softmax(dim=-1)
                # BATCH: sample a token at every position for every sequence.
                selected_tokens = torch.multinomial(
                    probs.reshape(-1, probs.shape[-1]), num_samples=1
                ).reshape(batch_size, -1)
            else:
                # Greedy decoding: with ensemble weight, compare against argmax(v) instead of argmax(p)
                if assistant_ensemble_weight is not None and candidate_logits is not None:
                    p_probs = new_logits[:, :candidate_length, :].softmax(dim=-1)
                    q_probs = candidate_logits.softmax(dim=-1)
                    nu_probs = assistant_ensemble_weight * p_probs + (1.0 - assistant_ensemble_weight) * q_probs
                    # For the bonus token position (candidate_length), use target distribution
                    bonus_logits = new_logits[:, candidate_length:, :]
                    selected_tokens = torch.cat([nu_probs.argmax(dim=-1), bonus_logits.argmax(dim=-1)], dim=-1)
                else:
                    selected_tokens = new_logits.argmax(dim=-1)

            candidate_new_tokens = candidate_input_ids[:, cur_len:]
            # BATCH: Count initial consecutive matches *per row*, then take
            # the minimum among unfinished rows.  Do not sum across the batch.
            per_sequence_n_matches = (
                (~(candidate_new_tokens == selected_tokens[:, :-1])).cumsum(dim=-1) < 1
            ).sum(dim=-1)
            row_matches = per_sequence_n_matches
            active_matches = per_sequence_n_matches[unfinished_sequences.bool()]
            n_matches = int(active_matches.min().item()) if active_matches.numel() else 0
            # Commit the same number of draft tokens for every row, plus the
            # target prediction at the shared boundary (the "bonus" token).
            valid_tokens = selected_tokens[:, : n_matches + 1]

        # Whenever we are drafting several tokens at once with the candidate without capping its draft (e.g. MTP), we need to
        # make sure that we did not just validate tokens outside the max length, or outside an eos token
        # Note that we should technically crop based on other stopping criteria as well in all generality, not only EOS and Length
        tokens_budget = generation_config.max_length - input_ids.shape[1]
        # This is for the max length
        if valid_tokens.shape[1] > tokens_budget:
            valid_tokens = valid_tokens[:, :tokens_budget]
        # This is for eos tokens
        if eos_token_id is not None:
            # BATCH: Stop the shared block at the earliest EOS in an active row.
            # A row finishing early must not get tokens after its EOS.
            eos_positions = torch.isin(valid_tokens, eos_token_id.to(valid_tokens.device))
            eos_positions &= unfinished_sequences.bool().unsqueeze(1)
            if eos_positions.any():
                first_eos = eos_positions.nonzero(as_tuple=False)[:, 1].min().item()
                valid_tokens = valid_tokens[:, : first_eos + 1]
        # Recompute how many matches we accepted if we just cropped above due to length/eos
        n_matches = valid_tokens.shape[1] - 1
        trace_callback = BATCH_ASSISTED_DECODING_TRACE
        if trace_callback is not None:
            active = unfinished_sequences.bool()
            committed = valid_tokens.shape[1]
            trace_callback({
                "stage": "batch_round_acceptance",
                "active": active.detach().clone(),
                "candidate_length": candidate_length,
                "accepted_lengths": active.long().mul(committed).detach().clone(),
                "accepted_draft_tokens": row_matches.clamp(max=committed).masked_fill(~active, 0).detach().clone(),
                "proposed_draft_tokens": active.long().mul(candidate_length).detach().clone(),
            })

        # 4. Update variables according to the number of matching assistant tokens. Remember: the token generated
        # by the model after the last candidate match is also valid, as it is generated from a correct sequence.
        # Because of this last token, assisted generation search reduces to a normal greedy search/sample if there
        # is no match.

        # BATCH: Finished sequences are padded on subsequent iterations;
        # they must not influence the batch-wide minimum acceptance length.
        was_unfinished = unfinished_sequences.bool()
        if not was_unfinished.all():
            pad_token_id = getattr(generation_config, "_pad_token_tensor", None)
            if pad_token_id is None:
                pad_token_id = getattr(generation_config, "pad_token_id", None)
            if pad_token_id is None:
                if eos_token_id is None:
                    raise ValueError("pad_token_id or eos_token_id is required for finished batch rows")
                pad_token_id = eos_token_id.reshape(-1)[0]
            valid_tokens = torch.where(was_unfinished[:, None], valid_tokens, pad_token_id)

        # 4.1. Get the valid continuation, after the matching tokens
        input_ids = torch.cat((input_ids, valid_tokens), dim=-1)
        if streamer is not None:
            streamer.put(valid_tokens.cpu())
        new_cur_len = input_ids.shape[1]

        # 4.2. Discard past key values relative to unused assistant tokens if any - if `number_of_tokens_to_crop == 0`, `crop` will
        # still take care of shrinking back sliding window or linear attention cache layers back to their max size, so it's important
        # to call it still
        number_of_tokens_to_crop = candidate_length - n_matches
        outputs.past_key_values.crop(-number_of_tokens_to_crop)

        # 5. Update the candidate generation strategy if needed
        candidate_generator.update_candidate_strategy(input_ids, new_logits, n_matches)

        # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=self.config.is_encoder_decoder,
            num_new_tokens=n_matches + 1,
        )
        # BATCH: Do not let finished rows attend to newly appended pad tokens.
        if not was_unfinished.all() and not self.config.is_encoder_decoder:
            # Transformers 5.20 drops an all-ones prompt mask to `None` as an
            # SDPA optimization. Re-materialize it only when BATCH first needs
            # row-specific zeros for a finished request.
            if model_kwargs.get("attention_mask") is None:
                model_kwargs["attention_mask"] = torch.ones_like(input_ids, dtype=torch.long)
            model_kwargs["attention_mask"][~was_unfinished, -(n_matches + 1):] = 0
        if synced_gpus and this_peer_finished:
            continue

        # Store scores, attentions and hidden_states when required
        # Assistant: modified to append one tuple element per token, as in the other generation methods.
        if return_dict_in_generate:
            newly_added_length = n_matches + 1
            if output_scores:
                scores += tuple(new_logits[:, i, :] for i in range(newly_added_length))
            if output_logits:
                raw_logits += tuple(next_token_logits[:, i, :] for i in range(newly_added_length))

            newly_added_length = new_cur_len if is_first_iteration else newly_added_length
            if output_attentions:
                if self.config.is_encoder_decoder:
                    cross_attentions = _split_model_outputs(
                        cross_attentions, outputs.cross_attentions, cur_len, newly_added_length
                    )
                    decoder_attentions = _split_model_outputs(
                        decoder_attentions,
                        outputs.decoder_attentions,
                        cur_len,
                        newly_added_length,
                        is_decoder_attention=True,
                    )
                # some (V)LLMs have hard requirement on SDPA and thus never return attn
                elif outputs.attentions[0] is not None:
                    decoder_attentions = _split_model_outputs(
                        decoder_attentions,
                        outputs.attentions,
                        cur_len,
                        newly_added_length,
                        is_decoder_attention=True,
                    )
            if output_hidden_states:
                if self.config.is_encoder_decoder:
                    decoder_hidden_states = _split_model_outputs(
                        decoder_hidden_states, outputs.decoder_hidden_states, cur_len, newly_added_length
                    )
                else:
                    decoder_hidden_states = _split_model_outputs(
                        decoder_hidden_states, outputs.hidden_states, cur_len, newly_added_length
                    )

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished_sequences.max() == 0
        is_first_iteration = False

    if streamer is not None:
        streamer.end()

    if (
        isinstance(candidate_generator, AssistedCandidateGenerator)
        and not isinstance(candidate_generator, MTPCandidateGenerator)
        and candidate_generator.assistant_model.generation_config.num_assistant_tokens_schedule == "heuristic"
    ):
        candidate_generator.assistant_model.generation_config.num_assistant_tokens = (
            candidate_generator.num_assistant_tokens
        )
    if return_dict_in_generate:
        cache = None
        if any(cache_key in model_kwargs for cache_key in ALL_CACHE_NAMES):
            cache_key = next(cache_key for cache_key in ALL_CACHE_NAMES if cache_key in model_kwargs)
            cache = model_kwargs[cache_key]
        if self.config.is_encoder_decoder:
            return GenerateEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=cache,
            )
        else:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=cache,
            )
    else:
        return input_ids
