"""Прогоны для домашки по инференсу. Короткие функции, которые пишут студенты, сюда не входят."""

from __future__ import annotations

import copy
import gc
import math
import statistics
import time
from typing import Callable

import torch
from torch import nn
from transformers import DynamicCache

TARGET_ID = "Qwen/Qwen3-1.7B"
DRAFT_ID = "Qwen/Qwen3-0.6B"
GROUP_SIZE = 128
KV_GROUP = 32
KV_TAIL = 32
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)

TRAIN_TEXTS = [
    "Кэш ключей и значений хранит векторы уже прочитанных токенов. На новом шаге считаются запрос, ключ и значение только для свежего токена, а старые ключи читаются из памяти. Поэтому время одного шага почти не растёт с длиной, зато растёт объём кэша.",
    "Статический батч набирает несколько запросов и держит их вместе, пока не закончится самый длинный ответ. Короткий запрос после своего последнего токена продолжает занимать слот: видеокарта делает для него лишний шаг, который в ответ не попадает.",
    "Continuous batching отпускает запрос сразу после последнего токена. Освободившееся место на следующем шаге забирает следующий из очереди. Первый токен нового запроса требует прогона всего промпта, и этот прогон стоит отдельно от декодирования соседей.",
    "Четырёхбитное квантование режет каждый вес до шестнадцати уровней. Если в одной группе рядом лежат крупный вес и мелкий, сетка подстраивается под крупный, и мелкий округляется грубо. Отсюда берётся ошибка round-to-nearest.",
    "Масштаб канала перед квантованием увеличивает те столбцы веса, на которые приходятся большие активации. После округления тот же масштаб снимается. При нулевой степени масштаб равен единице, и процедура совпадает с обычным округлением.",
    "У ключей после поворота позиции большие значения часто сидят в одних и тех же каналах на многих токенах. У значений всплеск чаще принадлежит конкретному токену. Поэтому группы для ключей и для значений режут тензор по разным осям.",
]

HOLDOUT_TEXTS = [
    "Драфтер предлагает несколько следующих токенов жадно. Большая модель за один проход проверяет этот хвост и оставляет только совпавший префикс. На первом отличии хвост кэша отрезается, и в текст пишется токен большой модели.",
    "Если снять с маленькой модели два последних блока, драфтер становится короче и пишет токены быстрее. Совпадений с большой моделью обычно меньше. Короткое дообучение на логитах может вернуть часть совпадений на знакомых фразах и почти ничего не вернуть на новых.",
    "Оценка качества квантования только по маленькому набору фраз из калибровки нередко скрывает деградацию на редких синтаксических конструкциях и в длинном контексте.",
    "When memory bandwidth limits decoding speed, packing weights into four bits allows faster streaming from HBM into SRAM, provided dequantization overhead stays small.",
]

DISTILL_TEXTS = [
    "Attention scores grow quadratically with sequence length when computed from scratch on every decoding step, whereas key-value caching keeps step cost nearly constant.",
    "Continuous batching removes finished sequences immediately after their end token and admits waiting requests without waiting for slower peers.",
    "Quantizing weights to four bits reduces memory bandwidth demand, which is the main bottleneck during single-batch autoregressive decoding.",
    "Activation-aware scaling protects salient input channels by multiplying weight columns before rounding and dividing after quantization.",
    "Key tensors often exhibit persistent channel outliers after rotary embeddings, whereas value outliers tend to spike at individual tokens.",
    "Speculative decoding preserves the exact target distribution when verification accepts tokens sequentially up to the first mismatch.",
    "Removing the final transformer blocks reduces draft latency linearly in layer count, though acceptance rate drops without distillation.",
    "Knowledge distillation with a Kullback-Leibler term aligns the student logit distribution directly with the larger target model.",
]


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def kv_cache_bytes(config, seq_len: int, bytes_per_elem: int = 2) -> int:
    heads = config.num_key_value_heads
    return 2 * config.num_hidden_layers * heads * config.head_dim * seq_len * bytes_per_elem


def cache_nbytes(past) -> int:
    total = 0
    for layer in past.layers:
        if getattr(layer, "is_initialized", False) and layer.keys is not None and layer.keys.numel() > 0:
            total += layer.keys.nbytes + layer.values.nbytes
    return total


def asymmetric_quantize(x: torch.Tensor, group_size: int, axis: int) -> tuple[torch.Tensor, dict]:
    """Асимметричный INT4 по группам вдоль axis. Неполная группа остаётся как была."""
    if group_size < 1:
        raise ValueError("group_size должен быть положительным")
    original_dtype = x.dtype
    axis = axis % x.ndim
    values = x.detach().float().movedim(axis, -1)
    width = values.shape[-1]
    full = (width // group_size) * group_size
    prefix = values[..., :full]
    rest = values[..., full:]
    if full == 0:
        info = {"bytes": float(rest.numel() * 2), "groups": 0, "quantized": 0, "full_precision": int(rest.numel())}
        return x.detach(), info

    grouped = prefix.reshape(*prefix.shape[:-1], full // group_size, group_size)
    low = grouped.amin(dim=-1, keepdim=True)
    high = grouped.amax(dim=-1, keepdim=True)
    scale = (high - low).clamp_min(1e-8) / 15.0
    codes = torch.round((grouped - low) / scale).clamp(0, 15)
    restored = (codes * scale + low).reshape(*prefix.shape)
    merged = torch.cat([restored, rest], dim=-1).movedim(-1, axis).to(original_dtype)
    n_groups = 1
    for size in grouped.shape[:-1]:
        n_groups *= size
    info = {
        "bytes": float(prefix.numel() * 0.5 + n_groups * 4 + rest.numel() * 2),
        "groups": int(n_groups),
        "quantized": int(prefix.numel()),
        "full_precision": int(rest.numel()),
    }
    return merged, info


def quantize_kv(states: torch.Tensor, grouping: str, group_size: int, tail: int) -> tuple[torch.Tensor, dict]:
    """Псевдоквантование K или V формы [B, H, S, D].

    per_channel — группы по токенам внутри одного канала.
    per_token — группы по каналам внутри одного токена.
    Последние tail токенов остаются в исходной точности.
    """
    if grouping not in {"per_channel", "per_token"}:
        raise ValueError("grouping: per_channel или per_token")
    seq_len = states.shape[-2]
    tail = max(0, min(int(tail), seq_len))
    body = states[..., : seq_len - tail, :]
    kept = states[..., seq_len - tail :, :]
    axis = -2 if grouping == "per_channel" else -1
    quantized, info = asymmetric_quantize(body, group_size, axis)
    info = dict(info)
    if tail:
        quantized = torch.cat([quantized, kept], dim=-2)
        info["bytes"] = float(info["bytes"] + kept.numel() * 2)
        info["full_precision"] = int(info["full_precision"] + kept.numel())
    info["tail"] = tail
    info["grouping"] = grouping
    return quantized, info


class DecodeState:
    def __init__(self, tokens: torch.Tensor, past, next_logits: torch.Tensor):
        self.tokens = tokens
        self.past = past
        self.next_logits = next_logits


def prime(model, prompt: torch.Tensor) -> DecodeState:
    if prompt.ndim == 1:
        prompt = prompt.view(1, -1)
    out = model(prompt, use_cache=True)
    return DecodeState(prompt, out.past_key_values, out.logits[:, -1, :])


def push_token(model, state: DecodeState, token_id: int) -> DecodeState:
    incoming = torch.tensor([[int(token_id)]], device=state.tokens.device)
    out = model(incoming, past_key_values=state.past, use_cache=True)
    state.tokens = torch.cat([state.tokens, incoming], dim=1)
    state.past = out.past_key_values
    state.next_logits = out.logits[:, -1, :]
    return state


def crop_state(state: DecodeState, n_remove: int) -> None:
    if n_remove <= 0:
        return
    state.past.crop(-int(n_remove))
    state.tokens = state.tokens[:, : state.tokens.shape[1] - int(n_remove)]
    state.next_logits = None


@torch.no_grad()
def greedy_decode(model, prompt: torch.Tensor, max_new: int) -> tuple[list[int], list[float]]:
    """Жадные токены и время каждого decode-шага. Prefill в список времён не входит."""
    state = prime(model, prompt.to(next(model.parameters()).device))
    tokens: list[int] = []
    times: list[float] = []
    for _ in range(max_new):
        sync()
        started = time.perf_counter()
        token_id = int(state.next_logits.argmax(dim=-1).item())
        push_token(model, state, token_id)
        sync()
        times.append(time.perf_counter() - started)
        tokens.append(token_id)
    return tokens, times


def _verify_draft(model, state: DecodeState, proposed: list[int], accept_fn: Callable) -> tuple[int, list[int], int | None]:
    device = state.tokens.device
    draft_ids = torch.tensor([proposed], device=device, dtype=state.tokens.dtype)
    out = model(draft_ids, past_key_values=state.past, use_cache=True, logits_to_keep=0)
    if out.logits.shape[1] != len(proposed):
        raise RuntimeError(
            f"проверка вернула {tuple(out.logits.shape)} логитов на {len(proposed)} токенов драфтера"
        )
    predictions = [int(state.next_logits.argmax(dim=-1).item())]
    for index in range(len(proposed) - 1):
        predictions.append(int(out.logits[0, index].argmax().item()))
    accepted = int(accept_fn(list(proposed), predictions))
    accepted = max(0, min(accepted, len(proposed)))
    state.past = out.past_key_values
    state.tokens = torch.cat([state.tokens, draft_ids], dim=1)
    rejected = len(proposed) - accepted
    if rejected:
        correction = predictions[accepted]
        crop_state(state, rejected)
        push_token(model, state, correction)
        return accepted, proposed[:accepted] + [correction], None
    state.next_logits = out.logits[:, -1, :]
    bonus = int(state.next_logits.argmax(dim=-1).item())
    return accepted, list(proposed), bonus


@torch.no_grad()
def speculative_greedy(target, draft, prompt: torch.Tensor, max_new: int, k: int, accept_fn: Callable) -> dict:
    """Жадная проверка драфтера с одним проходом target за раунд. Токены совпадают с greedy_decode большой модели."""
    device = next(target.parameters()).device
    prompt = prompt.to(device)
    if prompt.ndim == 1:
        prompt = prompt.view(1, -1)
    t_out = target(prompt, use_cache=True)
    t_past = t_out.past_key_values
    t_next = t_out.logits[:, -1, :]
    d_out = draft(prompt, use_cache=True)
    d_past = d_out.past_key_values
    d_next = d_out.logits[:, -1, :]

    emitted: list[int] = []
    accepted_rounds: list[int] = []
    drafted_rounds: list[int] = []
    draft_seconds = 0.0
    verify_seconds = 0.0
    pending_target: int | None = None

    while len(emitted) < max_new:
        room = max_new - len(emitted)
        width = min(k, room)

        sync()
        started = time.perf_counter()
        proposed: list[int] = []
        for step in range(width):
            token_id = int(d_next.argmax(dim=-1).item())
            proposed.append(token_id)
            if step + 1 < width:
                d_out = draft(torch.tensor([[token_id]], device=device, dtype=prompt.dtype), past_key_values=d_past, use_cache=True)
                d_past = d_out.past_key_values
                d_next = d_out.logits[:, -1, :]
        sync()
        draft_seconds += time.perf_counter() - started

        sync()
        started = time.perf_counter()
        if pending_target is None:
            verify_ids = torch.tensor([proposed], device=device, dtype=prompt.dtype)
            t_out = target(verify_ids, past_key_values=t_past, use_cache=True, logits_to_keep=0)
            if t_out.logits.shape[1] != width:
                raise RuntimeError(
                    f"проверка вернула {tuple(t_out.logits.shape)} логитов на {width} токенов драфтера"
                )
            t_past = t_out.past_key_values
            predictions = [int(t_next.argmax(dim=-1).item())] + [
                int(t_out.logits[0, index].argmax().item()) for index in range(width - 1)
            ]
            last_logits = t_out.logits[:, -1, :]
        else:
            verify_ids = torch.tensor([[pending_target] + proposed], device=device, dtype=prompt.dtype)
            t_out = target(verify_ids, past_key_values=t_past, use_cache=True, logits_to_keep=0)
            if t_out.logits.shape[1] != width + 1:
                raise RuntimeError(
                    f"проверка вернула {tuple(t_out.logits.shape)} логитов на {width + 1} токенов"
                )
            t_past = t_out.past_key_values
            predictions = [int(t_out.logits[0, index].argmax().item()) for index in range(width)]
            last_logits = t_out.logits[:, -1, :]

        accepted = int(accept_fn(list(proposed), predictions))
        accepted = max(0, min(accepted, width))
        rejected = width - accepted
        if rejected:
            correction = predictions[accepted]
            t_past.crop(-rejected)
            pending_target = correction
            taken = proposed[:accepted] + [correction]
            sync()
            verify_seconds += time.perf_counter() - started

            if len(emitted) + len(taken) < max_new:
                sync()
                started = time.perf_counter()
                crop_d = (width - 1) - accepted
                if crop_d > 0:
                    d_past.crop(-crop_d)
                d_out = draft(torch.tensor([[correction]], device=device, dtype=prompt.dtype), past_key_values=d_past, use_cache=True)
                d_past = d_out.past_key_values
                d_next = d_out.logits[:, -1, :]
                sync()
                draft_seconds += time.perf_counter() - started
        else:
            bonus = int(last_logits.argmax(dim=-1).item())
            sync()
            verify_seconds += time.perf_counter() - started

            if len(emitted) + width < max_new:
                taken = list(proposed) + [bonus]
                pending_target = bonus
                sync()
                started = time.perf_counter()
                d_out = draft(
                    torch.tensor([[proposed[-1], bonus]], device=device, dtype=prompt.dtype),
                    past_key_values=d_past,
                    use_cache=True,
                )
                d_past = d_out.past_key_values
                d_next = d_out.logits[:, -1, :]
                sync()
                draft_seconds += time.perf_counter() - started
            else:
                taken = list(proposed)
                pending_target = None

        if len(emitted) + len(taken) > max_new:
            taken = taken[:room]
        emitted.extend(taken)
        accepted_rounds.append(accepted)
        drafted_rounds.append(width)

    return {
        "tokens": emitted,
        "draft_seconds": draft_seconds,
        "verify_seconds": verify_seconds,
        "accepted": accepted_rounds,
        "drafted": drafted_rounds,
    }


@torch.no_grad()
def draft_round(target, draft, prompt: torch.Tensor, k: int, accept_fn: Callable) -> dict:
    """Один раунд: k токенов драфтера и одна проверка. Бонусный токен не берём."""
    device = next(target.parameters()).device
    prompt = prompt.to(device)
    if prompt.ndim == 1:
        prompt = prompt.view(1, -1)
    target_state = prime(target, prompt)
    draft_state = prime(draft, prompt)
    sync()
    started = time.perf_counter()
    proposed = []
    for _ in range(k):
        token_id = int(draft_state.next_logits.argmax(dim=-1).item())
        proposed.append(token_id)
        push_token(draft, draft_state, token_id)
    sync()
    draft_seconds = time.perf_counter() - started
    sync()
    started = time.perf_counter()
    accepted, _, _ = _verify_draft(target, target_state, proposed, accept_fn)
    sync()
    return {
        "accepted": accepted,
        "drafted": k,
        "draft_seconds": draft_seconds,
        "verify_seconds": time.perf_counter() - started,
    }


def _blank_cache(model) -> DynamicCache:
    cache = DynamicCache(config=model.config)
    for layer in cache.layers:
        layer.is_initialized = False
    return cache


def _fill_layer(layer, keys: torch.Tensor, values: torch.Tensor) -> None:
    layer.keys = keys
    layer.values = values
    layer.is_initialized = True
    layer.dtype = keys.dtype
    layer.device = keys.device


def _split_cache(model, past, row: int) -> DynamicCache:
    cache = DynamicCache(config=model.config)
    for src, dst in zip(past.layers, cache.layers):
        _fill_layer(dst, src.keys[row : row + 1], src.values[row : row + 1])
    return cache


@torch.no_grad()
def prefill_batch(model, prompts: list[torch.Tensor]) -> tuple[list[int], list, float]:
    """Промпты одной длины. Возвращает первые токены, кэши по одному запросу и секунды."""
    stacked = torch.cat(prompts, dim=0)
    sync()
    started = time.perf_counter()
    out = model(stacked, use_cache=True)
    sync()
    elapsed = time.perf_counter() - started
    tokens = [int(item) for item in out.logits[:, -1, :].argmax(dim=-1).tolist()]
    caches = [_split_cache(model, out.past_key_values, row) for row in range(stacked.shape[0])]
    return tokens, caches, elapsed


@torch.no_grad()
def decode_batch(model, pasts: list, token_ids: list[int]) -> tuple[list[int], list, float]:
    """Один decode-шаг. Кэши могут быть разной длины: короткие дополняются слева, паддинг закрыт маской."""
    device = pasts[0].layers[0].keys.device
    lengths = [past.get_seq_length() for past in pasts]
    max_len = max(lengths)
    batch = len(pasts)
    padded = DynamicCache(config=model.config)
    for layer_index, layer in enumerate(padded.layers):
        keys = []
        values = []
        for past, length in zip(pasts, lengths):
            src = past.layers[layer_index]
            pad = max_len - length
            key = src.keys
            value = src.values
            if pad:
                key = torch.nn.functional.pad(key, (0, 0, pad, 0))
                value = torch.nn.functional.pad(value, (0, 0, pad, 0))
            keys.append(key)
            values.append(value)
        _fill_layer(layer, torch.cat(keys, dim=0), torch.cat(values, dim=0))

    incoming = torch.tensor(token_ids, device=device, dtype=torch.long).view(batch, 1)
    position_ids = torch.tensor(lengths, device=device, dtype=torch.long).view(batch, 1)
    mask = torch.ones(batch, max_len + 1, device=device, dtype=torch.long)
    for row, length in enumerate(lengths):
        mask[row, : max_len - length] = 0

    sync()
    started = time.perf_counter()
    out = model(
        input_ids=incoming,
        attention_mask=mask,
        position_ids=position_ids,
        past_key_values=padded,
        use_cache=True,
    )
    sync()
    elapsed = time.perf_counter() - started
    new_tokens = [int(item) for item in out.logits[:, -1, :].argmax(dim=-1).tolist()]
    updated = []
    for row, past in enumerate(pasts):
        for layer_index, layer in enumerate(past.layers):
            new_key = out.past_key_values.layers[layer_index].keys[row : row + 1, :, -1:, :]
            new_value = out.past_key_values.layers[layer_index].values[row : row + 1, :, -1:, :]
            layer.keys = torch.cat([layer.keys, new_key], dim=-2)
            layer.values = torch.cat([layer.values, new_value], dim=-2)
        updated.append(past)
    return new_tokens, updated, elapsed


class Slot:
    def __init__(self, prompt: torch.Tensor, need: int):
        self.prompt = prompt
        self.need = need
        self.produced = 0
        self.past = None
        self.last_id: int | None = None
        self.first_time: float | None = None
        self.finish_time: float | None = None
        self.tokens: list[int] = []


def _check_schedule(schedule: dict, lengths: list[int], slots: int) -> None:
    occupancy = schedule["occupancy"]
    padding = schedule["padding"]
    prefill = schedule["prefill"]
    if not occupancy:
        raise ValueError("пустое расписание")
    counts = [0] * len(lengths)
    for step_occ, step_pad, step_prefill in zip(occupancy, padding, prefill):
        if not (len(step_occ) == len(step_pad) == len(step_prefill) == slots):
            raise ValueError("в шаге должно быть ровно slots мест")
        for request, is_pad, is_prefill in zip(step_occ, step_pad, step_prefill):
            if request == -1:
                continue
            if not is_pad:
                counts[request] += 1
            if is_prefill and is_pad:
                raise ValueError("padding не бывает prefill")
    if counts != list(lengths):
        raise ValueError(f"число рабочих шагов {counts} не совпало с длинами {list(lengths)}")


@torch.no_grad()
def execute_schedule(model, prompts: list[torch.Tensor], lengths: list[int], schedule: dict) -> dict:
    """Исполняет готовое расписание. Время шага — реальный проход модели."""
    slots = len(schedule["occupancy"][0])
    _check_schedule(schedule, lengths, slots)
    device = next(model.parameters()).device
    jobs = [Slot(prompt.to(device), need) for prompt, need in zip(prompts, lengths)]
    step_seconds: list[float] = []
    clock = 0.0

    for step_occ, step_pad, step_prefill in zip(schedule["occupancy"], schedule["padding"], schedule["prefill"]):
        prefills = []
        prefill_rows = []
        decodes = []
        decode_tokens = []
        for seat, request, is_pad, is_prefill in zip(range(slots), step_occ, step_pad, step_prefill):
            if request == -1:
                continue
            job = jobs[request]
            if is_prefill:
                prefills.append(job)
                prefill_rows.append(seat)
            else:
                if job.last_id is None or job.past is None:
                    raise RuntimeError("decode до prefill")
                decodes.append(job)
                decode_tokens.append(job.last_id)
        spent = 0.0
        if prefills:
            tokens, caches, elapsed = prefill_batch(model, [job.prompt for job in prefills])
            spent += elapsed
            for job, token, cache in zip(prefills, tokens, caches):
                job.past = cache
                job.last_id = token
                if job.produced < job.need:
                    job.tokens.append(token)
                    job.produced += 1
                    if job.first_time is None:
                        job.first_time = clock + spent
                    if job.produced >= job.need and job.finish_time is None:
                        job.finish_time = clock + spent
        if decodes:
            tokens, caches, elapsed = decode_batch(model, [job.past for job in decodes], decode_tokens)
            spent += elapsed
            for job, token, cache in zip(decodes, tokens, caches):
                job.past = cache
                job.last_id = token
                if job.produced < job.need:
                    job.tokens.append(token)
                    job.produced += 1
                    if job.first_time is None:
                        job.first_time = clock + spent
                    if job.produced >= job.need and job.finish_time is None:
                        job.finish_time = clock + spent
        clock += spent
        step_seconds.append(spent)

    useful = sum(lengths)
    ttft = [job.first_time for job in jobs]
    tpot = []
    for job in jobs:
        if job.need <= 1 or job.first_time is None or job.finish_time is None:
            tpot.append(None)
        else:
            tpot.append((job.finish_time - job.first_time) / (job.need - 1))
    return {
        "step_seconds": step_seconds,
        "ttft": ttft,
        "tpot": tpot,
        "throughput": useful / clock if clock else 0.0,
        "useful_tokens": useful,
        "total_seconds": clock,
        "occupancy": schedule["occupancy"],
        "padding": schedule["padding"],
        "prefill": schedule["prefill"],
    }


@torch.no_grad()
def benchmark_one_token(model, context: torch.Tensor) -> dict:
    """Время одного следующего токена при уже готовом контексте и время полного пересчёта той же длины."""
    device = next(model.parameters()).device
    context = context.to(device)
    if context.ndim == 1:
        context = context.view(1, -1)
    prefix = context[:, :-1]
    last = context[:, -1:]
    state = prime(model, prefix)
    sync()
    started = time.perf_counter()
    cached_out = model(last, past_key_values=state.past, use_cache=True)
    sync()
    cached_seconds = time.perf_counter() - started
    sync()
    started = time.perf_counter()
    full_out = model(context, use_cache=False)
    sync()
    full_seconds = time.perf_counter() - started
    cached_token = int(cached_out.logits[:, -1, :].argmax().item())
    full_token = int(full_out.logits[:, -1, :].argmax().item())
    if cached_token != full_token:
        raise RuntimeError("кэш и полный пересчёт разошлись в argmax")
    seq_len = context.shape[1]
    return {
        "length": seq_len,
        "cached_seconds": cached_seconds,
        "recompute_seconds": full_seconds,
        "cache_bytes": kv_cache_bytes(model.config, seq_len, 2 if cached_out.logits.dtype == torch.float16 else 4),
        "measured_bytes": cache_nbytes(cached_out.past_key_values),
    }


def repeat_ids(token_ids: torch.Tensor, length: int) -> torch.Tensor:
    flat = token_ids.view(-1).long()
    if flat.numel() == 0:
        raise ValueError("пустая последовательность")
    if flat.numel() >= length:
        return flat[:length]
    reps = (length + flat.numel() - 1) // flat.numel()
    return flat.repeat(reps)[:length]


@torch.no_grad()
def benchmark_lengths(model, token_ids: torch.Tensor, lengths: list[int], repeats: int = 3) -> list[dict]:
    device = next(model.parameters()).device
    if lengths:
        _ = benchmark_one_token(model, repeat_ids(token_ids, lengths[0]).to(device))
    rows = []
    for length in lengths:
        context = repeat_ids(token_ids, length).to(device)
        samples = [benchmark_one_token(model, context) for _ in range(max(1, repeats))]
        base = dict(samples[0])
        base["cached_seconds"] = statistics.median(item["cached_seconds"] for item in samples)
        base["recompute_seconds"] = statistics.median(item["recompute_seconds"] for item in samples)
        rows.append(base)
    return rows


def collect_linear_stats(model, input_ids: torch.Tensor, watch: set[str], max_tokens: int = 256) -> tuple[dict, dict]:
    means: dict[str, torch.Tensor] = {}
    samples: dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(name: str):
        def hook(module, args):
            incoming = args[0].detach()
            flat = incoming.reshape(-1, incoming.shape[-1])
            means[name] = flat.abs().mean(dim=0).float().cpu()
            if name in watch:
                samples[name] = flat[:max_tokens].float().cpu()

        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name != "lm_head" and not name.endswith(".lm_head"):
            hooks.append(module.register_forward_pre_hook(make_hook(name)))
    with torch.no_grad():
        model(input_ids.to(next(model.parameters()).device))
    for hook in hooks:
        hook.remove()
    return means, samples


def search_alpha(module, samples: torch.Tensor, act_mean: torch.Tensor, scales_fn: Callable, quant_fn: Callable, alphas, group_size: int) -> list[dict]:
    device = module.weight.device
    inputs = samples.to(device)
    with torch.no_grad():
        reference_out = nn.functional.linear(inputs, module.weight.detach().float())
        rows = []
        for alpha in alphas:
            scales = scales_fn(act_mean.to(device), float(alpha))
            quantized, _ = quant_fn(module.weight.detach(), scales, group_size)
            approx = nn.functional.linear(inputs, quantized.float())
            mse = (approx - reference_out).float().pow(2).mean().item()
            rows.append({"alpha": float(alpha), "mse": mse})
    return rows


def column_abs_error(weight: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
    return (weight.detach().float() - quantized.detach().float()).abs().mean(dim=0).cpu()


def quantize_transformer(model, means: dict, alpha: float, scales_fn: Callable, quant_fn: Callable, group_size: int):
    """Копия, у которой линейные слои блоков заменены псевдоквантованными весами. Память остаётся fp16/fp32."""
    clone = copy.deepcopy(model)
    rows = []
    with torch.no_grad():
        for name, module in clone.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if name == "lm_head" or name.endswith(".lm_head"):
                continue
            if name not in means:
                continue
            if module.weight.shape[1] % group_size != 0:
                continue
            scales = scales_fn(means[name].to(module.weight.device), float(alpha))
            quantized, info = quant_fn(module.weight.data, scales, group_size)
            module.weight.data.copy_(quantized)
            rows.append({"name": name, "fp16_bytes": module.weight.numel() * 2, **info})
    return clone, rows


def parameter_bytes(model, dtype_bytes: int = 2) -> int:
    seen: set[int] = set()
    total = 0
    for parameter in model.parameters():
        pointer = parameter.data_ptr()
        if pointer in seen:
            continue
        seen.add(pointer)
        total += parameter.numel() * dtype_bytes
    return total


def hypothetical_bytes(model, quant_rows: list[dict], dtype_bytes: int = 2) -> dict:
    total = parameter_bytes(model, dtype_bytes)
    saved = sum(row["fp16_bytes"] - row["bytes"] for row in quant_rows)
    return {"fp_bytes": total, "quant_bytes": total - saved, "quantized_tensors": len(quant_rows)}


@torch.no_grad()
def perplexity(model, batches: list[torch.Tensor]) -> float:
    total = 0.0
    count = 0
    for batch in batches:
        batch = batch.to(next(model.parameters()).device)
        logits = model(batch).logits[:, :-1, :].float()
        labels = batch[:, 1:]
        total += nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum").item()
        count += labels.numel()
    return math.exp(total / max(count, 1))


def perplexity_from_logits(logits: torch.Tensor, input_ids: torch.Tensor) -> float:
    shift_logits = logits[:, :-1, :].float()
    labels = input_ids[:, 1:].to(shift_logits.device)
    loss = nn.functional.cross_entropy(shift_logits.flatten(0, 1), labels.flatten(), reduction="mean").item()
    return math.exp(loss)


def _install_kv_quant(cache: DynamicCache, key_grouping: str, value_grouping: str, group_size: int, tail: int) -> None:
    for layer in cache.layers:
        original = layer.update

        def update(key_states, value_states, *args, _orig=original, _layer=layer, **kwargs):
            keys, values = _orig(key_states, value_states, *args, **kwargs)
            keys, key_info = quantize_kv(keys, key_grouping, group_size, tail)
            values, value_info = quantize_kv(values, value_grouping, group_size, tail)
            _layer.keys = keys
            _layer.values = values
            _layer.quant_info = (key_info, value_info)
            return keys, values

        layer.update = update


@torch.no_grad()
def forward_with_kv_scheme(model, input_ids: torch.Tensor, key_grouping: str | None, value_grouping: str | None, group_size: int, tail: int):
    input_ids = input_ids.to(next(model.parameters()).device)
    if key_grouping is None:
        out = model(input_ids, use_cache=True)
        return out.logits, out.past_key_values, None
    cache = DynamicCache(config=model.config)
    _install_kv_quant(cache, key_grouping, value_grouping, group_size, tail)
    out = model(input_ids, past_key_values=cache, use_cache=True)
    infos = []
    for layer in out.past_key_values.layers:
        if hasattr(layer, "quant_info"):
            infos.append(layer.quant_info)
    bytes_total = sum(item[0]["bytes"] + item[1]["bytes"] for item in infos)
    return out.logits, out.past_key_values, bytes_total


def logit_report(reference: torch.Tensor, approx: torch.Tensor) -> dict:
    left = reference[:, :-1, :].float()
    right = approx[:, :-1, :].float()
    log_left = torch.log_softmax(left, dim=-1)
    log_right = torch.log_softmax(right, dim=-1)
    probs = log_left.exp()
    kl = (probs * (log_left - log_right)).sum(dim=-1).mean().item()
    top1 = left.argmax(dim=-1).eq(right.argmax(dim=-1)).float().mean().item()
    return {"kl": kl, "top1": top1}


def cache_abs_map(past, layer_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    layer = past.layers[layer_index]
    keys = layer.keys[0, 0].float().abs().cpu()
    values = layer.values[0, 0].float().abs().cpu()
    return keys, values


def fit_batch(tokenizer, text: str, length: int, device) -> torch.Tensor:
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return repeat_ids(ids, length).view(1, -1).to(device)


def _trim_host_memory() -> None:
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def move(model, device: str):
    if model is not None:
        model.to(device)
    _trim_host_memory()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def cast_dtype(model, dtype):
    """Потензорная смена dtype на текущем устройстве без переноса всей модели в CPU RAM."""
    if next(model.parameters()).dtype == dtype:
        return model
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.data = parameter.data.to(dtype=dtype)
        for buf in model.buffers():
            if buf.is_floating_point():
                buf.data = buf.data.to(dtype=dtype)
    if getattr(model.config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()
    _trim_host_memory()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def cache_teacher_logits(teacher, batches: list[torch.Tensor]) -> list[torch.Tensor]:
    """Логиты учителя без последнего позиции, на CPU. Дальше учитель можно убрать с GPU."""
    cached = []
    teacher.eval()
    with torch.no_grad():
        for batch in batches:
            logits = teacher(batch.to(next(teacher.parameters()).device)).logits[:, :-1, :].float().cpu()
            cached.append(logits)
    return cached


def train_student(
    student,
    batches: list[torch.Tensor],
    steps: int,
    mode: str,
    teacher=None,
    teacher_logits: list[torch.Tensor] | None = None,
    lr: float = 1e-5,
) -> list[float]:
    """Короткий шаг. mode: ce или ce_kl.

    Веса остаются в том dtype, в каком пришли. На GPU это fp16 и 8-битный Adam:
    обычный Adam хранит моменты в fp32 и вместе со студентом занимает около 11 ГБ,
    после чего Colab перезапускает ядро. fp16-моменты без 8-бит на втором шаге дают nan.
    """
    if mode not in {"ce", "ce_kl"}:
        raise ValueError("mode: ce или ce_kl")
    if mode == "ce_kl" and teacher is None and teacher_logits is None:
        raise ValueError("для CE+KL нужен учитель или сохранённые логиты")
    device = next(student.parameters()).device
    student.train()
    student.config.use_cache = False
    if hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
    if teacher is not None:
        teacher.eval()
    params = [p for p in student.parameters() if p.requires_grad]
    if device.type == "cuda":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.0)
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    losses = []
    for step in range(steps):
        batch_index = step % len(batches)
        batch = batches[batch_index].to(device)
        cached = None if teacher_logits is None else teacher_logits[batch_index]
        optimizer.zero_grad(set_to_none=True)
        loss = _distill_loss(student, batch, mode, teacher, cached)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().float().cpu()))
        if step == 0 or (step + 1) % 8 == 0 or step + 1 == steps:
            print(f"  {mode} {step + 1}/{steps}  loss {losses[-1]:.3f}", flush=True)
    student.eval()
    student.config.use_cache = True
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return losses


def _distill_loss(student, batch: torch.Tensor, mode: str, teacher=None, teacher_logits: torch.Tensor | None = None) -> torch.Tensor:
    logits = student(batch).logits[:, :-1, :]
    labels = batch[:, 1:]
    loss = nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten())
    if mode == "ce_kl":
        if teacher_logits is None:
            with torch.no_grad():
                teacher_logits = teacher(batch).logits[:, :-1, :].float()
        else:
            teacher_logits = teacher_logits.to(device=logits.device, dtype=torch.float32)
        student_log = torch.log_softmax(logits.float(), dim=-1)
        teacher_prob = torch.softmax(teacher_logits, dim=-1)
        kl = (teacher_prob * (torch.log(teacher_prob.clamp_min(1e-8)) - student_log)).sum(dim=-1).mean()
        loss = loss + kl
    return loss


def load_causal(model_id: str, device, dtype, local_files_only: bool = False):
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": dtype, "attn_implementation": "eager", "low_cpu_mem_usage": True}
    if local_files_only:
        kwargs["local_files_only"] = True
    if str(device) != "cpu":
        kwargs["device_map"] = {"": str(device)}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if str(device) == "cpu":
        model.to(device)
    model.eval()
    model.config.use_cache = True
    gc.collect()
    return model


def load_pair(device: str | None = None):
    from transformers import AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    target = load_causal(TARGET_ID, device, dtype)
    draft = load_causal(DRAFT_ID, device, dtype)
    if target.config.vocab_size != draft.config.vocab_size:
        raise RuntimeError("у моделей разный словарь, драфтер так проверять нельзя")
    return tokenizer, target, draft


def tiny_qwen(seed: int = 0, layers: int = 2):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        use_sliding_window=False,
        tie_word_embeddings=False,
    )
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(config)
    model.config._attn_implementation = "eager"
    model.eval()
    return model
