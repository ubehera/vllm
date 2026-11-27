# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Waiting for an `AsyncOutput` D2H copy must sleep, not spin.

`AsyncOutput.get_output()` runs on the worker's output-copy thread and waits
there for the copy stream. `torch.Event(blocking=True)` ignores `blocking`, so
that wait busy-polls the CUDA driver: one core at 100% on every rank that
returns outputs, for as long as a request is running. `torch.cuda.Event`
honors the flag and sleeps.
"""

import dataclasses
import time

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.async_utils import AsyncOutput, new_d2h_stream
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA streams"
)

# The copy must stay in flight long enough for CPU time to mean something.
MIN_WAIT_S = 0.25


def _device() -> torch.device:
    return torch.device("cuda", torch.accelerator.current_device_index())


def _sampled(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    sampled = torch.tensor([[1], [2]], device=device)
    num_sampled = torch.ones(2, dtype=torch.int32, device=device)
    return sampled, num_sampled


def _sampler_output(sampled, num_sampled):
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kw: dict = {name: None for name in fields}
    kw["sampled_token_ids"] = sampled
    if "num_sampled" in fields:
        kw["num_sampled"] = num_sampled
    if "num_rejected" in fields:
        kw["num_rejected"] = torch.zeros_like(num_sampled)
    return SamplerOutput(**kw)


def _async_output(sampled: torch.Tensor, num_sampled: torch.Tensor) -> AsyncOutput:
    return AsyncOutput(
        ModelRunnerOutput(req_ids=["a", "b"]),
        _sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=torch.cuda.current_stream(sampled.device),
        copy_stream=new_d2h_stream(sampled.device),
        check_ep_fault=False,
        pending_aux_output=None,
    )


def test_copy_event_and_stream_honor_blocking():
    device = _device()
    out = _async_output(*_sampled(device))
    assert isinstance(out.copy_event, torch.cuda.Event)
    assert isinstance(new_d2h_stream(device), torch.cuda.Stream)
    assert out.get_output().sampled_token_ids == [[1], [2]]


def test_get_output_sleeps_while_the_copy_is_in_flight():
    device = _device()
    # Built first: creating a tensor from host data waits for the main stream.
    sampled, num_sampled = _sampled(device)
    a = torch.randn(4096, 4096, device=device)
    a /= a.norm()
    torch.accelerator.synchronize()

    wall = cpu = 0.0
    for matmuls in (16, 64, 256, 1024):
        # Queue main-stream work; the copy stream waits behind it.
        x = a
        for _ in range(matmuls):
            x = x @ a
        out = _async_output(sampled, num_sampled)
        wall_start, cpu_start = time.perf_counter(), time.thread_time()
        out.get_output()
        wall = time.perf_counter() - wall_start
        cpu = time.thread_time() - cpu_start
        torch.accelerator.synchronize()
        if wall >= MIN_WAIT_S:
            break

    print(f"waited {wall:.3f} s using {cpu:.3f} s of CPU ({cpu / wall:.0%})")
    assert wall >= MIN_WAIT_S, f"copy finished in {wall:.3f} s; nothing to measure"
    assert cpu < 0.5 * wall, (
        f"get_output() used {cpu:.3f} s of CPU while waiting {wall:.3f} s "
        f"({cpu / wall:.0%}): the copy event is busy-polling"
    )


def test_d2h_stream_works_with_generic_streams_and_events():
    """Spec-decode callers pair the D2H stream with `torch.accelerator` streams
    and `torch.Event`."""
    device = _device()
    copy_stream = new_d2h_stream(device)
    x = torch.arange(8, device=device)
    event = torch.Event(blocking=True)

    current_stream = torch.accelerator.current_stream(device)
    copy_stream.wait_stream(current_stream)
    with async_utils.stream(copy_stream, current_stream):
        copied = async_utils.async_copy_to_np(x)
        x.record_stream(copy_stream)
        event.record()
    event.synchronize()

    assert copied.tolist() == list(range(8))
