"""Vulkan GatedDeltaNet recurrent step (delta rule) for T=1 decode."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np

_SHADER = Path(__file__).with_name("shaders") / "gdn_step.comp"
_SPV = _SHADER.with_suffix(".spv")


class VulkanGDNStep:
    """Persistent state `S[HV,DK,DV]`; one recurrent update per call.

    Phase J: input buffers, descriptor set and command buffer are created once
    (previously five buffers + a descriptor set were allocated per call).
    """

    def __init__(self, ctx, num_v_heads: int, key_dim: int, value_dim: int):
        self.ctx = ctx
        self.HV, self.DK, self.DV = num_v_heads, key_dim, value_dim
        if not _SPV.exists():
            subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_SHADER)], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
        self.spv = _SPV.read_bytes()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=8)
        nstate = self.HV * self.DK * self.DV
        self.state = ctx.create_buffer(data=np.zeros(nstate, np.float32).tobytes(),
                                       usage=0x20 | 0x2 | 0x4)
        self.params = ctx.create_buffer(
            data=np.array([self.HV, self.DK, self.DV, 0], np.uint32).tobytes(), usage=0x20 | 0x4)
        self.out = ctx.create_buffer(size=self.HV * self.DV * 4, usage=0x20 | 0x2 | 0x4)
        self.q_buf = ctx.create_buffer(size=self.HV * self.DK * 4, usage=0x20 | 0x4)
        self.k_buf = ctx.create_buffer(size=self.HV * self.DK * 4, usage=0x20 | 0x4)
        self.v_buf = ctx.create_buffer(size=self.HV * self.DV * 4, usage=0x20 | 0x4)
        self.dec_buf = ctx.create_buffer(size=self.HV * 4, usage=0x20 | 0x4)
        self.beta_buf = ctx.create_buffer(size=self.HV * 4, usage=0x20 | 0x4)
        self.dset = ctx.create_descriptor_set(
            self.pipeline,
            [self.state, self.q_buf, self.k_buf, self.v_buf,
             self.dec_buf, self.beta_buf, self.out, self.params])
        self.rec = ctx.create_recorder()
        self.rec.begin()
        self.rec.dispatch(self.pipeline, self.dset, (self.HV * self.DV + 63) // 64)
        self.rec.end()

    def step(self, q: np.ndarray, k: np.ndarray, v: np.ndarray,
             decay: np.ndarray, beta: np.ndarray) -> np.ndarray:
        ctx = self.ctx
        ctx.write_buffer(self.q_buf, np.ascontiguousarray(q, np.float32))
        ctx.write_buffer(self.k_buf, np.ascontiguousarray(k, np.float32))
        ctx.write_buffer(self.v_buf, np.ascontiguousarray(v, np.float32))
        ctx.write_buffer(self.dec_buf, np.ascontiguousarray(decay, np.float32))
        ctx.write_buffer(self.beta_buf, np.ascontiguousarray(beta, np.float32))
        self.rec.submit(wait=True)
        return np.frombuffer(ctx.read_buffer(self.out, self.HV * self.DV * 4), np.float32).copy()

    def reset(self):
        self.ctx.write_buffer(self.state, np.zeros(self.HV * self.DK * self.DV * 4, np.uint8))

    def read_state(self) -> np.ndarray:
        return np.frombuffer(self.ctx.read_buffer(self.state, self.HV * self.DK * self.DV * 4),
                             np.float32).reshape(self.HV, self.DK, self.DV).copy()
