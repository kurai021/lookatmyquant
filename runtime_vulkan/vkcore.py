"""Minimal Vulkan ctypes runtime: buffers, shaders, pipelines, descriptors, dispatch.

Read-only with respect to the host driver; no environment or system changes.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import struct
import threading
from pathlib import Path
from typing import Sequence

U32, U64, VOIDP = C.c_uint32, C.c_uint64, C.c_void_p

# VkAccessFlagBits / VkPipelineStageFlagBits used by host-visibility barriers.
VK_ACCESS_SHADER_READ = 0x20
VK_ACCESS_SHADER_WRITE = 0x40
VK_ACCESS_HOST_READ = 0x2000
VK_ACCESS_HOST_WRITE = 0x4000
VK_PIPELINE_STAGE_HOST = 0x4000
VK_PIPELINE_STAGE_COMPUTE = 0x800
VK_WHOLE_SIZE = 0xFFFFFFFFFFFFFFFF
VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6


def _S(name, fields):
    return type(name, (C.Structure,), {"_fields_": fields})


class VkError(RuntimeError):
    pass


_RESULT = {0: "VK_SUCCESS", -1: "VK_ERROR_OUT_OF_HOST_MEMORY", -2: "VK_ERROR_OUT_OF_DEVICE_MEMORY",
           -3: "VK_ERROR_INITIALIZATION_FAILED", -4: "VK_ERROR_DEVICE_LOST",
           -5: "VK_ERROR_MEMORY_MAP_FAILED", -9: "VK_ERROR_INCOMPATIBLE_DRIVER"}


def _check(result: int, what: str):
    if result != 0:
        raise VkError(f"{what}: {_RESULT.get(result, 'VK_RESULT_'+str(result))} ({result})")
    return result


class VulkanContext:
    """Owns a Vulkan instance, one logical device, one compute queue and all created resources."""

    def __init__(self, api_version: int = 0x40416B):
        self.lib = C.CDLL("/usr/lib/libvulkan.so.1")
        self._bind()
        ver = U32(0)
        _check(self.lib.vkEnumerateInstanceVersion(C.byref(ver)), "vkEnumerateInstanceVersion")
        self.api_version = ver.value
        App = _S("App", [("sType", U32), ("pNext", VOIDP), ("pApplicationName", C.c_char_p),
                         ("applicationVersion", U32), ("pEngineName", C.c_char_p),
                         ("engineVersion", U32), ("apiVersion", U32)])
        Inst = _S("Inst", [("sType", U32), ("pNext", VOIDP), ("flags", U32),
                           ("pApplicationInfo", VOIDP), ("enabledLayerCount", U32),
                           ("ppEnabledLayerNames", C.POINTER(C.c_char_p)),
                           ("enabledExtensionCount", U32), ("ppEnabledExtensionNames", C.POINTER(C.c_char_p))])
        app = App(); app.sType = 0; app.pApplicationName = b"lamq-vulkan"; app.apiVersion = self.api_version
        ci = Inst(); ci.sType = 1; ci.pApplicationInfo = C.cast(C.byref(app), VOIDP)
        self.instance = VOIDP()
        _check(self.lib.vkCreateInstance(C.byref(ci), None, C.byref(self.instance)), "vkCreateInstance")
        count = U32(0)
        _check(self.lib.vkEnumeratePhysicalDevices(self.instance, C.byref(count), None), "enumerate devices")
        devices = (VOIDP * count.value)()
        _check(self.lib.vkEnumeratePhysicalDevices(self.instance, C.byref(count), devices), "enumerate devices")
        self.physical = devices[0]
        QF = _S("QF", [("flags", U32), ("queueCount", U32), ("timestampValidBits", U32),
                       ("gran", U32 * 3)])
        qn = U32(0)
        self.lib.vkGetPhysicalDeviceQueueFamilyProperties(self.physical, C.byref(qn), None)
        qfs = (QF * qn.value)()
        self.lib.vkGetPhysicalDeviceQueueFamilyProperties(self.physical, C.byref(qn), qfs)
        self.queue_family = next(i for i, q in enumerate(qfs) if q.flags & 0x2)
        QC = _S("QC", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("queueFamilyIndex", U32),
                       ("queueCount", U32), ("pQueuePriorities", C.POINTER(C.c_float))])
        DC = _S("DC", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("queueCreateInfoCount", U32),
                       ("pQueueCreateInfos", C.POINTER(QC)), ("enabledLayerCount", U32),
                       ("ppEnabledLayerNames", C.POINTER(C.c_char_p)), ("enabledExtensionCount", U32),
                       ("ppEnabledExtensionNames", C.POINTER(C.c_char_p)), ("pEnabledFeatures", VOIDP)])
        prio = C.c_float(0.0)
        qci = QC(); qci.sType = 2; qci.queueFamilyIndex = self.queue_family; qci.queueCount = 1
        qci.pQueuePriorities = C.cast(C.byref(prio), C.POINTER(C.c_float))
        dci = DC(); dci.sType = 3; dci.queueCreateInfoCount = 1
        dci.pQueueCreateInfos = C.cast(C.byref(qci), C.POINTER(QC))
        self.device = VOIDP()
        _check(self._vk["create_device"](self.physical, C.byref(dci), None, C.byref(self.device)), "vkCreateDevice")
        self.queue = VOIDP()
        self.lib.vkGetDeviceQueue(self.device, self.queue_family, 0, C.byref(self.queue))
        self._select_memory_type()
        self._objects: list[tuple[str, object]] = []
        # Phase J §5/§6: one host lock for queue + command/descriptor pool ops,
        # resource counters for diagnostics, and a context-local pipeline cache
        # keyed by (shader digest, binding count, local size).
        self._lock = threading.RLock()
        self._stats = {"buffers": 0, "descriptor_sets": 0, "pipelines_created": 0,
                       "descriptor_pools": 0, "submissions": 0, "queue_waits": 0,
                       "cmd_resets": 0, "scratch_resizes": 0}
        self._pipeline_cache: dict[tuple, dict] = {}
        self._cmd_ended = False
        self._mapped_registry: dict[int, dict] = {}
        self._cmd_pool = self._create_command_pool()
        self._cmd = self._allocate_command_buffer()

    def _count(self, key: str, n: int = 1):
        self._stats[key] = self._stats.get(key, 0) + n

    def note_scratch_resize(self):
        self._count("scratch_resizes")

    def stats(self) -> dict:
        out = dict(self._stats)
        kinds: dict[str, int] = {}
        for kind, _ in self._objects:
            kinds[kind] = kinds.get(kind, 0) + 1
        out["objects_by_kind"] = kinds
        out["pipelines_cached"] = len(self._pipeline_cache)
        return out

    # ------------------------------------------------------------------ bindings
    def _bind(self):
        def bind(name, argtypes, restype=C.c_int):
            f = getattr(self.lib, name); f.argtypes = argtypes; f.restype = restype
            return f
        B = self._vk = {}
        B["create_device"] = bind("vkCreateDevice", [VOIDP, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["memory_props"] = bind("vkGetPhysicalDeviceMemoryProperties", [VOIDP, VOIDP], None)
        B["enumerate"] = bind("vkEnumeratePhysicalDevices", [VOIDP, C.POINTER(U32), C.POINTER(VOIDP)])
        B["qfp"] = bind("vkGetPhysicalDeviceQueueFamilyProperties", [VOIDP, C.POINTER(U32), VOIDP], None)
        B["get_queue"] = bind("vkGetDeviceQueue", [VOIDP, U32, U32, C.POINTER(VOIDP)], None)
        B["create_buffer"] = bind("vkCreateBuffer", [VOIDP, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["destroy_buffer"] = bind("vkDestroyBuffer", [VOIDP, VOIDP, VOIDP], None)
        B["buffer_req"] = bind("vkGetBufferMemoryRequirements", [VOIDP, VOIDP, VOIDP], None)
        B["alloc_mem"] = bind("vkAllocateMemory", [VOIDP, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["free_mem"] = bind("vkFreeMemory", [VOIDP, VOIDP, VOIDP], None)
        B["bind_mem"] = bind("vkBindBufferMemory", [VOIDP, VOIDP, VOIDP, U64])
        B["map"] = bind("vkMapMemory", [VOIDP, VOIDP, U64, U64, U32, C.POINTER(VOIDP)])
        B["unmap"] = bind("vkUnmapMemory", [VOIDP, VOIDP], None)
        B["create_module"] = bind("vkCreateShaderModule", [VOIDP, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["destroy_module"] = bind("vkDestroyShaderModule", [VOIDP, VOIDP, VOIDP], None)
        B["create_dsl"] = bind("vkCreateDescriptorSetLayout", [VOIDP, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["destroy_dsl"] = bind("vkDestroyDescriptorSetLayout", [VOIDP, VOIDP, VOIDP], None)
        B["create_pl"] = bind("vkCreatePipelineLayout", [VOIDP, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["destroy_pl"] = bind("vkDestroyPipelineLayout", [VOIDP, VOIDP, VOIDP], None)
        B["create_pipe"] = bind("vkCreateComputePipelines", [VOIDP, VOIDP, U32, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["destroy_pipe"] = bind("vkDestroyPipeline", [VOIDP, VOIDP, VOIDP], None)
        B["create_pool"] = bind("vkCreateDescriptorPool", [VOIDP, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["destroy_pool"] = bind("vkDestroyDescriptorPool", [VOIDP, VOIDP, VOIDP], None)
        B["alloc_sets"] = bind("vkAllocateDescriptorSets", [VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["update_sets"] = bind("vkUpdateDescriptorSets", [VOIDP, U32, VOIDP, U32, VOIDP], None)
        B["create_cpool"] = bind("vkCreateCommandPool", [VOIDP, VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["destroy_cpool"] = bind("vkDestroyCommandPool", [VOIDP, VOIDP, VOIDP], None)
        B["alloc_cmds"] = bind("vkAllocateCommandBuffers", [VOIDP, VOIDP, C.POINTER(VOIDP)])
        B["begin_cmd"] = bind("vkBeginCommandBuffer", [VOIDP, VOIDP])
        B["end_cmd"] = bind("vkEndCommandBuffer", [VOIDP])
        B["reset_cmd"] = bind("vkResetCommandBuffer", [VOIDP, U32])
        B["bind_pipe"] = bind("vkCmdBindPipeline", [VOIDP, U32, VOIDP], None)
        B["bind_sets"] = bind("vkCmdBindDescriptorSets", [VOIDP, U32, VOIDP, U32, U32, VOIDP, U32, VOIDP], None)
        B["dispatch"] = bind("vkCmdDispatch", [VOIDP, U32, U32, U32], None)
        B["barrier"] = bind("vkCmdPipelineBarrier",
                            [VOIDP, U32, U32, U32, U32, VOIDP, U32, VOIDP, U32, VOIDP], None)
        B["copy_buffer"] = bind("vkCmdCopyBuffer", [VOIDP, VOIDP, VOIDP, U32, VOIDP], None)
        B["submit"] = bind("vkQueueSubmit", [VOIDP, U32, VOIDP, VOIDP])
        B["wait"] = bind("vkQueueWaitIdle", [VOIDP])
        B["flush_mem"] = bind("vkFlushMappedMemoryRanges", [VOIDP, U32, VOIDP])
        B["invalidate_mem"] = bind("vkInvalidateMappedMemoryRanges", [VOIDP, U32, VOIDP])

    def _select_memory_type(self):
        MT = _S("MT", [("propertyFlags", U32), ("heapIndex", U32)])
        MH = _S("MH", [("size", U64), ("flags", U32)])
        MP = _S("MP", [("memoryTypeCount", U32), ("memoryTypes", MT * 32),
                       ("memoryHeapCount", U32), ("memoryHeaps", MH * 16)])
        mp = MP(); self._vk["memory_props"](self.physical, C.byref(mp))
        self.memory_types = []
        for i in range(mp.memoryTypeCount):
            t = mp.memoryTypes[i]
            self.memory_types.append({"index": i, "heap": t.heapIndex, "flags": t.propertyFlags})
        # device-local + host-visible + host-coherent, prefer non-host-cached to reduce alias effects
        candidates = [t for t in self.memory_types if (t["flags"] & 0x7) == 0x7]
        self.memory_type = (candidates[0] if candidates else
                            next(t for t in self.memory_types if t["flags"] & 0x2))["index"]
        # Phase J §1: host-coherency of the selected type decides whether
        # flush/invalidate range calls are required around host accesses.
        _chosen = next(t for t in self.memory_types if t["index"] == self.memory_type)
        self._host_coherent = bool(_chosen["flags"] & 0x4)

    # ------------------------------------------------------------------ structs
    def _buffer_create_info(self, size, usage):
        BC = _S("BC", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("size", U64), ("usage", U32),
                       ("sharingMode", U32), ("queueFamilyIndexCount", U32), ("pQueueFamilyIndices", C.POINTER(U32))])
        bc = BC(); bc.sType = 12; bc.size = size; bc.usage = usage
        return bc

    def create_buffer(self, data=None, size=None, usage=0x20 | 0x4 | 0x2):
        n = (data.nbytes if hasattr(data, "nbytes") else len(data)) if data is not None else size
        if n == 0:
            raise ValueError("empty buffer")
        bc = self._buffer_create_info(n, usage)
        buf = VOIDP()
        _check(self._vk["create_buffer"](self.device, C.byref(bc), None, C.byref(buf)), "vkCreateBuffer")
        MR = _S("MR", [("size", U64), ("alignment", U64), ("memoryTypeBits", U32)])
        mr = MR(); self._vk["buffer_req"](self.device, buf, C.byref(mr))
        AI = _S("AI", [("sType", U32), ("pNext", VOIDP), ("allocationSize", U64), ("memoryTypeIndex", U32)])
        ai = AI(); ai.sType = 5; ai.allocationSize = mr.size; ai.memoryTypeIndex = self.memory_type
        mem = VOIDP()
        _check(self._vk["alloc_mem"](self.device, C.byref(ai), None, C.byref(mem)), "vkAllocateMemory")
        _check(self._vk["bind_mem"](self.device, buf, mem, 0), "vkBindBufferMemory")
        obj = {"buffer": buf, "memory": mem, "size": n, "alignment": mr.alignment,
               "mapped": None, "alloc_size": int(mr.size), "mapped_size": 0}
        self._objects.append(("buffer", obj))
        self._count("buffers")
        if data is not None:
            self.write_buffer(obj, data)
        return obj

    def write_buffer(self, obj, data):
        # Phase J: contiguous ndarrays are copied straight from their buffer
        # (no intermediate bytes copy); other inputs keep the bytes path.
        src = None
        nbytes = None
        if hasattr(data, "ctypes") and hasattr(data, "dtype") and hasattr(data, "flags"):
            if data.flags.c_contiguous:
                nbytes = data.nbytes
                src = C.c_void_p(data.ctypes.data)
            else:
                data = data.tobytes()
        if src is None:
            if isinstance(data, memoryview):
                data = data.tobytes()
            data = bytes(data)
            nbytes = len(data)
            src = data
        if nbytes > obj["size"]:
            raise ValueError("data larger than buffer")
        if obj.get("mapped") is not None:
            mapped = C.c_void_p(obj["mapped"])
        else:
            mapped = self._map_whole(obj)
        C.memmove(mapped, src, nbytes)
        if not self._host_coherent:
            self._flush_range(obj, 0, nbytes)
        # Do not unmap large allocations: Borealis segfaults on vkUnmapMemory for big mappings.
        if obj["size"] <= (1 << 20):
            self._vk["unmap"](self.device, obj["memory"])
            obj["mapped_size"] = 0
        else:
            obj["mapped"] = mapped.value
            obj["mapped_size"] = obj["alloc_size"]
            self._mapped_registry[mapped.value] = obj
        return obj

    def _map_whole(self, obj):
        """Map the entire allocation from offset 0 (VK_WHOLE_SIZE).

        Every mapping in this runtime starts at offset 0, so mapping the
        whole allocation keeps flush/invalidate ranges (also whole-size
        from offset 0) exactly within the mapped range and reaching the
        allocation end, satisfying nonCoherentAtomSize alignment.
        """
        mapped = VOIDP()
        _check(self._vk["map"](self.device, obj["memory"], 0, VK_WHOLE_SIZE, 0,
                               C.byref(mapped)), "vkMapMemory")
        return mapped

    def _mapped_range(self, obj):
        # Whole-allocation range at offset 0: offset 0 is always aligned to
        # nonCoherentAtomSize and VK_WHOLE_SIZE reaches the end of the
        # current mapping, which _map_whole makes the whole allocation
        # (mapped_size == alloc_size whenever mapped), satisfying the
        # alignment rule without querying the limit.
        MRG = _S("MRG", [("sType", U32), ("pNext", VOIDP), ("memory", VOIDP),
                         ("offset", U64), ("size", U64)])
        r = MRG(); r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE
        r.memory = obj["memory"]; r.offset = 0; r.size = VK_WHOLE_SIZE
        return r

    def _flush_range(self, obj, offset: int = 0, size: int | None = None):
        if self._host_coherent:
            return
        r = self._mapped_range(obj)
        _check(self._vk["flush_mem"](self.device, 1, C.byref(r)), "vkFlushMappedMemoryRanges")

    def invalidate_obj(self, obj, size: int | None = None):
        """Make GPU writes visible to host reads on non-coherent memory (no-op if coherent)."""
        if self._host_coherent:
            return
        r = self._mapped_range(obj)
        _check(self._vk["invalidate_mem"](self.device, 1, C.byref(r)), "vkInvalidateMappedMemoryRanges")

    def read_buffer(self, obj, size=None):
        n = obj["size"] if size is None else size
        if obj.get("mapped") is not None:
            self.invalidate_obj(obj, n)
            return C.string_at(C.c_void_p(obj["mapped"]), n)
        mapped = self._map_whole(obj)
        self.invalidate_obj(obj, n)
        out = C.string_at(mapped, n)
        if n <= (1 << 20):
            self._vk["unmap"](self.device, obj["memory"])
        else:
            # Remember large mappings: Borealis permits one mapping per
            # allocation, so re-mapping on the next read fails (Phase J).
            obj["mapped"] = mapped.value
            obj["mapped_size"] = obj["alloc_size"]
            self._mapped_registry[mapped.value] = obj
        return out

    # ------------------------------------------------------------------ pipelines
    def create_pipeline(self, spv: bytes, binding_count: int, local_size_x: int = 64):
        # Phase J §6: context-local reuse for identical shader+configuration.
        key = (hashlib.sha1(bytes(spv)).digest(), binding_count, int(local_size_x))
        with self._lock:
            cached = self._pipeline_cache.get(key)
            if cached is not None:
                return cached
            obj = self._create_pipeline_uncached(spv, binding_count, local_size_x)
            self._pipeline_cache[key] = obj
            self._count("pipelines_created")
            return obj

    def _create_pipeline_uncached(self, spv: bytes, binding_count: int, local_size_x: int = 64):
        SM = _S("SM", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("codeSize", C.c_size_t),
                       ("pCode", C.POINTER(U32))])
        words = (U32 * (len(spv) // 4)).from_buffer_copy(spv)
        sm = SM(); sm.sType = 16; sm.codeSize = len(spv); sm.pCode = C.cast(words, C.POINTER(U32))
        mod = VOIDP()
        _check(self._vk["create_module"](self.device, C.byref(sm), None, C.byref(mod)), "vkCreateShaderModule")
        B = _S("B", [("binding", U32), ("descriptorType", U32), ("descriptorCount", U32),
                     ("stageFlags", U32), ("pImmutableSamplers", VOIDP)])
        DSL = _S("DSL", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("bindingCount", U32),
                         ("pBindings", C.POINTER(B))])
        binds = (B * binding_count)()
        for i in range(binding_count):
            binds[i].binding = i; binds[i].descriptorType = 7
            binds[i].descriptorCount = 1; binds[i].stageFlags = 0x20
        dsci = DSL(); dsci.sType = 32; dsci.bindingCount = binding_count
        dsci.pBindings = C.cast(binds, C.POINTER(B))
        dsl = VOIDP()
        _check(self._vk["create_dsl"](self.device, C.byref(dsci), None, C.byref(dsl)), "vkCreateDescriptorSetLayout")
        PL = _S("PL", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("setLayoutCount", U32),
                       ("pSetLayouts", C.POINTER(VOIDP)), ("pushConstantRangeCount", U32),
                       ("pPushConstantRanges", VOIDP)])
        layouts = (VOIDP * 1)(dsl)
        plci = PL(); plci.sType = 30; plci.setLayoutCount = 1
        plci.pSetLayouts = C.cast(layouts, C.POINTER(VOIDP))
        layout = VOIDP()
        _check(self._vk["create_pl"](self.device, C.byref(plci), None, C.byref(layout)), "vkCreatePipelineLayout")
        ST = _S("ST", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("stage", U32), ("module", VOIDP),
                       ("pName", C.c_char_p), ("pSpecializationInfo", VOIDP)])
        PC = _S("PC", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("stage", ST), ("layout", VOIDP),
                       ("basePipelineHandle", VOIDP), ("basePipelineIndex", C.c_int32)])
        st = ST(); st.sType = 2; st.stage = 0x20; st.module = mod; st.pName = b"main"
        pci = PC(); pci.sType = 29; pci.stage = st; pci.layout = layout
        pipe = VOIDP()
        _check(self._vk["create_pipe"](self.device, None, 1, C.byref(pci), None, C.byref(pipe)),
               "vkCreateComputePipelines")
        pool = self._create_descriptor_pool(binding_count)
        obj = {"module": mod, "dsl": dsl, "layout": layout, "pipeline": pipe,
               "pool": pool, "bindings": binding_count, "lxs": local_size_x}
        self._objects.append(("pipeline", obj))
        return obj

    def _create_descriptor_pool(self, count):
        PS = _S("PS", [("descriptorType", U32), ("descriptorCount", U32)])
        DP = _S("DP", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("maxSets", U32),
                       ("poolSizeCount", U32), ("pPoolSizes", C.POINTER(PS))])
        ps = PS(); ps.descriptorType = 7; ps.descriptorCount = count * 4096
        dp = DP(); dp.sType = 33; dp.maxSets = 4096; dp.poolSizeCount = 1
        dp.pPoolSizes = C.cast(C.byref(ps), C.POINTER(PS))
        pool = VOIDP()
        _check(self._vk["create_pool"](self.device, C.byref(dp), None, C.byref(pool)), "vkCreateDescriptorPool")
        self._count("descriptor_pools")
        return pool

    def create_descriptor_set(self, pipeline, buffers):
        DAL = _S("DAL", [("sType", U32), ("pNext", VOIDP), ("descriptorPool", VOIDP),
                         ("descriptorSetCount", U32), ("pSetLayouts", C.POINTER(VOIDP))])
        BI = _S("BI", [("buffer", VOIDP), ("offset", U64), ("range", U64)])
        W = _S("W", [("sType", U32), ("pNext", VOIDP), ("dstSet", VOIDP), ("dstBinding", U32),
                     ("dstArrayElement", U32), ("descriptorCount", U32), ("descriptorType", U32),
                     ("pImageInfo", VOIDP), ("pBufferInfo", C.POINTER(BI)), ("pTexelBufferView", VOIDP)])
        layouts = (VOIDP * 1)(pipeline["dsl"])
        dai = DAL(); dai.sType = 34; dai.descriptorPool = pipeline["pool"]; dai.descriptorSetCount = 1
        dai.pSetLayouts = C.cast(layouts, C.POINTER(VOIDP))
        dset = VOIDP()
        with self._lock:
            _check(self._vk["alloc_sets"](self.device, C.byref(dai), C.byref(dset)), "vkAllocateDescriptorSets")
            self._count("descriptor_sets")
            infos = (BI * len(buffers))()
            writes = (W * len(buffers))()
            for i, b in enumerate(buffers):
                infos[i].buffer = b["buffer"]; infos[i].offset = 0; infos[i].range = 0xFFFFFFFFFFFFFFFF
                writes[i].sType = 35; writes[i].dstSet = dset; writes[i].dstBinding = i
                writes[i].descriptorCount = 1; writes[i].descriptorType = 7
                writes[i].pBufferInfo = C.cast(C.byref(infos[i]), C.POINTER(BI))
            self._vk["update_sets"](self.device, len(buffers), C.cast(writes, C.POINTER(W)), 0, None)
        return dset

    def update_descriptor_set(self, dset, buffers):
        """Rebind an existing set to (possibly new) buffers, e.g. after cache growth."""
        BI = _S("BI", [("buffer", VOIDP), ("offset", U64), ("range", U64)])
        W = _S("W", [("sType", U32), ("pNext", VOIDP), ("dstSet", VOIDP), ("dstBinding", U32),
                     ("descriptorCount", U32), ("descriptorType", U32),
                     ("pImageInfo", VOIDP), ("pBufferInfo", C.POINTER(BI)), ("pTexelBufferView", VOIDP)])
        with self._lock:
            infos = (BI * len(buffers))()
            writes = (W * len(buffers))()
            for i, b in enumerate(buffers):
                infos[i].buffer = b["buffer"]; infos[i].offset = 0; infos[i].range = 0xFFFFFFFFFFFFFFFF
                writes[i].sType = 35; writes[i].dstSet = dset; writes[i].dstBinding = i
                writes[i].descriptorCount = 1; writes[i].descriptorType = 7
                writes[i].pBufferInfo = C.cast(C.byref(infos[i]), C.POINTER(BI))
            self._vk["update_sets"](self.device, len(buffers), C.cast(writes, C.POINTER(W)), 0, None)

    # ------------------------------------------------------------------ command / dispatch
    def _create_command_pool(self):
        CP = _S("CP", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("queueFamilyIndex", U32)])
        # VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT (0x2): required for
        # vkResetCommandBuffer and for implicit reset in vkBeginCommandBuffer.
        cp = CP(); cp.sType = 39; cp.flags = 0x2; cp.queueFamilyIndex = self.queue_family
        pool = VOIDP()
        _check(self._vk["create_cpool"](self.device, C.byref(cp), None, C.byref(pool)), "vkCreateCommandPool")
        return pool

    def _allocate_command_buffer(self):
        CA = _S("CA", [("sType", U32), ("pNext", VOIDP), ("commandPool", VOIDP), ("level", U32),
                       ("commandBufferCount", U32)])
        ca = CA(); ca.sType = 40; ca.commandPool = self._cmd_pool; ca.level = 0; ca.commandBufferCount = 1
        cmd = VOIDP()
        with self._lock:
            _check(self._vk["alloc_cmds"](self.device, C.byref(ca), C.byref(cmd)), "vkAllocateCommandBuffers")
        return cmd

    def _submit_cmd(self, cmd, wait: bool = True):
        """Submit one command buffer on the shared queue (host-synchronized)."""
        SI = _S("SI", [("sType", U32), ("pNext", VOIDP), ("waitSemaphoreCount", U32), ("pWaitSemaphores", VOIDP),
                       ("pWaitDstStageMask", VOIDP), ("commandBufferCount", U32),
                       ("pCommandBuffers", C.POINTER(VOIDP)),
                       ("signalSemaphoreCount", U32), ("pSignalSemaphores", VOIDP)])
        cbs = (VOIDP * 1)(cmd)
        si = SI(); si.sType = 4; si.commandBufferCount = 1
        si.pCommandBuffers = C.cast(cbs, C.POINTER(VOIDP))
        with self._lock:
            _check(self._vk["submit"](self.queue, 1, C.byref(si), VOIDP()), "vkQueueSubmit")
            self._count("submissions")
            if wait:
                _check(self._vk["wait"](self.queue), "vkQueueWaitIdle")
                self._count("queue_waits")

    def dispatch(self, pipeline, descriptor_set, groups_x: int, groups_y: int = 1, groups_z: int = 1):
        BG = _S("BG", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("pInheritanceInfo", VOIDP)])
        bg = BG(); bg.sType = 42
        with self._lock:
            if self._cmd_ended:
                _check(self._vk["reset_cmd"](self._cmd, 0), "vkResetCommandBuffer")
                self._count("cmd_resets")
                self._cmd_ended = False
            _check(self._vk["begin_cmd"](self._cmd, C.byref(bg)), "vkBeginCommandBuffer")
            self._vk["bind_pipe"](self._cmd, 1, pipeline["pipeline"])
            sets = (VOIDP * 1)(descriptor_set)
            self._vk["bind_sets"](self._cmd, 1, pipeline["layout"], 0, 1,
                                  C.cast(sets, C.POINTER(VOIDP)), 0, None)
            self._vk["dispatch"](self._cmd, groups_x, groups_y, groups_z)
            self._barrier_cmd(self._cmd)  # shader writes -> host reads (Phase J §1)
            _check(self._vk["end_cmd"](self._cmd), "vkEndCommandBuffer")
            self._cmd_ended = True
        self._submit_cmd(self._cmd, wait=True)

    # ------------------------------------------------------------------ persistent resources
    def map_buffer(self, obj) -> int:
        """Map a buffer once and return the host pointer (small buffers only)."""
        if obj.get("mapped") is not None:
            return obj["mapped"]
        if obj["size"] > (1 << 20):
            raise ValueError("persistent mapping limited to buffers <= 1 MiB")
        mapped = self._map_whole(obj)
        obj["mapped"] = mapped.value
        obj["mapped_size"] = obj["alloc_size"]
        self._mapped_registry[mapped.value] = obj
        return obj["mapped"]

    def _barrier_cmd(self, cmd):
        """Compute barrier whose destination includes HOST (shader writes -> host reads)."""
        MB = _S("MB", [("sType", U32), ("pNext", VOIDP),
                       ("srcAccessMask", U32), ("dstAccessMask", U32)])
        mb = MB(); mb.sType = 46
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE
        mb.dstAccessMask = VK_ACCESS_SHADER_READ | VK_ACCESS_SHADER_WRITE | VK_ACCESS_HOST_READ
        self._vk["barrier"](cmd, VK_PIPELINE_STAGE_COMPUTE,
                            VK_PIPELINE_STAGE_COMPUTE | VK_PIPELINE_STAGE_HOST,
                            0, 1, C.byref(mb), 0, None, 0, None)

    def write_mapped(self, ptr: int, data, size: int | None = None):
        if isinstance(data, memoryview):
            data = data.tobytes()
        data = bytes(data)
        n = len(data) if size is None else size
        C.memmove(C.c_void_p(ptr), data, n)
        if not self._host_coherent:
            obj = self._mapped_registry.get(ptr)
            if obj is not None:
                self._flush_range(obj, 0, n)

    def begin_record(self):
        BG = _S("BG", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("pInheritanceInfo", VOIDP)])
        bg = BG(); bg.sType = 42
        with self._lock:
            if self._cmd_ended:
                _check(self._vk["reset_cmd"](self._cmd, 0), "vkResetCommandBuffer")
                self._count("cmd_resets")
                self._cmd_ended = False
            _check(self._vk["begin_cmd"](self._cmd, C.byref(bg)), "vkBeginCommandBuffer")

    def record_dispatch(self, pipeline, descriptor_set, groups_x: int):
        self._vk["bind_pipe"](self._cmd, 1, pipeline["pipeline"])
        sets = (VOIDP * 1)(descriptor_set)
        self._vk["bind_sets"](self._cmd, 1, pipeline["layout"], 0, 1,
                              C.cast(sets, C.POINTER(VOIDP)), 0, None)
        self._vk["dispatch"](self._cmd, groups_x, 1, 1)

    def record_barrier(self):
        self._barrier_cmd(self._cmd)

    def end_recorded(self):
        _check(self._vk["end_cmd"](self._cmd), "vkEndCommandBuffer")
        self._cmd_ended = True

    def submit_recorded(self, wait: bool = True):
        self._submit_cmd(self._cmd, wait=wait)

    def create_recorder(self):
        return CommandRecorder(self, self._allocate_command_buffer())

    def close(self):
        # Process-lifetime teardown; large mapped allocations are intentionally left to driver cleanup.
        pass


class CommandRecorder:
    """Dedicated command buffer so persistent pipelines cannot overwrite each other."""

    def __init__(self, ctx: VulkanContext, cmd):
        self.ctx = ctx
        self.cmd = cmd
        self.ended = False

    def reset(self):
        # Only valid once the buffer is no longer pending (all our submits wait).
        with self.ctx._lock:
            _check(self.ctx._vk["reset_cmd"](self.cmd, 0), "vkResetCommandBuffer")
            self.ctx._count("cmd_resets")
        self.ended = False

    def begin(self):
        BG = _S("BGR", [("sType", U32), ("pNext", VOIDP), ("flags", U32), ("pInheritanceInfo", VOIDP)])
        bg = BG(); bg.sType = 42
        _check(self.ctx._vk["begin_cmd"](self.cmd, C.byref(bg)), "vkBeginCommandBuffer")

    def dispatch(self, pipeline, descriptor_set, groups_x, groups_y=1, groups_z=1):
        self.ctx._vk["bind_pipe"](self.cmd, 1, pipeline["pipeline"])
        sets = (VOIDP * 1)(descriptor_set)
        self.ctx._vk["bind_sets"](self.cmd, 1, pipeline["layout"], 0, 1,
                                  C.cast(sets, C.POINTER(VOIDP)), 0, None)
        self.ctx._vk["dispatch"](self.cmd, groups_x, groups_y, groups_z)

    def copy(self, src, dst, size: int, src_off: int = 0, dst_off: int = 0):
        BC = _S("BCP", [("srcOffset", U64), ("dstOffset", U64), ("size", U64)])
        c = BC(); c.srcOffset = src_off; c.dstOffset = dst_off; c.size = size
        self.ctx._vk["copy_buffer"](self.cmd, src["buffer"], dst["buffer"], 1, C.byref(c))

    def barrier(self):
        self.ctx._barrier_cmd(self.cmd)

    def end(self):
        _check(self.ctx._vk["end_cmd"](self.cmd), "vkEndCommandBuffer")
        self.ended = True

    def submit(self, wait=True):
        if not self.ended:
            self.end()
        self.ctx._submit_cmd(self.cmd, wait=wait)
