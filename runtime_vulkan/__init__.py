"""Experimental Vulkan compute backend for LookAtMyQuant Qwen4 (text-only research path)."""
from .vkcore import VulkanContext
from .gemv import VulkanTrellisGEMV, VulkanLMGEMV
from .rht import VulkanFWHT
from .linear import VulkanPackedLinear
from .moe import VulkanExpert, VulkanMoE, VulkanMoEExperts
from .persistent import PersistentPackedLinear
from .extra import VulkanDenseGEMV, VulkanBlock16RHT, VulkanNVFP4GEMV
from .gdn import VulkanGDNStep
from .head import VulkanLMHeadStaged
from .embedding import VulkanEmbedding
from .qsa import VulkanQSARank
from .attention import VulkanQSAAttention
from .kvcache import VulkanKVCache
from .norm import VulkanRMSNorm
from .attn_flow import install_attention_bridge, bind_cache, remove_attention_bridge
from .integration import VulkanModelBridge

__all__ = ["VulkanContext", "VulkanTrellisGEMV", "VulkanLMGEMV", "VulkanFWHT",
           "VulkanPackedLinear", "VulkanExpert", "VulkanMoE", "VulkanMoEExperts", "PersistentPackedLinear",
           "VulkanDenseGEMV", "VulkanBlock16RHT", "VulkanNVFP4GEMV", "VulkanGDNStep",
           "VulkanModelBridge"]
