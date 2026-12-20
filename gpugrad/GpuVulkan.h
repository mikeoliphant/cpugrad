// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// The Vulkan API, and loading it. A program built with gpugrad must start (and train on the CPU) on a machine without
// a Vulkan loader, so the loader isn't needed until the GPU is first used:
//   - Windows: vulkan-1.dll is delay-loaded (see CMakeLists.txt), and LoadVulkan() checks that it's there.
//   - Linux: libvulkan.so.1 isn't linked. gpugrad's Vulkan functions are pointers of the same names in the gpugrad
//     namespace, which LoadVulkan() fills from the library, so gpugrad's code calls them as usual.
//   - macOS: the loader is linked normally (untested platform).

#include <vulkan/vulkan.h>

#include "Platform.h"

#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <dlfcn.h>

#define GPUGRAD_VULKAN_RUNTIME_LOADED
#endif

// Every Vulkan function gpugrad calls. On Linux, a call to one that isn't listed here fails to link.
#define GPUGRAD_VULKAN_FUNCTIONS(X) \
	X(vkAllocateCommandBuffers) \
	X(vkAllocateDescriptorSets) \
	X(vkAllocateMemory) \
	X(vkBeginCommandBuffer) \
	X(vkBindBufferMemory) \
	X(vkCmdBindDescriptorSets) \
	X(vkCmdBindPipeline) \
	X(vkCmdCopyBuffer) \
	X(vkCmdDispatch) \
	X(vkCmdPipelineBarrier) \
	X(vkCmdPushConstants) \
	X(vkCmdResetQueryPool) \
	X(vkCmdWriteTimestamp) \
	X(vkCreateBuffer) \
	X(vkCreateCommandPool) \
	X(vkCreateComputePipelines) \
	X(vkCreateDescriptorPool) \
	X(vkCreateDescriptorSetLayout) \
	X(vkCreateDevice) \
	X(vkCreateFence) \
	X(vkCreateInstance) \
	X(vkCreatePipelineLayout) \
	X(vkCreateQueryPool) \
	X(vkCreateShaderModule) \
	X(vkDestroyBuffer) \
	X(vkDestroyCommandPool) \
	X(vkDestroyDescriptorPool) \
	X(vkDestroyDescriptorSetLayout) \
	X(vkDestroyDevice) \
	X(vkDestroyFence) \
	X(vkDestroyInstance) \
	X(vkDestroyPipeline) \
	X(vkDestroyPipelineLayout) \
	X(vkDestroyQueryPool) \
	X(vkDestroyShaderModule) \
	X(vkDeviceWaitIdle) \
	X(vkEndCommandBuffer) \
	X(vkEnumerateDeviceExtensionProperties) \
	X(vkEnumerateInstanceExtensionProperties) \
	X(vkEnumeratePhysicalDevices) \
	X(vkFreeCommandBuffers) \
	X(vkFreeMemory) \
	X(vkGetBufferMemoryRequirements) \
	X(vkGetDeviceQueue) \
	X(vkGetPhysicalDeviceMemoryProperties) \
	X(vkGetPhysicalDeviceProperties) \
	X(vkGetPhysicalDeviceProperties2) \
	X(vkGetPhysicalDeviceQueueFamilyProperties) \
	X(vkGetQueryPoolResults) \
	X(vkMapMemory) \
	X(vkQueueSubmit) \
	X(vkResetCommandBuffer) \
	X(vkResetFences) \
	X(vkUnmapMemory) \
	X(vkUpdateDescriptorSets) \
	X(vkWaitForFences)

namespace gpugrad
{
#ifdef GPUGRAD_VULKAN_RUNTIME_LOADED
#define GPUGRAD_DECLARE_VULKAN_FUNCTION(name) inline PFN_##name name = nullptr;
	GPUGRAD_VULKAN_FUNCTIONS(GPUGRAD_DECLARE_VULKAN_FUNCTION)
#undef GPUGRAD_DECLARE_VULKAN_FUNCTION

	// Opens the loader and fills the function pointers. Returns an error message, or an empty string.
	inline std::string OpenVulkanLoader()
	{
		void* library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);

		if (library == nullptr)
			library = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);

		if (library == nullptr)
			return "no Vulkan driver found (libvulkan.so.1 is missing): install the Vulkan loader (the libvulkan1 or vulkan-loader package)";

		// The loader exports every core function (the ones linking would use), so they're all looked up by name
		std::string missing;

#define GPUGRAD_LOAD_VULKAN_FUNCTION(name) \
		name = (PFN_##name)dlsym(library, #name); \
		\
		if ((name == nullptr) && missing.empty()) \
			missing = #name;

		GPUGRAD_VULKAN_FUNCTIONS(GPUGRAD_LOAD_VULKAN_FUNCTION)
#undef GPUGRAD_LOAD_VULKAN_FUNCTION

		if (!missing.empty())
			return "the Vulkan loader (libvulkan.so.1) is too old (it has no " + missing + "): update it";

		return std::string();
	}
#endif

	// Makes the Vulkan API usable, or throws if it isn't there (the caller may then carry on without the GPU). Call it
	// before the first Vulkan call; calling it again is cheap.
	inline void LoadVulkan()
	{
#if defined(_WIN32)
		if (LoadLibraryW(L"vulkan-1.dll") == nullptr)
			throw std::runtime_error("no Vulkan driver found (vulkan-1.dll is missing): install or update the GPU's driver");
#elif defined(GPUGRAD_VULKAN_RUNTIME_LOADED)
		// Opened once, and kept open for the life of the program
		static std::once_flag once;
		static std::string error;

		std::call_once(once, [] { error = OpenVulkanLoader(); });

		if (!error.empty())
			throw std::runtime_error(error);
#endif
	}
}
