// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// The Vulkan API, and loading it. A program built with gpugrad must start (and train on the CPU) on a machine without
// a Vulkan loader, so the loader isn't needed until the GPU is first used:
//   - Windows: vulkan-1.dll is delay-loaded (see CMakeLists.txt), and LoadVulkan() checks that it's there.
//   - Linux and macOS: nothing Vulkan is linked. gpugrad's Vulkan functions are pointers of the same names in the
//     gpugrad namespace, which LoadVulkan() fills from the first library that opens and has them all, so gpugrad's code
//     calls them as usual. Linux: the loader, libvulkan.so.1. macOS: a MoltenVK shipped next to the program (it needs no
//     loader), then an installed loader (LunarG's SDK, or Homebrew's), then an installed MoltenVK.

#include <vulkan/vulkan.h>

#include "Platform.h"

#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#include <limits.h>
#include <stdlib.h>
#include <vector>

#define GPUGRAD_VULKAN_RUNTIME_LOADED
#endif

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

// Every Vulkan function gpugrad calls. On Linux and macOS, a call to one that isn't listed here fails to link.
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

#if defined(__APPLE__)
	// The folder the program is in, with a trailing slash (empty if it can't be found)
	inline std::string ExecutableFolder()
	{
		char path[PATH_MAX];
		uint32_t size = sizeof(path);

		if (_NSGetExecutablePath(path, &size) != 0)
			return std::string();

		char resolved[PATH_MAX];

		if (realpath(path, resolved) == nullptr)
			return std::string();

		std::string folder(resolved);

		return folder.substr(0, folder.rfind('/') + 1);
	}
#endif

	// The libraries to try, best first. GPUGRAD_VULKAN_LIBRARY (a path or a library name) replaces them, to use a
	// particular driver or loader.
	inline std::vector<std::string> VulkanLibraryCandidates()
	{
		if (const char* library = getenv("GPUGRAD_VULKAN_LIBRARY"))
			return { library };

#if defined(__APPLE__)
		return { ExecutableFolder() + "libMoltenVK.dylib", "libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib", "/opt/homebrew/lib/libvulkan.1.dylib",
			"libMoltenVK.dylib", "/usr/local/lib/libMoltenVK.dylib", "/opt/homebrew/lib/libMoltenVK.dylib" };
#else
		return { "libvulkan.so.1", "libvulkan.so" };
#endif
	}

	// Opens a library and fills the function pointers from it (all of them are exported by name, as linking would use
	// them). Returns an error message, or an empty string.
	inline std::string OpenVulkanLibrary(const std::string& path)
	{
		void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);

		if (library == nullptr)
			return "not found";

		std::string missing;

#define GPUGRAD_LOAD_VULKAN_FUNCTION(name) \
		name = (PFN_##name)dlsym(library, #name); \
		\
		if ((name == nullptr) && missing.empty()) \
			missing = #name;

		GPUGRAD_VULKAN_FUNCTIONS(GPUGRAD_LOAD_VULKAN_FUNCTION)
#undef GPUGRAD_LOAD_VULKAN_FUNCTION

		if (!missing.empty())
		{
			dlclose(library);

			return "too old (it has no " + missing + ")";
		}

		// Kept open for the life of the program
		return std::string();
	}

	// Opens the first library that works. Returns an error message, or an empty string.
	inline std::string OpenVulkanLoader()
	{
#if defined(__APPLE__)
		// MoltenVK compiles shaders with Metal's fast math by default, which can change results (the self-check would
		// catch that, and train on the CPU). Read when MoltenVK starts; a value already set is kept.
		setenv("MVK_CONFIG_FAST_MATH_ENABLED", "0", 0);
#endif

		std::string tried;

		for (const std::string& path : VulkanLibraryCandidates())
		{
			const std::string error = OpenVulkanLibrary(path);

			if (error.empty())
				return std::string();

			tried += (tried.empty() ? "" : ", ") + path + ": " + error;
		}

#if defined(__APPLE__)
		return "no Vulkan driver found (" + tried + ")";
#else
		return "no Vulkan driver found (" + tried + "): install the Vulkan loader (the libvulkan1 or vulkan-loader package)";
#endif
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
