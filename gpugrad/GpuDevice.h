// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// One Vulkan device and compute queue, and device buffers

#include <vulkan/vulkan.h>

#include "Platform.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#define GPU_CHECK(call) \
	do \
	{ \
		VkResult gpuResult = (call); \
		\
		if (gpuResult != VK_SUCCESS) \
			throw std::runtime_error(std::string(#call) + " failed: " + std::to_string((int)gpuResult)); \
	} while (0)

namespace gpugrad
{
	struct DeviceBuffer
	{
		VkBuffer buffer = VK_NULL_HANDLE;
		VkDeviceMemory memory = VK_NULL_HANDLE;
		VkDeviceSize size = 0;
		void* mapped = nullptr;
	};

	class GpuDevice
	{
	public:
		// discreteOnly: throw if there's no discrete GPU, rather than using another device (such as an integrated GPU,
		// which shares the CPU's memory bandwidth and so trains no faster than it)
		explicit GpuDevice(bool enableValidation = false, bool discreteOnly = false)
		{
			CheckLoader();

			VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
			appInfo.pApplicationName = "gpugrad";
			appInfo.apiVersion = VK_API_VERSION_1_2;

			const char* validationLayer = "VK_LAYER_KHRONOS_validation";

			VkInstanceCreateInfo instanceInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
			instanceInfo.pApplicationInfo = &appInfo;

			std::vector<const char*> instanceExtensions;

#ifdef __APPLE__
			// macOS has Vulkan only through MoltenVK (on Metal), a "portability" implementation, which the loader lists
			// only when asked to
			if (HasInstanceExtension(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME))
			{
				instanceExtensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);

				instanceInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
			}
#endif

			instanceInfo.enabledExtensionCount = (uint32_t)instanceExtensions.size();
			instanceInfo.ppEnabledExtensionNames = instanceExtensions.data();

			if (enableValidation)
			{
				instanceInfo.enabledLayerCount = 1;
				instanceInfo.ppEnabledLayerNames = &validationLayer;
			}

			const VkResult instanceResult = vkCreateInstance(&instanceInfo, nullptr, &instance);

			if (instanceResult == VK_ERROR_INCOMPATIBLE_DRIVER)
				throw std::runtime_error("no Vulkan 1.2 driver found: install or update the GPU's driver");

			GPU_CHECK(instanceResult);

			// A caller may carry on without the GPU (on the CPU), so don't leave what was made behind
			try
			{
				PickPhysicalDevice(discreteOnly);

				CreateDevice();
			}
			catch (...)
			{
				Destroy();

				throw;
			}
		}

		~GpuDevice()
		{
			Destroy();
		}

		GpuDevice(const GpuDevice&) = delete;
		GpuDevice& operator=(const GpuDevice&) = delete;

		VkDevice GetDevice() const { return device; }
		const std::string& GetName() const { return name; }
		uint32_t GetSubgroupSize() const { return subgroupSize; }

		// Whether a memory type has all these properties
		bool HasMemoryType(VkMemoryPropertyFlags properties) const
		{
			VkPhysicalDeviceMemoryProperties memProps;
			vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);

			for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
			{
				if ((memProps.memoryTypes[i].propertyFlags & properties) == properties)
					return true;
			}

			return false;
		}

		double GetTimestampPeriodNs() const { return timestampPeriodNs; }

		DeviceBuffer CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties)
		{
			DeviceBuffer result;
			result.size = size;

			VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
			bufferInfo.size = size;
			bufferInfo.usage = usage;
			bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

			GPU_CHECK(vkCreateBuffer(device, &bufferInfo, nullptr, &result.buffer));

			VkMemoryRequirements requirements;
			vkGetBufferMemoryRequirements(device, result.buffer, &requirements);

			VkMemoryAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
			allocInfo.allocationSize = requirements.size;
			allocInfo.memoryTypeIndex = FindMemoryType(requirements.memoryTypeBits, properties);

			GPU_CHECK(vkAllocateMemory(device, &allocInfo, nullptr, &result.memory));
			GPU_CHECK(vkBindBufferMemory(device, result.buffer, result.memory, 0));

			if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
				GPU_CHECK(vkMapMemory(device, result.memory, 0, size, 0, &result.mapped));

			return result;
		}

		void DestroyBuffer(DeviceBuffer& buffer)
		{
			if (buffer.mapped)
				vkUnmapMemory(device, buffer.memory);

			vkDestroyBuffer(device, buffer.buffer, nullptr);
			vkFreeMemory(device, buffer.memory, nullptr);

			buffer = DeviceBuffer();
		}

		VkCommandBuffer AllocateCommandBuffer()
		{
			VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
			allocInfo.commandPool = commandPool;
			allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
			allocInfo.commandBufferCount = 1;

			VkCommandBuffer commandBuffer;
			GPU_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer));

			return commandBuffer;
		}

		void FreeCommandBuffer(VkCommandBuffer commandBuffer)
		{
			vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
		}

		void SubmitAndWait(VkCommandBuffer commandBuffer)
		{
			VkSubmitInfo submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
			submitInfo.commandBufferCount = 1;
			submitInfo.pCommandBuffers = &commandBuffer;

			GPU_CHECK(vkQueueSubmit(queue, 1, &submitInfo, fence));
			GPU_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
			GPU_CHECK(vkResetFences(device, 1, &fence));
		}

	private:
		// Destroys what exists (all of it, or what a failed constructor made)
		void Destroy()
		{
			if (device != VK_NULL_HANDLE)
			{
				vkDeviceWaitIdle(device);

				vkDestroyFence(device, fence, nullptr);
				vkDestroyCommandPool(device, commandPool, nullptr);
				vkDestroyDevice(device, nullptr);
			}

			vkDestroyInstance(instance, nullptr);
		}

		// The Vulkan loader is delay-loaded on Windows (see CMakeLists.txt): check that it's there before the first
		// call, which would otherwise end the program
		static void CheckLoader()
		{
#ifdef _WIN32
			if (LoadLibraryW(L"vulkan-1.dll") == nullptr)
				throw std::runtime_error("no Vulkan driver found (vulkan-1.dll is missing): install or update the GPU's driver");
#endif
		}

		static bool HasInstanceExtension(const char* extensionName)
		{
			uint32_t count = 0;
			vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);

			std::vector<VkExtensionProperties> extensions(count);
			vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data());

			for (const VkExtensionProperties& extension : extensions)
			{
				if (std::string(extension.extensionName) == extensionName)
					return true;
			}

			return false;
		}

		bool HasDeviceExtension(const char* extensionName) const
		{
			uint32_t count = 0;
			vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr);

			std::vector<VkExtensionProperties> extensions(count);
			vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, extensions.data());

			for (const VkExtensionProperties& extension : extensions)
			{
				if (std::string(extension.extensionName) == extensionName)
					return true;
			}

			return false;
		}

		void PickPhysicalDevice(bool discreteOnly)
		{
			uint32_t count = 0;
			GPU_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));

			if (count == 0)
				throw std::runtime_error("No Vulkan devices found");

			std::vector<VkPhysicalDevice> devices(count);
			GPU_CHECK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));

			// Prefer a discrete GPU
			physicalDevice = VK_NULL_HANDLE;

			for (VkPhysicalDevice candidate : devices)
			{
				VkPhysicalDeviceProperties props;
				vkGetPhysicalDeviceProperties(candidate, &props);

				if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
				{
					physicalDevice = candidate;

					break;
				}
			}

			if (physicalDevice == VK_NULL_HANDLE)
			{
				if (discreteOnly)
				{
					VkPhysicalDeviceProperties props;
					vkGetPhysicalDeviceProperties(devices[0], &props);

					throw std::runtime_error(std::string("no discrete GPU found (only ") + props.deviceName + ")");
				}

				physicalDevice = devices[0];
			}

			VkPhysicalDeviceSubgroupProperties subgroupProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };

			VkPhysicalDeviceProperties2 props2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
			props2.pNext = &subgroupProps;

			vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

			name = props2.properties.deviceName;
			subgroupSize = subgroupProps.subgroupSize;
			timestampPeriodNs = props2.properties.limits.timestampPeriod;

			const VkSubgroupFeatureFlags needed = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;

			if (((subgroupProps.supportedOperations & needed) != needed) || !(subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT))
				throw std::runtime_error("The device lacks subgroup arithmetic in compute shaders");

			if (subgroupSize < 8)
				throw std::runtime_error("Subgroups smaller than 8 aren't supported");
		}

		void CreateDevice()
		{
			uint32_t count = 0;
			vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, nullptr);

			std::vector<VkQueueFamilyProperties> families(count);
			vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, families.data());

			uint32_t queueFamily = UINT32_MAX;

			for (uint32_t i = 0; i < count; i++)
			{
				if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (families[i].timestampValidBits > 0))
				{
					queueFamily = i;

					break;
				}
			}

			if (queueFamily == UINT32_MAX)
				throw std::runtime_error("No compute queue with timestamps");

			const float priority = 1.0f;

			VkDeviceQueueCreateInfo queueInfo{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
			queueInfo.queueFamilyIndex = queueFamily;
			queueInfo.queueCount = 1;
			queueInfo.pQueuePriorities = &priority;

			VkDeviceCreateInfo deviceInfo{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
			deviceInfo.queueCreateInfoCount = 1;
			deviceInfo.pQueueCreateInfos = &queueInfo;

			// A portability implementation (such as MoltenVK) must have its subset extension enabled. (The name's macro is
			// in the beta extensions header.)
			const char* portabilitySubset = "VK_KHR_portability_subset";

			if (HasDeviceExtension(portabilitySubset))
			{
				deviceInfo.enabledExtensionCount = 1;
				deviceInfo.ppEnabledExtensionNames = &portabilitySubset;
			}

			GPU_CHECK(vkCreateDevice(physicalDevice, &deviceInfo, nullptr, &device));

			vkGetDeviceQueue(device, queueFamily, 0, &queue);

			VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
			poolInfo.queueFamilyIndex = queueFamily;
			poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

			GPU_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool));

			VkFenceCreateInfo fenceInfo{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
			GPU_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &fence));
		}

		uint32_t FindMemoryType(uint32_t typeBits, VkMemoryPropertyFlags properties)
		{
			VkPhysicalDeviceMemoryProperties memProps;
			vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);

			for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
			{
				if ((typeBits & (1u << i)) && ((memProps.memoryTypes[i].propertyFlags & properties) == properties))
					return i;
			}

			throw std::runtime_error("No suitable memory type");
		}

		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
		VkQueue queue = VK_NULL_HANDLE;
		VkCommandPool commandPool = VK_NULL_HANDLE;
		VkFence fence = VK_NULL_HANDLE;

		std::string name;
		uint32_t subgroupSize = 0;
		double timestampPeriodNs = 1.0;
	};
}
