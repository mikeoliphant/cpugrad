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
		explicit GpuDevice(bool enableValidation = false)
		{
			CheckLoader();

			VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
			appInfo.pApplicationName = "gpugrad";
			appInfo.apiVersion = VK_API_VERSION_1_2;

			const char* validationLayer = "VK_LAYER_KHRONOS_validation";

			VkInstanceCreateInfo instanceInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
			instanceInfo.pApplicationInfo = &appInfo;

			if (enableValidation)
			{
				instanceInfo.enabledLayerCount = 1;
				instanceInfo.ppEnabledLayerNames = &validationLayer;
			}

			GPU_CHECK(vkCreateInstance(&instanceInfo, nullptr, &instance));

			PickPhysicalDevice();

			CreateDevice();
		}

		~GpuDevice()
		{
			vkDeviceWaitIdle(device);

			vkDestroyFence(device, fence, nullptr);
			vkDestroyCommandPool(device, commandPool, nullptr);
			vkDestroyDevice(device, nullptr);
			vkDestroyInstance(instance, nullptr);
		}

		GpuDevice(const GpuDevice&) = delete;
		GpuDevice& operator=(const GpuDevice&) = delete;

		VkDevice GetDevice() const { return device; }
		const std::string& GetName() const { return name; }
		uint32_t GetSubgroupSize() const { return subgroupSize; }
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
		// The Vulkan loader is delay-loaded on Windows (see CMakeLists.txt): check that it's there before the first
		// call, which would otherwise end the program
		static void CheckLoader()
		{
#ifdef _WIN32
			if (LoadLibraryW(L"vulkan-1.dll") == nullptr)
				throw std::runtime_error("no Vulkan driver found (vulkan-1.dll is missing): install or update the GPU's driver");
#endif
		}

		void PickPhysicalDevice()
		{
			uint32_t count = 0;
			GPU_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));

			if (count == 0)
				throw std::runtime_error("No Vulkan devices found");

			std::vector<VkPhysicalDevice> devices(count);
			GPU_CHECK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));

			// Prefer a discrete GPU
			physicalDevice = devices[0];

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
