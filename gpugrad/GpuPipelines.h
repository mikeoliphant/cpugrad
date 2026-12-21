// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <map>
#include <string>
#include <vector>

#include "GpuDevice.h"
#include "GpuShaders.h"

namespace gpugrad
{
	// Compute pipelines for the kernels, created when first used: one per shader and set of specialization constants.
	// They all share one layout: the storage buffer at binding 0, the (read-only) data buffer at binding 1, and a block
	// of push constants. A second descriptor set has two uniform buffers, ranges of the storage buffer whose offsets are
	// given when it's bound: a convolution's weights and its mix-in's (shaders/weights.glsl).

	// The most weights (floats) a uniform buffer holds: 16 KB, which every Vulkan device supports
	constexpr uint32_t MaxUniformWeights = 4096;

	class GpuPipelines
	{
	public:
		GpuPipelines(GpuDevice& device, const DeviceBuffer& storage, uint32_t pushConstantBytes) :
			device(device)
		{
			CreateLayout(pushConstantBytes);

			CreateDescriptorSet(storage);
		}

		~GpuPipelines()
		{
			VkDevice vkDevice = device.GetDevice();

			for (auto& [key, pipeline] : pipelines)
				vkDestroyPipeline(vkDevice, pipeline, nullptr);

			vkDestroyDescriptorPool(vkDevice, descriptorPool, nullptr);
			vkDestroyPipelineLayout(vkDevice, pipelineLayout, nullptr);
			vkDestroyDescriptorSetLayout(vkDevice, uniformSetLayout, nullptr);
			vkDestroyDescriptorSetLayout(vkDevice, setLayout, nullptr);
		}

		GpuPipelines(const GpuPipelines&) = delete;
		GpuPipelines& operator=(const GpuPipelines&) = delete;

		VkPipelineLayout GetLayout() const
		{
			return pipelineLayout;
		}

		VkDescriptorSet GetDescriptorSet() const
		{
			return descriptorSet;
		}

		// Bound with NumUniforms dynamic offsets, in bytes
		VkDescriptorSet GetUniformDescriptorSet() const
		{
			return uniformDescriptorSet;
		}

		// Binding 1. Until this is called, it is the storage buffer. Not while recorded commands are pending.
		void SetDataBuffer(const DeviceBuffer& data)
		{
			WriteBinding(1, data);
		}

		// Specialization constants are uints with ids 0, 1, 2, ...
		VkPipeline Get(const std::string& shader, const std::vector<uint32_t>& specialization)
		{
			std::string key = shader;

			for (uint32_t value : specialization)
				key += "," + std::to_string(value);

			auto found = pipelines.find(key);

			if (found != pipelines.end())
				return found->second;

			VkPipeline pipeline = Create(shader, specialization);

			pipelines[key] = pipeline;

			return pipeline;
		}

		static constexpr uint32_t NumUniforms = 2;

	private:
		void CreateLayout(uint32_t pushConstantBytes)
		{
			VkDescriptorSetLayoutBinding bindings[NumBindings]{};

			for (uint32_t i = 0; i < NumBindings; i++)
			{
				bindings[i].binding = i;
				bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
				bindings[i].descriptorCount = 1;
				bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
			}

			VkDescriptorSetLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
			layoutInfo.bindingCount = NumBindings;
			layoutInfo.pBindings = bindings;

			GPU_CHECK(vkCreateDescriptorSetLayout(device.GetDevice(), &layoutInfo, nullptr, &setLayout));

			VkDescriptorSetLayoutBinding uniformBindings[NumUniforms]{};

			for (uint32_t i = 0; i < NumUniforms; i++)
			{
				uniformBindings[i].binding = i;
				uniformBindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
				uniformBindings[i].descriptorCount = 1;
				uniformBindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
			}

			layoutInfo.bindingCount = NumUniforms;
			layoutInfo.pBindings = uniformBindings;

			GPU_CHECK(vkCreateDescriptorSetLayout(device.GetDevice(), &layoutInfo, nullptr, &uniformSetLayout));

			const VkDescriptorSetLayout setLayouts[] = { setLayout, uniformSetLayout };

			VkPushConstantRange pushRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstantBytes };

			VkPipelineLayoutCreateInfo pipelineLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
			pipelineLayoutInfo.setLayoutCount = 2;
			pipelineLayoutInfo.pSetLayouts = setLayouts;
			pipelineLayoutInfo.pushConstantRangeCount = 1;
			pipelineLayoutInfo.pPushConstantRanges = &pushRange;

			GPU_CHECK(vkCreatePipelineLayout(device.GetDevice(), &pipelineLayoutInfo, nullptr, &pipelineLayout));
		}

		void CreateDescriptorSet(const DeviceBuffer& storage)
		{
			const VkDescriptorPoolSize poolSizes[] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NumBindings }, { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, NumUniforms } };

			VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
			poolInfo.maxSets = 2;
			poolInfo.poolSizeCount = 2;
			poolInfo.pPoolSizes = poolSizes;

			GPU_CHECK(vkCreateDescriptorPool(device.GetDevice(), &poolInfo, nullptr, &descriptorPool));

			VkDescriptorSetAllocateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
			setInfo.descriptorPool = descriptorPool;
			setInfo.descriptorSetCount = 1;
			setInfo.pSetLayouts = &setLayout;

			GPU_CHECK(vkAllocateDescriptorSets(device.GetDevice(), &setInfo, &descriptorSet));

			setInfo.pSetLayouts = &uniformSetLayout;

			GPU_CHECK(vkAllocateDescriptorSets(device.GetDevice(), &setInfo, &uniformDescriptorSet));

			for (uint32_t i = 0; i < NumUniforms; i++)
				WriteDescriptor(uniformDescriptorSet, i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, { storage.buffer, 0, MaxUniformWeights * sizeof(float) });

			WriteBinding(0, storage);
			WriteBinding(1, storage);
		}

		void WriteBinding(uint32_t binding, const DeviceBuffer& buffer)
		{
			WriteDescriptor(descriptorSet, binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, { buffer.buffer, 0, VK_WHOLE_SIZE });
		}

		void WriteDescriptor(VkDescriptorSet set, uint32_t binding, VkDescriptorType type, const VkDescriptorBufferInfo& bufferInfo)
		{
			VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
			write.dstSet = set;
			write.dstBinding = binding;
			write.descriptorCount = 1;
			write.descriptorType = type;
			write.pBufferInfo = &bufferInfo;

			vkUpdateDescriptorSets(device.GetDevice(), 1, &write, 0, nullptr);
		}

		static constexpr uint32_t NumBindings = 2;

		VkPipeline Create(const std::string& shader, const std::vector<uint32_t>& specialization)
		{
			VkDevice vkDevice = device.GetDevice();

			const ShaderCode code = GetShaderCode(shader);

			VkShaderModuleCreateInfo moduleInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
			moduleInfo.codeSize = code.numWords * sizeof(uint32_t);
			moduleInfo.pCode = code.words;

			VkShaderModule module;
			GPU_CHECK(vkCreateShaderModule(vkDevice, &moduleInfo, nullptr, &module));

			std::vector<VkSpecializationMapEntry> entries(specialization.size());

			for (uint32_t i = 0; i < specialization.size(); i++)
				entries[i] = { i, i * (uint32_t)sizeof(uint32_t), sizeof(uint32_t) };

			VkSpecializationInfo specInfo{};
			specInfo.mapEntryCount = (uint32_t)entries.size();
			specInfo.pMapEntries = entries.data();
			specInfo.dataSize = specialization.size() * sizeof(uint32_t);
			specInfo.pData = specialization.data();

			VkComputePipelineCreateInfo pipelineInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
			pipelineInfo.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
			pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
			pipelineInfo.stage.module = module;
			pipelineInfo.stage.pName = "main";
			pipelineInfo.stage.pSpecializationInfo = &specInfo;
			pipelineInfo.layout = pipelineLayout;

			VkPipeline pipeline;
			GPU_CHECK(vkCreateComputePipelines(vkDevice, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline));

			vkDestroyShaderModule(vkDevice, module, nullptr);

			return pipeline;
		}

		GpuDevice& device;

		VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
		VkDescriptorSetLayout uniformSetLayout = VK_NULL_HANDLE;
		VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
		VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
		VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
		VkDescriptorSet uniformDescriptorSet = VK_NULL_HANDLE;
		std::map<std::string, VkPipeline> pipelines;
	};
}
