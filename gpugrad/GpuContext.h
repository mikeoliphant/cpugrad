// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// The GPU counterpart of cpugrad's training context: device memory for parameters and activations, and the command
// buffer that modules record their kernels into.

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "GpuArena.h"
#include "GpuDevice.h"
#include "GpuPipelines.h"
#include "GpuSpan.h"

namespace gpugrad
{
	constexpr uint32_t GroupSize = 64;	// threads per workgroup: GROUP_SIZE in shaders/common.glsl

	inline uint32_t NumGroups(size_t numThreads)
	{
		return (uint32_t)((numThreads + GroupSize - 1) / GroupSize);
	}

	// Weights or gradients of a module: a range of the context's parameter memory. host is the CPU copy (valid after
	// GpuTrainingContext::DownloadParameters(); changes are uploaded at the next Begin()).
	struct GpuParameters
	{
		uint32_t offset = 0;
		float* host = nullptr;
		size_t count = 0;

		// count parameters from start
		GpuParameters Part(size_t start, size_t partCount) const
		{
			return { offset + (uint32_t)start, host + start, partCount };
		}
	};

	struct GradientBlock
	{
		GpuParameters weights;
		GpuParameters dWeights;
		float learningRateScale = 1.0f;
	};

	class GpuTrainingContext
	{
	public:
		// All memory is in one storage buffer: parameters first (numParameters floats at most, in all), then the arena.
		// Offsets are in floats. Parameter blocks start on 4 floats (for kernels that read them as vec4s) or, if it's more,
		// where the device can bind a uniform buffer, and the arena on 16.
		GpuTrainingContext(GpuDevice& device, size_t numWindows, size_t numParameters, size_t arenaCapacity) :
			device(device),
			numWindows(numWindows),
			parameterAlignment(std::max<size_t>(4, device.GetUniformOffsetAlignment() / sizeof(float))),
			parameterCapacity(ParameterCapacity(numParameters, parameterAlignment)),
			arena(this, (uint32_t)parameterCapacity, arenaCapacity, numWindows)
		{
			const VkDeviceSize bytes = (parameterCapacity + arenaCapacity) * sizeof(float);

			CheckBufferSize(bytes, "training");

			memory = device.CreateBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
				VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

			// Cached: uncached (write-combined) memory reads back very slowly. A device without a cached coherent type
			// (perhaps MoltenVK) gets plain coherent memory.
			VkMemoryPropertyFlags stagingProperties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

			if (!device.HasMemoryType(stagingProperties))
				stagingProperties &= ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

			staging = device.CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, stagingProperties);

			pipelines = std::make_unique<GpuPipelines>(device, memory, MaxPushConstants * (uint32_t)sizeof(uint32_t));

			// Timestamps are only for timing and profiling: without them, GPU times are 0
			if (device.HasTimestamps())
			{
				VkQueryPoolCreateInfo queryInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
				queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
				queryInfo.queryCount = 2 + MaxProfiledDispatches;

				GPU_CHECK(vkCreateQueryPool(device.GetDevice(), &queryInfo, nullptr, &queryPool));
			}

			commandBuffer = device.AllocateCommandBuffer();
		}

		~GpuTrainingContext()
		{
			VkDevice vkDevice = device.GetDevice();

			vkDeviceWaitIdle(vkDevice);

			pipelines.reset();

			device.FreeCommandBuffer(commandBuffer);

			if (queryPool != VK_NULL_HANDLE)
				vkDestroyQueryPool(vkDevice, queryPool, nullptr);

			device.DestroyBuffer(staging);
			device.DestroyBuffer(memory);

			if (data.buffer != VK_NULL_HANDLE)
				device.DestroyBuffer(data);

			if (upload.buffer != VK_NULL_HANDLE)
				device.DestroyBuffer(upload);
		}

		GpuTrainingContext(const GpuTrainingContext&) = delete;
		GpuTrainingContext& operator=(const GpuTrainingContext&) = delete;

		const GpuDevice& GetDevice() const
		{
			return device;
		}

		size_t GetNumWindows() const
		{
			return numWindows;
		}

		// The arena words a span covers, in every window
		template <int Channels>
		GpuRange RangeOf(const GpuSpan<Channels>& span) const
		{
			if (span.GetNumCols() == 0)
				return {};

			return { span.GetOffset(), span.GetOffset() + (uint32_t)((numWindows - 1) * span.GetWindowStride() + span.GetNumCols() * Channels) };
		}

		// A barrier after every kernel, as before weight-gradient kernels skipped theirs: for checking whether a wrong
		// result comes from a missing barrier
		void SetFullBarriers(bool full)
		{
			fullBarriers = full;
		}

		// Whether the convolution kernels read their weights from uniform buffers rather than the storage buffer, where
		// they fit. The results are the same but for rounding; which is faster depends on the GPU. Not while recording.
		void SetUniformWeights(bool uniform)
		{
			uniformWeights = uniform;

			// What was recorded reads them the other way
			recording = Recording::None;
		}

		// The most weight sums each thread of the weight-gradient kernel keeps (see WeightGradSumLimit() in GpuConvKernels.h).
		// 0: the device's default. Which is fastest depends on the GPU and its driver. The results are the same but for
		// rounding. Not while recording.
		void SetWeightGradMaxSums(uint32_t maxSums)
		{
			weightGradMaxSums = maxSums;

			// What was recorded has the other tiling
			recording = Recording::None;
		}

		uint32_t GetWeightGradMaxSums() const
		{
			return weightGradMaxSums;
		}

		GpuArena& GetBufferArena()
		{
			return arena;
		}

		// Parameters

		GpuParameters AllocateParameters(size_t count)
		{
			parameterSize = (parameterSize + parameterAlignment - 1) & ~(parameterAlignment - 1);

			if ((parameterSize + count) > parameterCapacity)
				throw std::runtime_error("GPU parameter memory is full");

			GpuParameters result;
			result.offset = (uint32_t)parameterSize;
			result.host = HostMemory() + parameterSize;
			result.count = count;

			std::fill_n(result.host, count, 0.0f);

			parameterSize += count;
			parametersChanged = true;

			return result;
		}

		void AddWeightGradient(const GpuParameters& weights, const GpuParameters& dWeights, float learningRateScale = 1.0f)
		{
			gradientBlocks.push_back({ weights, dWeights, learningRateScale });
		}

		const std::vector<GradientBlock>& GetGradientBlocks() const
		{
			return gradientBlocks;
		}

		// Weight gradients are summed in two stages: a module's kernel writes numPartials partial sums of its count
		// gradients ([partial][gradient], at the returned offset), and Submit() adds every module's partials to their
		// gradients with one kernel. The memory persists from step to step, one area per gradient range.
		uint32_t AddGradientPartials(const GpuParameters& grads, size_t numPartials)
		{
			for (const GradientReduce& pending : pendingReduces)
			{
				if (pending.grads == grads.offset)
					throw std::runtime_error("A GPU module's weight gradient was recorded twice in one submit");
			}

			const size_t numFloats = numPartials * grads.count;

			PartialsArea& area = partialsAreas[grads.offset];

			if (numFloats > area.capacity)
			{
				area.offset = arena.Allocate(numFloats);
				area.capacity = numFloats;
			}

			pendingReduces.push_back({ area.offset, (uint32_t)numPartials, (uint32_t)grads.count, grads.offset });

			return area.offset;
		}

		// Call after changing parameters through their host pointers
		void ParametersChanged()
		{
			parametersChanged = true;
		}

		void ZeroGradients()
		{
			for (const GradientBlock& block : gradientBlocks)
				std::fill_n(block.dWeights.host, block.dWeights.count, 0.0f);

			parametersChanged = true;
		}

		void DownloadParameters()
		{
			CopyNow(memory, staging, { { 0, 0, parameterSize * sizeof(float) } });
		}

		// Read-only data for the kernels (the "data" buffer, binding 1), such as training data: numFloats floats,
		// replacing any earlier. Its contents come from UploadData(). Throws if the device can't allocate it. A buffer
		// that is already large enough is kept (so data replaced often, such as each mini-batch's, isn't reallocated
		// each time).
		void CreateData(size_t numFloats)
		{
			if ((data.buffer != VK_NULL_HANDLE) && (data.size >= numFloats * sizeof(float)))
				return;

			if (data.buffer != VK_NULL_HANDLE)
			{
				pipelines->SetDataBuffer(memory);

				device.DestroyBuffer(data);
			}

			CheckBufferSize(numFloats * sizeof(float), "the training data");

			data = device.CreateBuffer(numFloats * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
				VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

			pipelines->SetDataBuffer(data);

			// Changing the descriptor set invalidates what was recorded
			recording = Recording::None;
		}

		// count floats into the data buffer at offset (in floats)
		void UploadData(size_t offset, const float* values, size_t count)
		{
			UploadData(offset, { std::span<const float>(values, count) });
		}

		// Parts one after another into the data buffer from offset (in floats), in one transfer. Goes through a
		// host-visible buffer that is kept (and grown when needed) for the next upload.
		void UploadData(size_t offset, std::initializer_list<std::span<const float>> parts)
		{
			VkDeviceSize bytes = 0;

			for (const std::span<const float>& part : parts)
				bytes += part.size_bytes();

			if (bytes == 0)
				return;

			if (upload.size < bytes)
			{
				if (upload.buffer != VK_NULL_HANDLE)
					device.DestroyBuffer(upload);

				upload = device.CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
			}

			VkDeviceSize position = 0;

			for (const std::span<const float>& part : parts)
			{
				if (!part.empty())
					std::memcpy((char*)upload.mapped + position, part.data(), part.size_bytes());

				position += part.size_bytes();
			}

			CopyNow(upload, data, { { 0, offset * sizeof(float), bytes } });
		}

		void SetData(const float* values, size_t numFloats)
		{
			CreateData(numFloats);

			UploadData(0, values, numFloats);
		}

		// numWords words to the arena at offset, now (for constants such as tables; between submits)
		void UploadNow(uint32_t offset, const void* words, size_t numWords)
		{
			std::memcpy(HostMemory() + offset, words, numWords * sizeof(uint32_t));

			CopyNow(staging, memory, { { offset * sizeof(float), offset * sizeof(float), numWords * sizeof(uint32_t) } });
		}

		// Data, window by window: data holds numWindows windows of span.GetNumCols() columns

		template <int Channels>
		void Upload(const GpuSpan<Channels>& span, const float* data)
		{
			const size_t windowFloats = span.GetNumCols() * Channels;

			std::vector<VkBufferCopy> regions;

			for (size_t window = 0; window < numWindows; window++)
			{
				const size_t offset = span.GetOffset() + window * span.GetWindowStride();

				std::copy_n(data + window * windowFloats, windowFloats, HostMemory() + offset);

				regions.push_back({ offset * sizeof(float), offset * sizeof(float), windowFloats * sizeof(float) });
			}

			CopyNow(staging, memory, regions);
		}

		template <int Channels>
		void Download(const GpuSpan<Channels>& span, float* data)
		{
			const size_t windowFloats = span.GetNumCols() * Channels;

			std::vector<VkBufferCopy> regions;

			for (size_t window = 0; window < numWindows; window++)
			{
				const size_t offset = span.GetOffset() + window * span.GetWindowStride();

				regions.push_back({ offset * sizeof(float), offset * sizeof(float), windowFloats * sizeof(float) });
			}

			CopyNow(memory, staging, regions);

			for (size_t window = 0; window < numWindows; window++)
				std::copy_n(HostMemory() + span.GetOffset() + window * span.GetWindowStride(), windowFloats, data + window * windowFloats);
		}

		// Recording: modules call Dispatch() between Begin() and Submit(). What was recorded can be run again with
		// Resubmit() (see CanResubmit()), skipping the recording.

		void Begin()
		{
			GPU_CHECK(vkResetCommandBuffer(commandBuffer, 0));

			VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

			GPU_CHECK(vkBeginCommandBuffer(commandBuffer, &beginInfo));

			recording = parametersChanged ? Recording::WithParameterUpload : Recording::Started;

			deferredReads.clear();
			barrierPending = false;

			if (parametersChanged)
			{
				VkBufferCopy region{ 0, 0, parameterSize * sizeof(float) };

				vkCmdCopyBuffer(commandBuffer, staging.buffer, memory.buffer, 1, &region);

				Barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

				parametersChanged = false;
			}

			if (queryPool != VK_NULL_HANDLE)
			{
				vkCmdResetQueryPool(commandBuffer, queryPool, 0, 2 + MaxProfiledDispatches);
				vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
			}

			profiledDispatches.clear();

			numDispatches = 0;

			pendingReduces.clear();

			VkDescriptorSet descriptorSet = pipelines->GetDescriptorSet();

			vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines->GetLayout(), 0, 1, &descriptorSet, 0, nullptr);

			// The convolution kernels need something bound even when they don't read it
			BindUniforms(0, 0);
		}

		// Records one kernel, then a barrier so the next kernel sees its results. The push constants are the kernel's
		// Push block (at most MaxPushConstants uints); the specialization constants have ids 0, 1, 2, ... What the
		// kernel writes isn't declared, so it also waits for any weight-gradient kernels before it.
		template <typename PushT>
		void Dispatch(const std::string& shader, const std::vector<uint32_t>& specialization, const PushT& push, uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ = 1)
		{
			FlushDeferredBarrier();

			RecordDispatch(shader, specialization, push, groupsX, groupsY, groupsZ);

			EndDispatch(shader, true);
		}

		// Dispatch(), for a kernel that writes only the given ranges: it only waits for the weight-gradient kernels before
		// it (see DispatchWeightGradient()) if it writes what they read
		template <typename PushT>
		void DispatchWrites(std::initializer_list<GpuRange> writes, const std::string& shader, const std::vector<uint32_t>& specialization, const PushT& push,
			uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ = 1)
		{
			for (const GpuRange& write : writes)
			{
				if (std::any_of(deferredReads.begin(), deferredReads.end(), [&](const GpuRange& read) { return read.Overlaps(write); }))
				{
					FlushDeferredBarrier();

					break;
				}
			}

			RecordDispatch(shader, specialization, push, groupsX, groupsY, groupsZ);

			EndDispatch(shader, true);
		}

		// Records a weight-gradient kernel without the barrier after it, so the kernels after it can run alongside it
		// (3-8% faster steps). It reads the given ranges, and writes only its gradient partials (AddGradientPartials()),
		// which only the gradient reduce reads. The barrier comes before the next kernel that writes what it reads (as
		// DispatchWrites() declares), any Dispatch() kernel, the reduce, and transfers.
		template <typename PushT>
		void DispatchWeightGradient(std::initializer_list<GpuRange> reads, const std::string& shader, const std::vector<uint32_t>& specialization, const PushT& push,
			uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ = 1)
		{
			RecordDispatch(shader, specialization, push, groupsX, groupsY, groupsZ);

			if (fullBarriers)
			{
				EndDispatch(shader, true);

				return;
			}

			deferredReads.insert(deferredReads.end(), reads.begin(), reads.end());
			barrierPending = true;

			EndDispatch(shader, false);
		}

		// Records copying numWords words to the arena at offset (through the host copy), for the kernels after it
		void RecordUpload(uint32_t offset, const void* words, size_t numWords)
		{
			FlushDeferredBarrier();

			SetHostWords(offset, words, numWords);

			VkBufferCopy region{ offset * sizeof(float), offset * sizeof(float), numWords * sizeof(uint32_t) };

			vkCmdCopyBuffer(commandBuffer, staging.buffer, memory.buffer, 1, &region);

			Barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
		}

		// Records adding up the pending weight gradients and copying the parameters to their host copy: like
		// DownloadParameters() after Submit(), without a submit of its own
		void RecordDownloadParameters()
		{
			if (!pendingReduces.empty())
				RecordGradientReduce();

			FlushDeferredBarrier();

			VkBufferCopy region{ 0, 0, parameterSize * sizeof(float) };

			vkCmdCopyBuffer(commandBuffer, memory.buffer, staging.buffer, 1, &region);

			VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
			barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;

			vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
		}

		// For the next kernel: binds its weights, and its mix-in's, as uniform buffers (shaders/weights.glsl). Returns
		// false if it should read them from the storage buffer instead: SetUniformWeights() is off, or they don't fit.
		bool BindUniformWeights(uint32_t weights, size_t numWeights, uint32_t mixWeights = 0, size_t numMixWeights = 0)
		{
			if (!uniformWeights || (numWeights > MaxUniformWeights) || (numMixWeights > MaxUniformWeights))
				return false;

			if (((weights % parameterAlignment) != 0) || ((mixWeights % parameterAlignment) != 0))
				return false;

			BindUniforms(weights, mixWeights);

			return true;
		}

		// Runs what was recorded and waits. Returns the GPU time in microseconds (0 without timestamps).
		double Submit()
		{
			if (!pendingReduces.empty())
				RecordGradientReduce();

			if (queryPool != VK_NULL_HANDLE)
				vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);

			GPU_CHECK(vkEndCommandBuffer(commandBuffer));

			// Only a recording that uploads the parameters can run again after they change
			recording = (recording == Recording::WithParameterUpload) ? Recording::ReusableWithParameterUpload : Recording::Reusable;

			device.SubmitAndWait(commandBuffer);

			return ReadTimestamps();
		}

		// Whether Resubmit() can run the last Begin()...Submit() recording again: nothing has invalidated it (such as
		// CreateData() reallocating), and it uploads the parameters if they have changed since. The caller keeps track of
		// whether the same commands are what it wants (the same kernels, push constants and grids).
		bool CanResubmit() const
		{
			if (recording == Recording::ReusableWithParameterUpload)
				return true;

			return (recording == Recording::Reusable) && !parametersChanged;
		}

		// Runs the last recording again and waits (see CanResubmit()): its uploads copy what is in the host copy now
		// (see SetHostWords()). Returns the GPU time in microseconds, as Submit() does.
		double Resubmit()
		{
			if (!CanResubmit())
				throw std::logic_error("GPU commands resubmitted without a reusable recording");

			parametersChanged = false;

			device.SubmitAndWait(commandBuffer);

			return ReadTimestamps();
		}

		// Sets numWords words of the arena's host copy at offset: for a recorded upload (RecordUpload()) to copy when
		// it runs again
		void SetHostWords(uint32_t offset, const void* words, size_t numWords)
		{
			std::memcpy(HostMemory() + offset, words, numWords * sizeof(uint32_t));
		}


		// Profiling: a timestamp after every kernel (each kernel's time includes its barrier), totalled by shader name, or
		// (in detail) by shader, specialization constants and workgroup grid, which tell the model's layers apart
		struct KernelTime
		{
			double microseconds = 0;
			size_t count = 0;
		};

		// Needs timestamps: without them, there's no profiling
		void SetProfiling(bool enable, bool detail = false)
		{
			profiling = enable && (queryPool != VK_NULL_HANDLE);
			profileDetail = detail;
		}

		const std::map<std::string, KernelTime>& GetKernelTimes() const
		{
			return kernelTimes;
		}

		// The kernels recorded since the last Begin()
		size_t GetNumDispatches() const
		{
			return numDispatches;
		}

		void ResetKernelTimes()
		{
			kernelTimes.clear();
		}

		static constexpr uint32_t MaxPushConstants = 16;

		// With the whole submit's two timestamps, 4096 queries: the most Metal allows in a pool
		static constexpr uint32_t MaxProfiledDispatches = 4094;

	private:
		// Room for numParameters floats in blocks that each start on a multiple of alignment: no block is empty, so each
		// takes at most alignment floats per parameter. Rounded up to 16, where the arena starts.
		static size_t ParameterCapacity(size_t numParameters, size_t alignment)
		{
			return ((alignment * numParameters) + 15) & ~(size_t)15;
		}

		// Offsets in floats, multiples of parameterAlignment
		void BindUniforms(uint32_t weights, uint32_t mixWeights)
		{
			const uint32_t offsets[GpuPipelines::NumUniforms] = { weights * (uint32_t)sizeof(float), mixWeights * (uint32_t)sizeof(float) };

			VkDescriptorSet descriptorSet = pipelines->GetUniformDescriptorSet();

			vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines->GetLayout(), 1, 1, &descriptorSet, GpuPipelines::NumUniforms, offsets);
		}

		// After a submit: totals each profiled kernel's time. Returns the GPU time in microseconds (0 without timestamps).
		double ReadTimestamps()
		{
			if (queryPool == VK_NULL_HANDLE)
				return 0;

			const uint32_t numQueries = 2 + (uint32_t)profiledDispatches.size();

			std::vector<uint64_t> stamps(numQueries);

			GPU_CHECK(vkGetQueryPoolResults(device.GetDevice(), queryPool, 0, numQueries, numQueries * sizeof(uint64_t), stamps.data(), sizeof(uint64_t),
				VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

			// Profiled kernels: the time from the previous timestamp
			uint64_t previous = stamps[0];

			for (size_t i = 0; i < profiledDispatches.size(); i++)
			{
				KernelTime& time = kernelTimes[profiledDispatches[i]];

				time.microseconds += ToMicroseconds(stamps[2 + i] - previous);
				time.count++;

				previous = stamps[2 + i];
			}

			return ToMicroseconds(stamps[1] - stamps[0]);
		}

		// Throws if a buffer is larger than the device can allocate
		void CheckBufferSize(VkDeviceSize bytes, const char* what) const
		{
			if (bytes > device.GetMaxBufferBytes())
			{
				throw std::runtime_error(std::string("the GPU's buffers are limited to ") + std::to_string(device.GetMaxBufferBytes() >> 20) + " MB, and " + what + " needs " +
					std::to_string(bytes >> 20) + " MB");
			}
		}

		double ToMicroseconds(uint64_t ticks) const
		{
			return (double)ticks * device.GetTimestampPeriodNs() / 1000.0;
		}

		float* HostMemory()
		{
			return static_cast<float*>(staging.mapped);
		}

		template <typename PushT>
		void RecordDispatch(const std::string& shader, const std::vector<uint32_t>& specialization, const PushT& push, uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ)
		{
			static_assert(sizeof(PushT) <= MaxPushConstants * sizeof(uint32_t));

			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines->Get(shader, specialization));
			vkCmdPushConstants(commandBuffer, pipelines->GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushT), &push);
			vkCmdDispatch(commandBuffer, groupsX, groupsY, groupsZ);

			numDispatches++;

			if (profiling && profileDetail)
			{
				dispatchLabel = shader + " [";

				for (size_t i = 0; i < specialization.size(); i++)
					dispatchLabel += (i ? "," : "") + std::to_string(specialization[i]);

				dispatchLabel += "] " + std::to_string(groupsX) + "x" + std::to_string(groupsY) + "x" + std::to_string(groupsZ);
			}
		}

		// After a kernel: the barrier (which also covers any weight-gradient kernels before it), and its profiling timestamp
		void EndDispatch(const std::string& shader, bool barrier)
		{
			if (barrier)
			{
				Barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

				deferredReads.clear();
				barrierPending = false;
			}

			if (profiling && (profiledDispatches.size() < MaxProfiledDispatches))
			{
				vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool, 2 + (uint32_t)profiledDispatches.size());

				profiledDispatches.push_back(profileDetail ? dispatchLabel : shader);
			}
		}

		// The barrier the weight-gradient kernels since the last one skipped, if any: for the kernels and transfers after it
		void FlushDeferredBarrier()
		{
			if (!barrierPending)
				return;

			VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
			barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
			barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

			vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier,
				0, nullptr, 0, nullptr);

			deferredReads.clear();
			barrierPending = false;
		}

		// For the kernels and transfers after it
		void Barrier(VkPipelineStageFlags sourceStage, VkAccessFlags sourceAccess)
		{
			VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
			barrier.srcAccessMask = sourceAccess;
			barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

			// Uniform buffers hold only weights, which only transfers write
			if (sourceStage == VK_PIPELINE_STAGE_TRANSFER_BIT)
				barrier.dstAccessMask |= VK_ACCESS_UNIFORM_READ_BIT;

			vkCmdPipelineBarrier(commandBuffer, sourceStage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier,
				0, nullptr, 0, nullptr);
		}

		// One reduce_partials kernel for every pending gradient. Its table, in the arena, gives each workgroup's job and
		// first gradient, then each job's partials, numPartials, count and gradients. The table stays the same from step
		// to step, so it is only copied to the GPU when it changes.
		void RecordGradientReduce()
		{
			// The partials must be complete, and the weight-gradient kernels done reading, before the table upload
			FlushDeferredBarrier();

			std::vector<uint32_t> groups;

			for (size_t job = 0; job < pendingReduces.size(); job++)
			{
				for (uint32_t first = 0; first < pendingReduces[job].count; first += GroupSize)
				{
					groups.push_back((uint32_t)job);
					groups.push_back(first);
				}
			}

			std::vector<uint32_t> table = groups;

			for (const GradientReduce& job : pendingReduces)
				table.insert(table.end(), { job.partials, job.numPartials, job.count, job.grads });

			if (table != reduceTable)
			{
				if (table.size() > reduceTableCapacity)
				{
					reduceTableOffset = arena.Allocate(table.size());
					reduceTableCapacity = table.size();
				}

				std::memcpy(HostMemory() + reduceTableOffset, table.data(), table.size() * sizeof(uint32_t));

				VkBufferCopy region{ reduceTableOffset * sizeof(float), reduceTableOffset * sizeof(float), table.size() * sizeof(uint32_t) };

				vkCmdCopyBuffer(commandBuffer, staging.buffer, memory.buffer, 1, &region);

				Barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

				reduceTable = std::move(table);
			}

			const uint32_t numGroups = (uint32_t)(groups.size() / 2);

			struct
			{
				uint32_t table, numGroups;
			} push = { reduceTableOffset, numGroups };

			Dispatch("reduce_partials", {}, push, numGroups, 1);

			pendingReduces.clear();
		}

		void CopyNow(const DeviceBuffer& source, const DeviceBuffer& dest, const std::vector<VkBufferCopy>& regions)
		{
			VkCommandBuffer copyCommands = device.AllocateCommandBuffer();

			VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
			beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

			GPU_CHECK(vkBeginCommandBuffer(copyCommands, &beginInfo));

			vkCmdCopyBuffer(copyCommands, source.buffer, dest.buffer, (uint32_t)regions.size(), regions.data());

			GPU_CHECK(vkEndCommandBuffer(copyCommands));

			device.SubmitAndWait(copyCommands);

			device.FreeCommandBuffer(copyCommands);
		}

		GpuDevice& device;
		size_t numWindows;

		size_t parameterAlignment;	// of each block, in floats (a power of 2)
		size_t parameterCapacity;
		size_t parameterSize = 0;
		bool parametersChanged = false;

		// What the command buffer holds
		enum class Recording
		{
			None,
			Started,						// being recorded (or submitted with Download() and friends' own buffers)
			WithParameterUpload,			// being recorded, starting with the parameter upload
			Reusable,						// recorded and submitted, without the parameter upload
			ReusableWithParameterUpload		// recorded and submitted, with it
		};

		Recording recording = Recording::None;
		std::vector<GradientBlock> gradientBlocks;

		GpuArena arena;

		DeviceBuffer memory;
		DeviceBuffer staging;	// host copy of memory, for parameters and transfers
		DeviceBuffer data;		// see SetData()
		DeviceBuffer upload;	// host-visible, for UploadData()

		std::unique_ptr<GpuPipelines> pipelines;

		VkQueryPool queryPool = VK_NULL_HANDLE;
		VkCommandBuffer commandBuffer = VK_NULL_HANDLE;

		bool profiling = false;
		bool profileDetail = false;
		std::string dispatchLabel;	// the last kernel's, with profileDetail
		size_t numDispatches = 0;

		// Weight-gradient kernels recorded since the last barrier (DispatchWeightGradient()): what they read, and whether
		// there are any
		std::vector<GpuRange> deferredReads;
		bool barrierPending = false;
		bool fullBarriers = false;
		bool uniformWeights = false;
		uint32_t weightGradMaxSums = 0;

		struct GradientReduce
		{
			uint32_t partials, numPartials, count, grads;
		};

		struct PartialsArea
		{
			uint32_t offset = 0;
			size_t capacity = 0;
		};

		std::vector<GradientReduce> pendingReduces;
		std::map<uint32_t, PartialsArea> partialsAreas;	// by gradient offset
		std::vector<uint32_t> reduceTable;			// as last copied to the GPU
		uint32_t reduceTableOffset = 0;
		size_t reduceTableCapacity = 0;
		std::vector<std::string> profiledDispatches;
		std::map<std::string, KernelTime> kernelTimes;
	};
}
