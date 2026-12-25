// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Recording the convolution kernels, shared by GpuConv1DT and GpuDenseT (a Dense is a convolution with one tap).
// Weights are cpugrad's: each tap's Out x In matrix, column-major ([k][in][out]), then the bias [out]. Gradients have
// the same layout, and are registered with the training context as the same blocks as cpugrad's modules.

#include "Activation.h"	// cpugrad's, for ActivationType
#include "GpuOps.h"

namespace gpugrad
{
	// Samples each thread sums in the weight-gradient kernel (SAMPLES_PER_THREAD in conv_weight_grad.comp): from
	// WeightGradMinSamplesPerThread to WeightGradMaxSamplesPerThread, see WeightGradSamplesPerThread()
	constexpr uint32_t WeightGradMinSamplesPerThread = 16;
	constexpr uint32_t WeightGradMaxSamplesPerThread = 64;

	// Below this many sums in flight (workgroups x sums per thread), the weight-gradient kernel runs short of work to
	// hide memory latency, and fewer samples per thread (more workgroups) is faster
	constexpr uint64_t WeightGradMinSumsInFlight = 4096;

	// The most weight sums each thread of the weight-gradient kernel keeps (in registers). At 16 x 16 channels, all 272
	// (with the 32 inputs it loads) spilled to memory on an RX 6700, 35 times slower than 8 x 8. Halves (128) were faster
	// than quarters (64): 12 vs 19 ms a step.
	constexpr uint32_t WeightGradMaxSums = 128;

	// The same for RADV. It put arrays of more than 64 floats (256 bytes) in memory when the kernel's loops over them weren't
	// unrolled. They are now, but a higher limit hasn't been timed there.
	constexpr uint32_t WeightGradMaxSumsRadv = 64;

	// The same for Apple's GPUs. On an M2 Max (2026-12), the kernel took 4.6 ms a step at 8 x 8 channels with this, and 35.9
	// with 128.
	constexpr uint32_t WeightGradMaxSumsApple = 32;

	// The limit in use: GpuTrainingContext::SetWeightGradMaxSums()'s, or the device's default
	inline uint32_t WeightGradSumLimit(const GpuTrainingContext& context)
	{
		if (context.GetWeightGradMaxSums() > 0)
			return context.GetWeightGradMaxSums();

		if (context.GetDevice().IsApple())
			return WeightGradMaxSumsApple;

		return context.GetDevice().IsRadv() ? WeightGradMaxSumsRadv : WeightGradMaxSums;
	}

	// The output channels each workgroup of the weight-gradient kernel does: OUT_TILE in conv_weight_grad.comp. The
	// largest divisor of outChannels that keeps the weight sums to maxSums.
	inline uint32_t WeightGradOutTile(uint32_t inChannels, uint32_t outChannels, uint32_t maxSums)
	{
		uint32_t tile = outChannels;

		while ((tile > 1) && ((outChannels % tile != 0) || (tile * inChannels > maxSums)))
			tile--;

		return tile;
	}

	// More samples per thread spreads each workgroup's reduction (a subgroup add per sum, then the partials) over more
	// work, but makes fewer workgroups. The most samples that keep WeightGradMinSumsInFlight. On an RX 6700 (2026-12),
	// against 16 for every layer, this was 10-30% faster on the dilated convolutions and 1x1s with 8 or more channels
	// (64), 10% on 3 channels' (32), and kept 16 for the condition mix-ins (one input channel).
	inline uint32_t WeightGradSamplesPerThread(size_t numCols, size_t numWindows, uint32_t numGroupsZ, uint32_t sumsPerThread)
	{
		uint32_t samples = WeightGradMaxSamplesPerThread;

		while (samples > WeightGradMinSamplesPerThread)
		{
			const size_t chunkSize = (size_t)GroupSize * samples;
			const size_t numChunks = (numCols + chunkSize - 1) / chunkSize;

			if ((uint64_t)numChunks * numWindows * numGroupsZ * sumsPerThread >= WeightGradMinSumsInFlight)
				break;

			samples /= 2;
		}

		return samples;
	}

	// The most memory the weight gradients' partial sums can need (see GpuTrainingContext::AddGradientPartials()), for
	// numWeights weights over windows of at most maxCols columns
	inline size_t MaxWeightGradientFloats(size_t numWindows, size_t maxCols, size_t numWeights)
	{
		const size_t chunkSize = GroupSize * WeightGradMinSamplesPerThread;
		const size_t maxChunks = (maxCols + chunkSize - 1) / chunkSize;

		// The partials, the reduce kernel's table (two words a workgroup and four a module: at most six a weight), and
		// the alignment of each module's partials (at most 15 floats)
		return (numWindows * maxChunks * numWeights) + (21 * numWeights) + 1024;
	}

	inline size_t ConvNumWeights(int inChannels, int outChannels, int kernelSize, bool doBias)
	{
		return (size_t)kernelSize * outChannels * inChannels + (doBias ? outChannels : 0);
	}

	// A Dense of a second input mixed into a convolution's output, in the convolution's kernel (see
	// GpuConv1DT::ForwardMixIn()): its input's span (as offset and window stride, a column per output column) and weights
	struct ConvMixIn
	{
		uint32_t channels = 0;	// 0: no mix-in
		uint32_t offset = 0;
		uint32_t stride = 0;
		uint32_t weights = 0;
		bool doBias = false;
	};

	// An activation the convolution kernels can apply themselves (ACTIVATION in conv_forward.comp and
	// conv_input_grad.comp), with the same math as activation.comp's
	enum class ConvActivation : uint32_t
	{
		None = 0,
		LeakyReLU = 1
	};

	// The activation the convolution kernels can apply in place of a separate activation kernel, if any
	inline ConvActivation FusedConvActivation(cpugrad::ActivationType type)
	{
		return (type == cpugrad::ActivationType::LeakyReLU) ? ConvActivation::LeakyReLU : ConvActivation::None;
	}

	// output (+)= conv(input), then (if it has columns) addend added to the last addend.GetNumCols() columns of output,
	// then (if it has channels) the mix-in added. Then (if any) the activation applied, and the output's last
	// tailTo.GetNumCols() columns added to tailTo.
	template <int InChannels, int OutChannels>
	void RecordConvForward(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& output, const GpuParameters& weights,
		int kernelSize, int dilation, bool doBias, bool accumulate, const GpuSpan<OutChannels>& addend = GpuSpan<OutChannels>(), const ConvMixIn& mix = ConvMixIn(),
		ConvActivation activation = ConvActivation::None, const GpuSpan<OutChannels>& tailTo = GpuSpan<OutChannels>())
	{
		assert(addend.GetNumCols() <= output.GetNumCols());
		assert(tailTo.GetNumCols() <= output.GetNumCols());

		struct
		{
			uint32_t inOffset, inStride, outOffset, outStride, numCols, weights, addOffset, addStride, addCols, mixOffset, mixStride, mixWeights,
				tailOffset, tailStride, tailCols;
		} push = { input.GetOffset(), input.GetWindowStride(), output.GetOffset(), output.GetWindowStride(), (uint32_t)output.GetNumCols(), weights.offset,
			addend.GetOffset(), addend.GetWindowStride(), (uint32_t)addend.GetNumCols(), mix.offset, mix.stride, mix.weights,
			tailTo.GetOffset(), tailTo.GetWindowStride(), (uint32_t)tailTo.GetNumCols() };

		const bool add = (addend.GetNumCols() > 0);
		const bool tail = (tailTo.GetNumCols() > 0);

		// vec4 access where the channels and every offset involved allow it
		const bool vecIn = ((InChannels % 4) == 0) && Vec4Aligned({ input.GetOffset(), input.GetWindowStride() });
		const bool vecOut = ((OutChannels % 4) == 0) && Vec4Aligned({ output.GetOffset(), output.GetWindowStride(), weights.offset }) &&
			((mix.channels == 0) || Vec4Aligned({ mix.weights })) && (!add || Vec4Aligned({ addend.GetOffset(), addend.GetWindowStride() })) &&
			(!tail || Vec4Aligned({ tailTo.GetOffset(), tailTo.GetWindowStride() }));

		GpuTrainingContext* context = output.GetContext();

		const bool uniformWeights = context->BindUniformWeights(weights.offset, ConvNumWeights(InChannels, OutChannels, kernelSize, doBias),
			mix.weights, (mix.channels > 0) ? ConvNumWeights((int)mix.channels, OutChannels, 1, mix.doBias) : 0);

		context->DispatchWrites({ context->RangeOf(output), context->RangeOf(tailTo) }, "conv_forward",
			{ InChannels, OutChannels, (uint32_t)kernelSize, (uint32_t)dilation, doBias, accumulate, add, mix.channels, mix.doBias, (uint32_t)activation, tail, vecIn, vecOut, uniformWeights },
			push, NumGroups(output.GetNumCols()), (uint32_t)context->GetNumWindows());
	}

	// dInput (+)= conv^T(dOutput), then (if it has columns) dAddend added to the last dAddend.GetNumCols() columns of
	// dInput. Then (if any) multiplied by the slope of the activation whose output is activationOutput (a column per
	// dInput column), as its backward from output would.
	template <int InChannels, int OutChannels>
	void RecordConvInputGradient(const GpuSpan<OutChannels>& dOutput, const GpuSpan<InChannels>& dInput, const GpuParameters& weights,
		int kernelSize, int dilation, bool accumulate, const GpuSpan<InChannels>& dAddend = GpuSpan<InChannels>(),
		ConvActivation activation = ConvActivation::None, const GpuSpan<InChannels>& activationOutput = GpuSpan<InChannels>())
	{
		assert(dAddend.GetNumCols() <= dInput.GetNumCols());
		assert((activation == ConvActivation::None) || (activationOutput.GetNumCols() == dInput.GetNumCols()));

		struct
		{
			uint32_t dOutOffset, dOutStride, dInOffset, dInStride, numOutCols, numInCols, weights, addOffset, addStride, addCols, actOffset, actStride;
		} push = { dOutput.GetOffset(), dOutput.GetWindowStride(), dInput.GetOffset(), dInput.GetWindowStride(),
			(uint32_t)dOutput.GetNumCols(), (uint32_t)dInput.GetNumCols(), weights.offset, dAddend.GetOffset(), dAddend.GetWindowStride(),
			(uint32_t)dAddend.GetNumCols(), activationOutput.GetOffset(), activationOutput.GetWindowStride() };

		const bool add = (dAddend.GetNumCols() > 0);

		// vec4 access where the channels and every offset involved allow it
		const bool vecIn = ((InChannels % 4) == 0) && Vec4Aligned({ dInput.GetOffset(), dInput.GetWindowStride() }) &&
			(!add || Vec4Aligned({ dAddend.GetOffset(), dAddend.GetWindowStride() })) &&
			((activation == ConvActivation::None) || Vec4Aligned({ activationOutput.GetOffset(), activationOutput.GetWindowStride() }));
		const bool vecOut = ((OutChannels % 4) == 0) && Vec4Aligned({ dOutput.GetOffset(), dOutput.GetWindowStride(), weights.offset });

		GpuTrainingContext* context = dInput.GetContext();

		const bool uniformWeights = context->BindUniformWeights(weights.offset, ConvNumWeights(InChannels, OutChannels, kernelSize, false));

		context->DispatchWrites({ context->RangeOf(dInput) }, "conv_input_grad",
			{ InChannels, OutChannels, (uint32_t)kernelSize, (uint32_t)dilation, accumulate, add, (uint32_t)activation, vecIn, vecOut, uniformWeights }, push,
			NumGroups(dInput.GetNumCols()), (uint32_t)context->GetNumWindows());
	}

	// dWeights += weight gradients over every window: per-chunk partial sums here, added to dWeights at the end of the
	// submit (with every other module's)
	template <int InChannels, int OutChannels>
	void RecordConvWeightGradient(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput, const GpuParameters& dWeights,
		int kernelSize, int dilation, bool doBias)
	{
		GpuTrainingContext* context = dOutput.GetContext();

		const uint32_t numWindows = (uint32_t)context->GetNumWindows();
		const uint32_t outTile = WeightGradOutTile(InChannels, OutChannels, WeightGradSumLimit(*context));
		const uint32_t numTiles = OutChannels / outTile;
		const uint32_t samplesPerThread = WeightGradSamplesPerThread(dOutput.GetNumCols(), numWindows, (uint32_t)kernelSize * numTiles,
			outTile * InChannels);

		// vec4 access where the channels and every offset involved allow it
		const bool vecIn = ((InChannels % 4) == 0) && Vec4Aligned({ input.GetOffset(), input.GetWindowStride() });
		const bool vecOut = ((OutChannels % 4) == 0) && ((outTile % 4) == 0) && Vec4Aligned({ dOutput.GetOffset(), dOutput.GetWindowStride() });

		const uint32_t chunkSize = GroupSize * samplesPerThread;
		const uint32_t numChunks = (uint32_t)((dOutput.GetNumCols() + chunkSize - 1) / chunkSize);

		const uint32_t partials = context->AddGradientPartials(dWeights, (size_t)numWindows * numChunks);

		struct
		{
			uint32_t inOffset, inStride, dOutOffset, dOutStride, numCols, partials, numChunks;
		} sumPush = { input.GetOffset(), input.GetWindowStride(), dOutput.GetOffset(), dOutput.GetWindowStride(), (uint32_t)dOutput.GetNumCols(),
			partials, numChunks };

		context->DispatchWeightGradient({ context->RangeOf(input), context->RangeOf(dOutput) }, "conv_weight_grad",
			{ InChannels, OutChannels, (uint32_t)kernelSize, (uint32_t)dilation, doBias, samplesPerThread, outTile, vecIn, vecOut },
			sumPush, numChunks, numWindows, (uint32_t)kernelSize * numTiles);
	}

	// One gradient block per tap, then one for the bias: the blocks cpugrad's Conv1DBackpropT and DenseBackpropT
	// register, so the GPU's gradients and a cpugrad optimizer's match block for block
	inline void AddConvWeightGradients(GpuTrainingContext* context, const GpuParameters& weights, const GpuParameters& dWeights,
		int inChannels, int outChannels, int kernelSize, bool doBias)
	{
		const size_t tapWeights = (size_t)inChannels * outChannels;

		for (int k = 0; k < kernelSize; k++)
			context->AddWeightGradient(weights.Part(k * tapWeights, tapWeights), dWeights.Part(k * tapWeights, tapWeights));

		if (doBias)
			context->AddWeightGradient(weights.Part(kernelSize * tapWeights, outChannels), dWeights.Part(kernelSize * tapWeights, outChannels));
	}

	// Weights from cpugrad's serialization order ([out][in][k], then the bias) to the GPU's, and back
	inline size_t ConvWeightIndex(int inChannels, int outChannels, int k, int o, int i)
	{
		return ((size_t)k * inChannels + i) * outChannels + o;
	}

	inline void SetConvWeights(std::vector<float>::iterator& inWeights, float* weights, int inChannels, int outChannels, int kernelSize, bool doBias)
	{
		for (int o = 0; o < outChannels; o++)
			for (int i = 0; i < inChannels; i++)
				for (int k = 0; k < kernelSize; k++)
					weights[ConvWeightIndex(inChannels, outChannels, k, o, i)] = *(inWeights++);

		if (doBias)
		{
			for (int o = 0; o < outChannels; o++)
				weights[(size_t)kernelSize * outChannels * inChannels + o] = *(inWeights++);
		}
	}

	inline void GetConvWeights(std::vector<float>::iterator& outWeights, const float* weights, int inChannels, int outChannels, int kernelSize, bool doBias)
	{
		for (int o = 0; o < outChannels; o++)
			for (int i = 0; i < inChannels; i++)
				for (int k = 0; k < kernelSize; k++)
					*(outWeights++) = weights[ConvWeightIndex(inChannels, outChannels, k, o, i)];

		if (doBias)
		{
			for (int o = 0; o < outChannels; o++)
				*(outWeights++) = weights[(size_t)kernelSize * outChannels * inChannels + o];
		}
	}
}
