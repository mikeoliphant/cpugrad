// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include "GpuConvKernels.h"
#include "GpuDense.h"
#include "GpuModel.h"

namespace gpugrad
{
	// cpugrad's Conv1DBackpropT on the GPU. Like it, Forward() adds to the output, and Backward() adds to dInput.
	template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation>
	class GpuConv1DT : public GpuModelT<InChannels, OutChannels>
	{
		using GpuModelT<InChannels, OutChannels>::trainingContext;

	public:
		void Forward(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& output) override
		{
			assert(input.GetNumCols() == (output.GetNumCols() + GetReceptiveField()));

			RecordConvForward(input, output, weights, KernelSize, Dilation, DoBias, true);
		}

		void Backward(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput, const GpuSpan<InChannels>& dInput) override
		{
			assert(input.GetNumCols() == (dOutput.GetNumCols() + GetReceptiveField()));
			assert(input.GetNumCols() == dInput.GetNumCols());

			RecordConvWeightGradient(input, dOutput, dWeights, KernelSize, Dilation, DoBias);

			RecordConvInputGradient(dOutput, dInput, weights, KernelSize, Dilation, true);
		}

		// output = conv(input) + mixIn(mixInput), in one kernel: the same as mixIn.Forward(mixInput, output), then
		// Forward(input, output). The output is set, not added to. (The backends' Conv1DForwardMixIn().)
		template <int MixChannels, bool MixBias>
		void ForwardMixIn(const GpuSpan<InChannels>& input, GpuDenseT<MixChannels, OutChannels, MixBias>& mixIn, const GpuSpan<MixChannels>& mixInput,
			const GpuSpan<OutChannels>& output)
		{
			assert(input.GetNumCols() == (output.GetNumCols() + GetReceptiveField()));
			assert(mixInput.GetNumCols() == output.GetNumCols());

			const ConvMixIn mix = { (uint32_t)MixChannels, mixInput.GetOffset(), mixInput.GetWindowStride(), mixIn.GetParameters().offset, MixBias };

			RecordConvForward(input, output, weights, KernelSize, Dilation, DoBias, false, GpuSpan<OutChannels>(), mix);
		}

		// ForwardMixIn(), then the activation applied to the output, and the output's last tailTo.GetNumCols() columns
		// added to tailTo, in the same kernel. Only for an activation the kernel can apply (FusedConvActivation()).
		template <int MixChannels, bool MixBias>
		void ForwardMixInActivation(const GpuSpan<InChannels>& input, GpuDenseT<MixChannels, OutChannels, MixBias>& mixIn, const GpuSpan<MixChannels>& mixInput,
			ConvActivation activation, const GpuSpan<OutChannels>& output, const GpuSpan<OutChannels>& tailTo)
		{
			assert(input.GetNumCols() == (output.GetNumCols() + GetReceptiveField()));
			assert(mixInput.GetNumCols() == output.GetNumCols());
			assert(activation != ConvActivation::None);

			const ConvMixIn mix = { (uint32_t)MixChannels, mixInput.GetOffset(), mixInput.GetWindowStride(), mixIn.GetParameters().offset, MixBias };

			RecordConvForward(input, output, weights, KernelSize, Dilation, DoBias, false, GpuSpan<OutChannels>(), mix, activation, tailTo);
		}

		// dInput = the input gradient (set, not added to), plus dAddend in its last dAddend.GetNumCols() columns, in one
		// kernel
		void BackwardAdd(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput, const GpuSpan<InChannels>& dInput,
			const GpuSpan<InChannels>& dAddend)
		{
			assert(input.GetNumCols() == (dOutput.GetNumCols() + GetReceptiveField()));
			assert(input.GetNumCols() == dInput.GetNumCols());

			RecordConvWeightGradient(input, dOutput, dWeights, KernelSize, Dilation, DoBias);

			RecordConvInputGradient(dOutput, dInput, weights, KernelSize, Dilation, false, dAddend);
		}

		size_t GetNumFeatures() override
		{
			return InChannels * KernelSize;
		}

		size_t GetReceptiveField() override
		{
			return (KernelSize - 1) * Dilation;
		}

		size_t GetNumWeights() override
		{
			return ConvNumWeights(InChannels, OutChannels, KernelSize, DoBias);
		}

		void SetWeights(std::vector<float>::iterator& inWeights) override
		{
			SetConvWeights(inWeights, weights.host, InChannels, OutChannels, KernelSize, DoBias);

			trainingContext->ParametersChanged();
		}

		void GetWeights(std::vector<float>::iterator& outWeights) override
		{
			GetConvWeights(outWeights, weights.host, InChannels, OutChannels, KernelSize, DoBias);
		}

		void SetTrainingContext(GpuTrainingContext* context) override
		{
			GpuModelT<InChannels, OutChannels>::SetTrainingContext(context);

			weights = context->AllocateParameters(GetNumWeights());
			dWeights = context->AllocateParameters(GetNumWeights());

			AddConvWeightGradients(context, weights, dWeights, InChannels, OutChannels, KernelSize, DoBias);
		}

		// For kernels that do more than this module's own (graphs)
		const GpuParameters& GetParameters() const
		{
			return weights;
		}

		const GpuParameters& GetParameterGradients() const
		{
			return dWeights;
		}

	private:
		GpuParameters weights;
		GpuParameters dWeights;
	};
}
