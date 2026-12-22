// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include "GpuConvKernels.h"
#include "GpuModel.h"

namespace gpugrad
{
	// cpugrad's DenseBackpropT on the GPU: a convolution with one tap. Like it, Forward() sets the output, and
	// Backward() sets dInput.
	template <int InChannels, int OutChannels, bool DoBias>
	class GpuDenseT : public GpuModelT<InChannels, OutChannels>
	{
		using GpuModelT<InChannels, OutChannels>::trainingContext;

	public:
		void Forward(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& output) override
		{
			assert(input.GetNumCols() == output.GetNumCols());

			RecordConvForward(input, output, weights, 1, 0, DoBias, false);
		}

		// Forward(), then addend added to the last addend.GetNumCols() columns of the output, in one kernel
		void ForwardAdd(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& output, const GpuSpan<OutChannels>& addend)
		{
			assert(input.GetNumCols() == output.GetNumCols());

			RecordConvForward(input, output, weights, 1, 0, DoBias, false, addend);
		}

		// Backward(), then dAddend added to the last dAddend.GetNumCols() columns of dInput (in the dInput kernel)
		void BackwardAdd(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput, const GpuSpan<InChannels>& dInput,
			const GpuSpan<InChannels>& dAddend)
		{
			assert((input.GetNumCols() == dOutput.GetNumCols()) && (input.GetNumCols() == dInput.GetNumCols()));

			RecordConvInputGradient(dOutput, dInput, weights, 1, 0, false, dAddend);

			RecordConvWeightGradient(input, dOutput, dWeights, 1, 0, DoBias);
		}

		// BackwardAdd(), then dInput multiplied by the slope of the activation whose output is activationOutput, in the
		// dInput kernel. Only for an activation the kernel can apply (FusedConvActivation()).
		void BackwardAddActivation(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput, const GpuSpan<InChannels>& dInput,
			const GpuSpan<InChannels>& dAddend, ConvActivation activation, const GpuSpan<InChannels>& activationOutput)
		{
			assert((input.GetNumCols() == dOutput.GetNumCols()) && (input.GetNumCols() == dInput.GetNumCols()));
			assert(activation != ConvActivation::None);

			RecordConvInputGradient(dOutput, dInput, weights, 1, 0, false, dAddend, activation, activationOutput);

			RecordConvWeightGradient(input, dOutput, dWeights, 1, 0, DoBias);
		}

		void Backward(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput, const GpuSpan<InChannels>& dInput) override
		{
			assert((input.GetNumCols() == dOutput.GetNumCols()) && (input.GetNumCols() == dInput.GetNumCols()));

			RecordConvInputGradient(dOutput, dInput, weights, 1, 0, false);

			RecordConvWeightGradient(input, dOutput, dWeights, 1, 0, DoBias);
		}

		void BackwardNoDInput(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput) override
		{
			assert(input.GetNumCols() == dOutput.GetNumCols());

			RecordConvWeightGradient(input, dOutput, dWeights, 1, 0, DoBias);
		}

		size_t GetNumWeights() override
		{
			return ConvNumWeights(InChannels, OutChannels, 1, DoBias);
		}

		void SetWeights(std::vector<float>::iterator& inWeights) override
		{
			SetConvWeights(inWeights, weights.host, InChannels, OutChannels, 1, DoBias);

			trainingContext->ParametersChanged();
		}

		void GetWeights(std::vector<float>::iterator& outWeights) override
		{
			GetConvWeights(outWeights, weights.host, InChannels, OutChannels, 1, DoBias);
		}

		void SetTrainingContext(GpuTrainingContext* context) override
		{
			GpuModelT<InChannels, OutChannels>::SetTrainingContext(context);

			weights = context->AllocateParameters(GetNumWeights());
			dWeights = context->AllocateParameters(GetNumWeights());

			AddConvWeightGradients(context, weights, dWeights, InChannels, OutChannels, 1, DoBias);
		}

		// For kernels that do more than this module's own (GpuConv1DT::ForwardMixIn(), and graphs)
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
