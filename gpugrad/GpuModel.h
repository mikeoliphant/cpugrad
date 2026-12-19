// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Base class of GPU modules: cpugrad's BackpropModelT interface, on GPU spans. Forward() and Backward() record
// kernels into the training context's command buffer rather than computing on the spot.

#include <cmath>
#include <random>
#include <vector>

#include "GpuOps.h"

namespace gpugrad
{
	template <int InChannels, int OutChannels>
	class GpuModelT
	{
	public:
		virtual ~GpuModelT()
		{
		}

		virtual void Forward(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& output)
		{
			(void)input;
			(void)output;
		}

		virtual void Backward(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput, const GpuSpan<InChannels>& dInput)
		{
			(void)input;
			(void)dOutput;
			(void)dInput;
		}

		virtual void BackwardNoDInput(const GpuSpan<InChannels>& input, const GpuSpan<OutChannels>& dOutput)
		{
			(void)input;
			(void)dOutput;
		}

		virtual size_t GetReceptiveField()
		{
			return 0;
		}

		virtual size_t GetNumWeights()
		{
			return 0;
		}

		// Not used on the GPU (the arena is sized up front), but models written for both backends override it
		virtual size_t GetMaxScratchBufferSize(size_t inputBufferSize)
		{
			(void)inputBufferSize;

			return 0;
		}

		virtual size_t GetNumFeatures()
		{
			return InChannels;
		}

		// The same initialization as cpugrad's BackpropModelBaseT
		virtual void RandomizeWeights(std::mt19937& rand)
		{
			const double bound = 1.0 / std::sqrt((double)GetNumFeatures());

			std::uniform_real_distribution<double> dist(-bound, bound);

			std::vector<float> weights(GetNumWeights());

			for (float& weight : weights)
				weight = (float)dist(rand);

			auto it = weights.begin();

			SetWeights(it);
		}

		// Weights in the same order as the matching cpugrad module. Set the training context first: the weights live in
		// its memory.
		virtual void SetWeights(std::vector<float>::iterator& inWeights)
		{
			(void)inWeights;
		}

		virtual void GetWeights(std::vector<float>::iterator& outWeights)
		{
			(void)outWeights;
		}

		virtual void SetTrainingContext(GpuTrainingContext* context)
		{
			trainingContext = context;
		}

	protected:
		GpuTrainingContext* trainingContext = nullptr;
	};
}
