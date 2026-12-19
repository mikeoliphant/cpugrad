// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <vector>

#include "BackpropModel.h"
#include "FftConv1D.h"

namespace cpugrad
{
	// A trainable impulse response (a one-channel FIR filter) to go after another model. The first tap is fixed at 1, so that
	// its level can't trade off against the level of the model before it. The weights are the other taps, in the order they
	// happen in time. RandomizeWeights() sets them to 0, so training starts with the signal passing through unchanged.
	//
	// As with FftConv1DBackpropT, Backward() must follow the Forward() call for the same input.
	template <typename T>
	class ImpulseResponseBackpropT : public BackpropModelT<T, 1, 1>
	{
	public:
		// numTaps includes the fixed one
		ImpulseResponseBackpropT(size_t numTaps, float learningRateScale) :
			numTaps(numTaps),
			tail(CheckNumTaps(numTaps) - 1, learningRateScale)
		{
		}

		size_t GetNumTaps() const
		{
			return numTaps;
		}

		// Adds to the output
		void Forward(const ChannelRowSpan<T, 1>& input, const ChannelRowSpan<T, 1>& output) override
		{
			assert(input.GetNumCols() == (output.GetNumCols() + GetReceptiveField()));

			// The tail doesn't use the newest input sample
			tail.Forward(input.Slice(input.GetNumCols() - 1), output);

			output.AddData(input.Slice(GetReceptiveField(), output.GetNumCols()));
		}

		// Adds to dInput and to the weight gradients
		void Backward(const ChannelRowSpan<T, 1>& input, const ChannelRowSpan<T, 1>& dOutput, const ChannelRowSpan<T, 1>& dInput) override
		{
			assert(input.GetNumCols() == (dOutput.GetNumCols() + GetReceptiveField()));
			assert(input.GetNumCols() == dInput.GetNumCols());

			const size_t tailInputSize = input.GetNumCols() - 1;

			tail.Backward(input.Slice(tailInputSize), dOutput, dInput.Slice(tailInputSize));

			dInput.Slice(GetReceptiveField(), dOutput.GetNumCols()).AddData(dOutput);
		}

		size_t GetReceptiveField() override
		{
			return numTaps - 1;
		}

		size_t GetNumWeights() override
		{
			return numTaps - 1;
		}

		void RandomizeWeights(std::mt19937& rand) override
		{
			(void)rand;

			std::vector<float> weights(GetNumWeights(), 0.0f);

			auto it = weights.begin();

			SetWeights(it);
		}

		// The convolution has the oldest sample's tap first, so the order is reversed
		void SetWeights(std::vector<float>::iterator& inWeights) override
		{
			std::vector<float> reversed(inWeights, inWeights + GetNumWeights());

			std::reverse(reversed.begin(), reversed.end());

			auto it = reversed.begin();

			tail.SetWeights(it);

			inWeights += GetNumWeights();
		}

		void GetWeights(std::vector<float>::iterator& outWeights) override
		{
			auto start = outWeights;

			tail.GetWeights(outWeights);

			std::reverse(start, outWeights);
		}

		void SetTrainingContext(TrainingContextT<T>* context) override
		{
			BackpropModelT<T, 1, 1>::SetTrainingContext(context);

			tail.SetTrainingContext(context);
		}

	private:
		static size_t CheckNumTaps(size_t numTaps)
		{
			if (numTaps < 2)
				throw std::invalid_argument("An impulse response needs at least 2 taps");

			return numTaps;
		}

		size_t numTaps;
		FftConv1DBackpropDynamicT<T, 1, 1, false> tail;
	};
}
