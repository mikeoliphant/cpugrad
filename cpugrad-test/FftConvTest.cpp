// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// Checks FftConv1DBackpropT against Conv1DBackpropT (output, weight gradients and input gradients), and times both.
// Also checks ImpulseResponseBackpropT against a direct calculation. Returns 1 if they differ by more than rounding.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "Conv1D.h"
#include "FftConv1D.h"
#include "ImpulseResponse.h"

using namespace cpugrad;

static constexpr size_t NumSamplesOut = 8192;	// the trainer's segment size

// Gives a layer its buffers, and collects its weight gradients
class TestContext : public TrainingContextT<float>
{
public:
	BatchBufferArenaT<float>& GetBufferArena() override
	{
		return arena;
	}

	void AddWeightGradient(float* weights, float* dWeights, size_t numWeights, float learningRateScale = 1.0f) override
	{
		(void)weights;
		(void)learningRateScale;

		gradients.emplace_back(dWeights, numWeights);
	}

	void ResetGradients()
	{
		for (auto& [dWeights, numWeights] : gradients)
			std::fill(dWeights, dWeights + numWeights, 0.0f);
	}

	// The gradients in the order they were added
	std::vector<float> GetGradients() const
	{
		std::vector<float> all;

		for (const auto& [dWeights, numWeights] : gradients)
			all.insert(all.end(), dWeights, dWeights + numWeights);

		return all;
	}

private:
	BatchBufferArenaT<float> arena{ 1 };
	std::vector<std::pair<float*, size_t>> gradients;
};

struct Result
{
	std::vector<float> Output;
	std::vector<float> DWeights;
	std::vector<float> DInput;
	double Milliseconds = 0;	// the best forward plus backward
};

static double RelativeError(const std::vector<float>& values, const std::vector<float>& expected)
{
	double error = 0;
	double total = 0;

	for (size_t i = 0; i < expected.size(); i++)
	{
		error += std::pow((double)values[i] - expected[i], 2);
		total += std::pow((double)expected[i], 2);
	}

	return std::sqrt(error / total);
}

template <typename Layer, int InChannels, int OutChannels>
static Result RunLayer(int rounds)
{
	auto layer = std::make_unique<Layer>();
	TestContext context;

	layer->SetTrainingContext(&context);

	std::mt19937 rand(123);
	std::normal_distribution<float> dist;

	layer->RandomizeWeights(rand);

	const size_t numSamplesIn = NumSamplesOut + layer->GetReceptiveField();

	ChannelBufferDynamic<float, InChannels> input;
	ChannelBufferDynamic<float, InChannels> dInput;
	ChannelBufferDynamic<float, OutChannels> output;
	ChannelBufferDynamic<float, OutChannels> dOutput;

	context.GetBufferArena().GetBuffer(input, numSamplesIn);
	context.GetBufferArena().GetBuffer(dInput, numSamplesIn);
	context.GetBufferArena().GetBuffer(output, NumSamplesOut);
	context.GetBufferArena().GetBuffer(dOutput, NumSamplesOut);

	std::generate(input.GetData(), input.GetData() + input.GetSize(), [&] { return dist(rand); });
	std::generate(dOutput.GetData(), dOutput.GetData() + dOutput.GetSize(), [&] { return dist(rand); });

	Result result;

	result.Milliseconds = 1e9;

	for (int round = 0; round < rounds; round++)
	{
		// The layers add to these, so start them at a value that has to survive
		std::fill(output.GetData(), output.GetData() + output.GetSize(), 0.5f);
		std::fill(dInput.GetData(), dInput.GetData() + dInput.GetSize(), 0.25f);

		context.ResetGradients();

		auto start = std::chrono::steady_clock::now();

		layer->Forward(input, output);
		layer->Backward(input, dOutput, dInput);

		const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

		result.Milliseconds = std::min(result.Milliseconds, elapsed);
	}

	result.Output.assign(output.GetData(), output.GetData() + output.GetSize());
	result.DInput.assign(dInput.GetData(), dInput.GetData() + dInput.GetSize());
	result.DWeights = context.GetGradients();

	return result;
}

// Conv1DBackpropT's gradients are in tap, input channel, output channel order: reorder them like FftConv1DBackpropT's
template <int InChannels, int OutChannels, int KernelSize>
static std::vector<float> ReorderGradients(const std::vector<float>& direct)
{
	std::vector<float> reordered;

	for (size_t i = 0; i < OutChannels; i++)
		for (size_t j = 0; j < InChannels; j++)
			for (size_t k = 0; k < KernelSize; k++)
				reordered.push_back(direct[(((k * InChannels) + j) * OutChannels) + i]);

	reordered.insert(reordered.end(), direct.end() - OutChannels, direct.end());	// the bias

	return reordered;
}

template <int InChannels, int OutChannels, int KernelSize>
static bool Test()
{
	constexpr int rounds = 50;
	constexpr double tolerance = 1e-5;

	Result direct = RunLayer<Conv1DBackpropT<float, InChannels, OutChannels, KernelSize, true, 1>, InChannels, OutChannels>(rounds);
	Result fftDouble = RunLayer<FftConv1DBackpropT<float, InChannels, OutChannels, KernelSize, true, double>, InChannels, OutChannels>(rounds);
	Result fftFloat = RunLayer<FftConv1DBackpropT<float, InChannels, OutChannels, KernelSize, true, float>, InChannels, OutChannels>(rounds);

	direct.DWeights = ReorderGradients<InChannels, OutChannels, KernelSize>(direct.DWeights);

	printf("%d -> %d channels, %4d taps: direct %7.3f ms, FFT double %6.3f ms, FFT float %6.3f ms\n", InChannels, OutChannels, KernelSize, direct.Milliseconds, fftDouble.Milliseconds, fftFloat.Milliseconds);

	bool passed = true;

	for (const auto& [name, fft] : { std::pair<const char*, const Result&>("double", fftDouble), std::pair<const char*, const Result&>("float", fftFloat) })
	{
		const double outputError = RelativeError(fft.Output, direct.Output);
		const double dWeightsError = RelativeError(fft.DWeights, direct.DWeights);
		const double dInputError = RelativeError(fft.DInput, direct.DInput);

		const bool ok = (std::max({ outputError, dWeightsError, dInputError }) < tolerance);

		printf("    %-6s vs direct: output %.1e, weight gradients %.1e, input gradients %.1e%s\n", name, outputError, dWeightsError, dInputError, ok ? "" : "  FAILED");

		passed = passed && ok;
	}

	return passed;
}

// The impulse response against its definition: the input, plus each weight times the input that many samples (from 1) earlier
static bool TestImpulseResponse(size_t numTaps)
{
	ImpulseResponseBackpropT<float> layer(numTaps, 1.0f);
	TestContext context;

	layer.SetTrainingContext(&context);

	std::mt19937 rand(123);
	std::normal_distribution<float> dist;

	const size_t numWeights = numTaps - 1;
	const size_t numSamplesIn = NumSamplesOut + numWeights;

	std::vector<float> weights(numWeights);
	std::generate(weights.begin(), weights.end(), [&] { return 0.1f * dist(rand); });

	auto setIt = weights.begin();
	layer.SetWeights(setIt);

	std::vector<float> readBack(numWeights);

	auto getIt = readBack.begin();
	layer.GetWeights(getIt);

	ChannelBufferDynamic<float, 1> input;
	ChannelBufferDynamic<float, 1> dInput;
	ChannelBufferDynamic<float, 1> output;
	ChannelBufferDynamic<float, 1> dOutput;

	context.GetBufferArena().GetBuffer(input, numSamplesIn);
	context.GetBufferArena().GetBuffer(dInput, numSamplesIn);
	context.GetBufferArena().GetBuffer(output, NumSamplesOut);
	context.GetBufferArena().GetBuffer(dOutput, NumSamplesOut);

	std::generate(input.GetData(), input.GetData() + numSamplesIn, [&] { return dist(rand); });
	std::generate(dOutput.GetData(), dOutput.GetData() + NumSamplesOut, [&] { return dist(rand); });

	// The layer adds to these
	std::fill(output.GetData(), output.GetData() + NumSamplesOut, 0.5f);
	std::fill(dInput.GetData(), dInput.GetData() + numSamplesIn, 0.25f);

	layer.Forward(input, output);
	layer.Backward(input, dOutput, dInput);

	std::vector<double> expectedOutput(NumSamplesOut, 0.5);
	std::vector<double> expectedDInput(numSamplesIn, 0.25);
	std::vector<double> expectedDWeights(numWeights, 0.0);

	for (size_t t = 0; t < NumSamplesOut; t++)
	{
		const size_t newest = t + numWeights;

		for (size_t delay = 0; delay < numTaps; delay++)
		{
			const double tap = (delay == 0) ? 1.0 : weights[delay - 1];

			expectedOutput[t] += tap * input(0, newest - delay);
			expectedDInput[newest - delay] += tap * dOutput(0, t);

			if (delay > 0)
				expectedDWeights[delay - 1] += (double)dOutput(0, t) * input(0, newest - delay);
		}
	}

	// The gradients are in the convolution's order, oldest sample first
	std::vector<float> dWeights = context.GetGradients();
	std::reverse(dWeights.begin(), dWeights.end());

	auto relativeError = [](const float* values, const std::vector<double>& expected)
	{
		return RelativeError(std::vector<float>(values, values + expected.size()), std::vector<float>(expected.begin(), expected.end()));
	};

	const double outputError = relativeError(output.GetData(), expectedOutput);
	const double dWeightsError = relativeError(dWeights.data(), expectedDWeights);
	const double dInputError = relativeError(dInput.GetData(), expectedDInput);

	const bool ok = (std::max({ outputError, dWeightsError, dInputError }) < 1e-5) && (readBack == weights);

	printf("Impulse response, %4zu taps: output %.1e, weight gradients %.1e, input gradients %.1e%s\n", numTaps, outputError, dWeightsError, dInputError, ok ? "" : "  FAILED");

	return ok;
}

int main()
{
	bool passed = true;

	for (size_t numTaps : { 2, 3, 256, 1000, 1024 })
		passed &= TestImpulseResponse(numTaps);

	passed &= Test<1, 1, 16>();
	passed &= Test<1, 1, 64>();
	passed &= Test<1, 1, 256>();
	passed &= Test<1, 1, 1024>();

	passed &= Test<3, 1, 16>();
	passed &= Test<3, 1, 64>();
	passed &= Test<3, 1, 256>();
	passed &= Test<3, 1, 1024>();

	passed &= Test<8, 1, 64>();
	passed &= Test<8, 1, 256>();

	passed &= Test<2, 3, 100>();	// several output channels, and an uneven size

	printf("%s\n", passed ? "Passed" : "FAILED");

	return passed ? 0 : 1;
}
