// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// Checks graph models on the CPU: every weight's gradient against a numerical one, and how many steps are left after
// fusion

#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "GraphTestModels.h"

using Backend = CpuBackendT<double>;

class TestContext : public TrainingContextT<double>
{
public:
	struct Block
	{
		double* Weights;
		double* DWeights;
		size_t NumWeights;
	};

	BatchBufferArenaT<double>& GetBufferArena() override { return arena; }

	void AddWeightGradient(double* weights, double* dWeights, size_t numWeights, float learningRateScale = 1.0f) override
	{
		(void)learningRateScale;

		blocks.push_back({ weights, dWeights, numWeights });

		std::fill(dWeights, dWeights + numWeights, 0.0);
	}

	std::vector<Block> blocks;

private:
	BatchBufferArenaT<double> arena{ 1 };	// graphs don't use scratch buffers
};

static bool Report(const std::string& name, bool passed, const std::string& details)
{
	std::cout << (passed ? "PASS  " : "FAIL  ") << name << ": " << details << std::endl;

	return passed;
}

static std::vector<double> RandomSignal(size_t numSamples, std::mt19937& rand)
{
	std::normal_distribution<double> dist(0.0, 0.5);
	std::vector<double> signal(numSamples);

	for (double& sample : signal)
		sample = dist(rand);

	return signal;
}

// The loss is the output times fixed random numbers, so those are its gradient. expectedSteps: 0 if it doesn't matter.
template <typename Model, typename... Args>
bool Check(const std::string& name, size_t expectedSteps, Args... args)
{
	const size_t numSamples = 60;
	const double delta = 1e-6;

	auto model = std::make_unique<Model>(args...);
	TestContext context;

	model->SetTrainingContext(&context);

	std::mt19937 rand(5);

	model->RandomizeWeights(rand);

	auto input = RandomSignal(numSamples + model->GetReceptiveField(), rand);
	const auto dOutput = RandomSignal(numSamples, rand);
	std::vector<double> output(numSamples);

	ChannelBufferDynamic<double, 1> inputBuffer(input.data(), input.size());
	ChannelBufferDynamic<double, 1> outputBuffer(output.data(), output.size());

	auto loss = [&]()
	{
		model->Forward(ChannelRowSpan<double, 1>(inputBuffer), ChannelRowSpan<double, 1>(outputBuffer));

		double sum = 0;

		for (size_t i = 0; i < numSamples; i++)
			sum += output[i] * dOutput[i];

		return sum;
	};

	loss();

	auto dOutputCopy = dOutput;	// the model uses it as working memory
	ChannelBufferDynamic<double, 1> dOutputBuffer(dOutputCopy.data(), dOutputCopy.size());

	model->Backward(ChannelRowSpan<double, 1>(inputBuffer), ChannelRowSpan<double, 1>(dOutputBuffer), ChannelRowSpan<double, 1>(inputBuffer));

	double squaredErrors = 0;
	double squaredGradients = 0;
	size_t numWeights = 0;

	for (auto& block : context.blocks)
	{
		for (size_t i = 0; i < block.NumWeights; i++)
		{
			const double original = block.Weights[i];

			block.Weights[i] = original + delta;
			const double up = loss();

			block.Weights[i] = original - delta;
			const double down = loss();

			block.Weights[i] = original;

			const double error = block.DWeights[i] - ((up - down) / (2 * delta));

			squaredErrors += error * error;
			squaredGradients += block.DWeights[i] * block.DWeights[i];
			numWeights++;
		}
	}

	const double relative = std::sqrt(squaredErrors / squaredGradients);
	const size_t numSteps = model->GetNumSteps();

	bool passed = Report(name + ", gradients", relative < 1e-6, std::to_string(numWeights) + " weights, relative difference " + std::to_string(relative * 1e9) + "e-9");

	if (expectedSteps != 0)
		passed &= Report(name + ", fusion", numSteps == expectedSteps, std::to_string(numSteps) + " steps, expected " + std::to_string(expectedSteps));

	return passed;
}

// Scaling by a variable follows it after the graph is made
static bool CheckVariableScale()
{
	WaveNetT<Backend, 3, 3, 16, 1, 2, 5> model;
	TestContext context;

	model.SetTrainingContext(&context);

	std::mt19937 rand(5);

	model.RandomizeWeights(rand);

	auto input = RandomSignal(60 + model.GetReceptiveField(), rand);
	std::vector<double> before(60);
	std::vector<double> after(60);

	ChannelBufferDynamic<double, 1> inputBuffer(input.data(), input.size());
	ChannelBufferDynamic<double, 1> beforeBuffer(before.data(), before.size());
	ChannelBufferDynamic<double, 1> afterBuffer(after.data(), after.size());

	model.SetHeadScale(0.5f);
	model.Forward(ChannelRowSpan<double, 1>(inputBuffer), ChannelRowSpan<double, 1>(beforeBuffer));

	model.SetHeadScale(1.0f);
	model.Forward(ChannelRowSpan<double, 1>(inputBuffer), ChannelRowSpan<double, 1>(afterBuffer));

	bool passed = (before[0] != 0);

	for (size_t i = 0; i < before.size(); i++)
		passed &= (after[i] == (2 * before[i]));

	return Report("Variable scale", passed, "the output follows it");
}

int main()
{
	using WaveNet = WaveNetT<Backend, 3, 3, 16, 1, 2, 5>;

	const size_t numLayers = WaveNet::NumLayers;

	bool passed = true;

	// Each layer's kernels. LeakyReLU forward: [mix-in, conv, activation, add to the head sum] and [1x1, residual]. Backward:
	// [1x1, add the head's gradient, activation], mix-in and conv. The last layer has no 1x1 (nothing uses it), and its
	// activation's backward is on its own. Outside the layers, forward: rechannel, zeroing the head sum, head conv and scale.
	// Backward: the same without the zeroing.
	passed &= Check<WaveNet>("WaveNet, LeakyReLU", ((2 * numLayers) - 1) + (3 * numLayers) + 4 + 3, ActivationType::LeakyReLU);

	// FastTanh's activation has its own kernel, forward and backward
	passed &= Check<WaveNet>("WaveNet, FastTanh", ((3 * numLayers) - 1) + ((4 * numLayers) - 1) + 4 + 3, ActivationType::FastTanh);

	passed &= Check<WaveNetT<Backend, 3, 3, 40, 1, 2, 5>>("WaveNet, FFT head", ((2 * numLayers) - 1) + (3 * numLayers) + 4 + 3);
	passed &= CheckVariableScale();
	passed &= Check<GatedGraphT<Backend, 4, 6, 3, 1, 2, 4>>("Gated WaveNet", 0);
	passed &= Check<OddGraphT<Backend, true>>("Odd graph", 0);

	std::cout << (passed ? "All passed" : "FAILED") << std::endl;

	return passed ? 0 : 1;
}
