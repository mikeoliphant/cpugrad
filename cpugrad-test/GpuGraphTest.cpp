// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// Checks graph models on the GPU: outputs and weight gradients against the CPU's, with and without fusion

#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "GpuGraph.h"
#include "GraphTestModels.h"

using CpuBackend = CpuBackendT<float>;
using gpugrad::GpuBackend;

static const size_t NumWindows = 3;
static const size_t NumSamples = 1000;

class CpuContext : public TrainingContextT<float>
{
public:
	BatchBufferArenaT<float>& GetBufferArena() override { return arena; }

	void AddWeightGradient(float* weights, float* dWeights, size_t numWeights, float learningRateScale = 1.0f) override
	{
		(void)weights;
		(void)learningRateScale;

		std::fill(dWeights, dWeights + numWeights, 0.0f);

		blocks.push_back({ dWeights, numWeights });
	}

	std::vector<std::pair<float*, size_t>> blocks;

private:
	BatchBufferArenaT<float> arena{ 1 };	// graphs don't use scratch buffers
};

struct Data
{
	std::vector<float> Weights;
	std::vector<float> Input;		// every window's
	std::vector<float> DOutput;
};

struct Results
{
	std::vector<float> Output;
	std::vector<float> Gradients;
	size_t NumSteps = 0;
};

static std::vector<float> RandomSignal(size_t numSamples, std::mt19937& rand)
{
	std::normal_distribution<double> dist(0.0, 0.5);
	std::vector<float> signal(numSamples);

	for (float& sample : signal)
		sample = (float)dist(rand);

	return signal;
}

// Also makes the data
template <typename Model>
Results RunOnCpu(Model& model, Data& data)
{
	const size_t numInputCols = NumSamples + model.GetReceptiveField();

	CpuContext context;
	Results results;

	std::mt19937 rand(123);

	model.SetTrainingContext(&context);
	model.RandomizeWeights(rand);

	data.Weights.resize(model.GetNumWeights());

	auto it = data.Weights.begin();
	model.GetWeights(it);

	data.Input = RandomSignal(NumWindows * numInputCols, rand);
	data.DOutput = RandomSignal(NumWindows * NumSamples, rand);

	results.Output.resize(NumWindows * NumSamples);

	auto dOutput = data.DOutput;	// the model uses it as working memory

	for (size_t window = 0; window < NumWindows; window++)
	{
		ChannelBufferDynamic<float, 1> inputBuffer(data.Input.data() + (window * numInputCols), numInputCols);
		ChannelBufferDynamic<float, 1> outputBuffer(results.Output.data() + (window * NumSamples), NumSamples);
		ChannelBufferDynamic<float, 1> dOutputBuffer(dOutput.data() + (window * NumSamples), NumSamples);

		model.Forward(ChannelRowSpan<float, 1>(inputBuffer), ChannelRowSpan<float, 1>(outputBuffer));
		model.Backward(ChannelRowSpan<float, 1>(inputBuffer), ChannelRowSpan<float, 1>(dOutputBuffer), ChannelRowSpan<float, 1>(inputBuffer));
	}

	for (const auto& [dWeights, count] : context.blocks)
		results.Gradients.insert(results.Gradients.end(), dWeights, dWeights + count);

	return results;
}

template <typename Model>
Results RunOnGpu(gpugrad::GpuDevice& device, Model& model, Data& data)
{
	const size_t numInputCols = NumSamples + model.GetReceptiveField();
	const size_t floatsPerWindow = 200 * (numInputCols + 16);	// more than enough for these models

	gpugrad::GpuTrainingContext context(device, NumWindows, 2 * model.GetNumWeights(),
		(floatsPerWindow * NumWindows) + gpugrad::MaxWeightGradientFloats(NumWindows, numInputCols, model.GetNumWeights()));

	model.SetTrainingContext(&context);

	auto it = data.Weights.begin();
	model.SetWeights(it);

	gpugrad::GpuSpan<1> input;
	gpugrad::GpuSpan<1> output;
	gpugrad::GpuSpan<1> dOutput;

	context.GetBufferArena().GetBuffer(input, numInputCols);
	context.GetBufferArena().GetBuffer(output, NumSamples);
	context.GetBufferArena().GetBuffer(dOutput, NumSamples);

	context.Upload(input, data.Input.data());
	context.Upload(dOutput, data.DOutput.data());
	context.ZeroGradients();

	context.Begin();

	model.Forward(input, output);
	model.Backward(input, dOutput, input);

	context.Submit();

	Results results;

	results.NumSteps = model.GetNumSteps();
	results.Output.resize(NumWindows * NumSamples);

	context.Download(output, results.Output.data());
	context.DownloadParameters();

	for (const auto& block : context.GetGradientBlocks())
		results.Gradients.insert(results.Gradients.end(), block.dWeights.host, block.dWeights.host + block.dWeights.count);

	return results;
}

static double RelativeDifference(const std::vector<float>& a, const std::vector<float>& b)
{
	if (a.size() != b.size())
		return INFINITY;

	double squaredDifferences = 0;
	double squares = 0;

	for (size_t i = 0; i < a.size(); i++)
	{
		squaredDifferences += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
		squares += (double)b[i] * b[i];
	}

	return std::sqrt(squaredDifferences / squares);
}

template <typename CpuModel, typename GpuModel, typename... Args>
bool Check(gpugrad::GpuDevice& device, const std::string& name, Args... args)
{
	Data data;

	auto cpuModel = std::make_unique<CpuModel>(args...);
	const Results expected = RunOnCpu(*cpuModel, data);

	bool passed = true;

	for (const bool fuse : { true, false })
	{
		auto gpuModel = std::make_unique<GpuModel>(args...);

		gpuModel->SetFusion(fuse);

		const Results results = RunOnGpu(device, *gpuModel, data);

		const double outputDifference = RelativeDifference(results.Output, expected.Output);
		const double gradientDifference = RelativeDifference(results.Gradients, expected.Gradients);
		const bool same = (outputDifference < 1e-5) && (gradientDifference < 1e-5);

		std::cout << (same ? "PASS  " : "FAIL  ") << name << (fuse ? ", fused: " : ", not fused: ") << results.NumSteps << " steps, relative difference from the CPU: outputs "
			<< outputDifference << ", gradients " << gradientDifference << std::endl;

		passed &= same;
	}

	return passed;
}

int main()
{
	std::optional<gpugrad::GpuDevice> device;

	try
	{
		device.emplace();
	}
	catch (const std::exception& e)
	{
		std::cout << "Skipped, no usable GPU: " << e.what() << std::endl;

		return 0;
	}

	bool passed = true;

	for (const ActivationType activationType : { ActivationType::LeakyReLU, ActivationType::FastTanh })
	{
		const std::string name = (activationType == ActivationType::LeakyReLU) ? "LeakyReLU" : "FastTanh";

		// 4 channels can use vec4 kernels, and 3 can't
		passed &= Check<WaveNetT<CpuBackend, 3, 3, 16, 1, 2, 5>, WaveNetT<GpuBackend, 3, 3, 16, 1, 2, 5>>(*device, "WaveNet, 3 channels, " + name, activationType);
		passed &= Check<WaveNetT<CpuBackend, 4, 6, 16, 1, 7, 41>, WaveNetT<GpuBackend, 4, 6, 16, 1, 7, 41>>(*device, "WaveNet, 4 channels, " + name, activationType);
	}

	passed &= Check<OddGraphT<CpuBackend, false>, OddGraphT<GpuBackend, false>>(*device, "Odd graph");

	std::cout << (passed ? "All passed" : "FAILED") << std::endl;

	return passed ? 0 : 1;
}
