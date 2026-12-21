// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// Trains small models from start to finish on the CPU, on problems they can solve, and checks the scratch buffers that
// training uses

#include <algorithm>
#include <format>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include "Dataset.h"
#include "GraphTestModels.h"
#include "ModelTrainer.h"

using namespace cpugrad;

static bool Report(const std::string& name, bool passed, const std::string& details)
{
	std::cout << (passed ? "PASS  " : "FAIL  ") << name << ": " << details << std::endl;

	return passed;
}

static bool CheckScratchBuffers()
{
	BatchBufferArenaT<float> arena;

	auto small = arena.GetScratchBuffer<1>(100);
	auto second = arena.GetScratchBuffer<1>(100);

	bool threw = false;

	try
	{
		arena.FreeScratchBuffer(small);
	}
	catch (const std::runtime_error&)
	{
		threw = true;
	}

	bool passed = Report("Scratch buffers, order", threw, "freeing one that isn't the last is an error");

	arena.FreeScratchBuffer(second);
	arena.FreeScratchBuffer(small);

	// Bigger than what the first place in the stack has
	auto big = arena.GetScratchBuffer<16>(1000);
	auto next = arena.GetScratchBuffer<1>(100);

	big.SetZero();
	std::fill(next.GetData(), next.GetData() + 100, 1.0f);

	passed &= Report("Scratch buffers, growing", big.GetEigenMapConst().isZero(0), "a bigger buffer has memory of its own");

	const float* bigData = big.GetDataConst();

	arena.FreeScratchBuffer(next);
	arena.FreeScratchBuffer(big);

	auto again = arena.GetScratchBuffer<16>(1000);

	passed &= Report("Scratch buffers, reuse", again.GetDataConst() == bigData, "the same memory the next time");

	arena.FreeScratchBuffer(again);

	return passed;
}

template <typename Model>
bool CheckTraining(const std::string& name, std::pair<std::vector<float>, std::vector<float>> data, size_t maxEpochs, float learningRate, double maxESR)
{
	ModelTrainerT<float, Model> trainer(0, std::mt19937(123));

	trainer.SetMaxEpochs(maxEpochs);
	trainer.SetLearningRate(learningRate);
	trainer.Train(data);

	const double esr = trainer.GetBestLoss();

	return Report(name, esr < maxESR, "ESR " + std::format("{:.2e}", esr) + ", has to be below " + std::format("{:.0e}", maxESR));
}

int main()
{
	std::mt19937 rand(123);
	DataGen dataGen(rand);

	const size_t numSamples = 48000 * 10;

	bool passed = CheckScratchBuffers();

	// A single layer, with a hand-written backward pass
	passed &= CheckTraining<Conv1DBackpropT<float, 1, 1, 2, true, 128>>("Delay, one convolution", dataGen.GenerateDelay(128, numSamples), 100, 0.02f, 1e-6);

	// A graph. The target is a product of two samples, which a linear model can't learn at all.
	passed &= CheckTraining<WaveNetT<CpuBackendT<float>, 8, 2, 1, 1, 2>>("XOR, WaveNet graph", dataGen.GenerateXOR(1, numSamples), 60, 0.01f, 1e-3);

	std::cout << (passed ? "All passed" : "FAILED") << std::endl;

	return passed ? 0 : 1;
}
