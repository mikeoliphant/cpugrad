// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// Checks the STFT and the MR-STFT loss (and its gradient) against Torch. Only built if CMake finds Torch.

// Torch first, so that its headers don't see NeuralAudio's names
#include "Torch.h"

#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "Loss.h"
#include "MrStft.h"

static bool Report(const std::string& name, bool passed, const std::string& details)
{
	std::cout << (passed ? "PASS  " : "FAIL  ") << name << ": " << details << std::endl;

	return passed;
}

// A sine wave with an exponential decay, and optionally a high, steady one added. Rounded to float, as cpugrad's input is,
// but Torch calculates in double, as cpugrad's FFTs do.
static torch::Tensor MakeSignal(int64_t numSamples, double frequency, double highLevel)
{
	auto t = torch::arange(numSamples, torch::TensorOptions().dtype(torch::kFloat64)) / 16000.0;

	auto signal = torch::sin(2 * M_PI * frequency * t) * torch::exp(-3.0 * t);
	auto high = highLevel * torch::sin(2 * M_PI * 3000.0 * t);

	return (signal + high).to(torch::kFloat).to(torch::kFloat64);
}

// sqrt(|a - b|^2 / |b|^2)
template <typename T>
double RelativeDifference(const std::vector<T>& a, const std::vector<T>& b)
{
	double difference = 0;
	double total = 0;

	for (size_t i = 0; i < b.size(); i++)
	{
		difference += std::norm(a[i] - b[i]);
		total += std::norm(b[i]);
	}

	return std::sqrt(difference / total);
}

static bool CheckStft(const StftWindowConfig& config)
{
	const int64_t numSamples = 8192;
	const int64_t fftSize = config.FftSize;
	const int64_t hopSize = config.HopSize;
	const int64_t windowSize = config.WindowSize;

	auto signal = MakeSignal(numSamples, 440.0, 0.0);

	// torch.stft's center=True, done by hand: half an FFT of reflected samples on both sides
	const int64_t pad = fftSize / 2;
	auto padded = torch::reflection_pad1d(signal.view({ 1, 1, -1 }), { pad, pad }).view({ 1, -1 });

	auto window = MakeHannWindow(windowSize);

	auto stft = torch::stft(padded, fftSize, hopSize, windowSize, window, /*center=*/false, std::string("reflect"),
		/*normalized=*/false, /*onesided=*/true, /*return_complex=*/true);

	const int64_t numBins = stft.size(1);
	const int64_t numFrames = stft.size(2);

	// Frame by frame: [frame, bin, real/imaginary]
	auto torchValues = TensorToVector(torch::view_as_real(stft[0].transpose(0, 1)));

	StftFrameProcessor<float> processor(fftSize, hopSize, windowSize);
	processor.SetNumSamples(numSamples);

	const std::string name = std::format("STFT, {}/{}/{}", fftSize, hopSize, windowSize);

	if ((int64_t)processor.GetOutputFrames() != numFrames)
		return Report(name, false, std::format("{} frames, Torch has {}", processor.GetOutputFrames(), numFrames));

	const auto paddedValues = TensorToVector(padded);

	AudioDsp::AlignedVector<StftSample> frameData(fftSize);
	AudioDsp::AlignedVector<StftBin> spectrum(numBins);

	processor.ClearFftInput(frameData.data());

	std::vector<float> values;

	for (int64_t f = 0; f < numFrames; f++)
	{
		processor.ForwardFrame(paddedValues.data() + (f * hopSize), frameData.data(), spectrum.data());

		for (const auto& bin : spectrum)
		{
			values.push_back((float)bin.real());
			values.push_back((float)bin.imag());
		}
	}

	const double difference = RelativeDifference(values, torchValues);

	return Report(name, difference < 1e-5, std::format("relative difference {:.1e}", difference));
}

static bool CheckLoss(const std::string& name, const std::vector<StftWindowConfig>& configs, float scWeight, float logMagWeight)
{
	const int64_t numSamples = 8192;

	auto target = MakeSignal(numSamples, 440.0, 0.0);
	auto output = MakeSignal(numSamples, 442.0, 0.25);

	const auto targetValues = TensorToVector(target);
	const auto outputValues = TensorToVector(output);

	MultiResolutionSTFTLoss torchLoss(configs);
	torchLoss.SetWeights(scWeight, logMagWeight, 0.0f);

	const double expectedLoss = torchLoss.GetMeanLoss(output, target);
	const auto expectedGradient = torchLoss.GetLossGradient(output, target);

	MultiResolutionStftLossT<float> loss(configs);
	loss.SetWeights(scWeight, logMagWeight);

	const double meanLoss = loss.GetMeanLoss(outputValues.data(), targetValues.data(), numSamples);

	std::vector<float> gradient(numSamples);

	loss.ComputeLoss(outputValues.data(), targetValues.data(), gradient.data(), numSamples, 1.0);

	const double lossDifference = std::abs(meanLoss - expectedLoss) / expectedLoss;
	const double gradientDifference = RelativeDifference(gradient, expectedGradient);

	return Report("MR-STFT loss, " + name, (lossDifference < 1e-5) && (gradientDifference < 1e-5),
		std::format("{:.6f}, Torch {:.6f}, gradients' relative difference {:.1e}", meanLoss, expectedLoss, gradientDifference));
}

int main()
{
	const std::vector<StftWindowConfig> configs({ { 2048, 240, 1200 }, { 1024, 120, 600 }, { 512, 50, 240 } });

	bool passed = true;

	for (const auto& config : configs)
		passed &= CheckStft(config);

	passed &= CheckLoss("log magnitude", configs, 0.0f, 1.0f);
	passed &= CheckLoss("spectral convergence", configs, 1.0f, 0.0f);
	passed &= CheckLoss("both", configs, 1.0f, 1.0f);
	passed &= CheckLoss("one resolution", { configs[0] }, 0.0f, 1.0f);

	std::cout << (passed ? "All passed" : "FAILED") << std::endl;

	return passed ? 0 : 1;
}
