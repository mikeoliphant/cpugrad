// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// cpugrad's MultiResolutionStftLossT on the GPU (the log-magnitude part, with its floor; not spectral convergence), for
// GpuMiniBatchTrainerT. The output's spectrum is taken as T + FFT(output - target), with T, the target's spectrum,
// computed once per training window in double on the CPU: float FFTs of the output and target themselves measurably
// hurt training (see MrStft.h), but the residual's float FFT errs only in proportion to the residual.

#include <algorithm>
#include <cmath>
#include <numbers>
#include <thread>
#include <vector>

#include "AudioDsp/AlignedVector.h"
#include "AudioDsp/RealFFT.h"
#include "LossSpec.h"
#include "MrStft.h"
#include "GpuOps.h"

namespace gpugrad
{
	class GpuMrStftLoss
	{
	public:
		// The arena memory the loss needs, for numWindows windows of numSamples output samples
		static size_t ArenaFloats(size_t numWindows, size_t numSamples)
		{
			size_t total = 2 * TwiddleTableSize + 1024;	// the twiddles, plus alignment

			for (const StftWindowConfig& res : MrStftDefaultResolutions)
				total += res.WindowSize + (numWindows * NumFrames(res, numSamples) * res.WindowSize);

			return total;
		}

		// Whether a loss term can run here: the "mrstft" loss, without spectral convergence
		static bool Supports(const cpugrad::LossTerm& term)
		{
			return (term.Name == "mrstft") && (term.Params.at("sc") == 0);
		}

		GpuMrStftLoss(GpuTrainingContext& context, size_t numSamples) :
			context(context),
			numSamples(numSamples)
		{
			if (MrStftDefaultResolutions.size() != NumResolutions)
				throw std::runtime_error("The GPU MR-STFT loss has a fixed number of resolutions");

			GpuArena& arena = context.GetBufferArena();

			std::vector<float> twiddles(2 * TwiddleTableSize);

			for (size_t j = 0; j < TwiddleTableSize; j++)
			{
				const double angle = -2.0 * std::numbers::pi * (double)j / (double)TwiddleTableSize;

				twiddles[2 * j] = (float)std::cos(angle);
				twiddles[2 * j + 1] = (float)std::sin(angle);
			}

			twiddleTable = arena.Allocate(twiddles.size());

			context.UploadNow(twiddleTable, twiddles.data(), twiddles.size());

			size_t spectraShift = 0;

			for (const StftWindowConfig& config : MrStftDefaultResolutions)
			{
				Resolution res;
				res.config = config;
				res.numFrames = NumFrames(config, numSamples);
				res.spectraShift = (uint32_t)spectraShift;
				res.hann = HannWindow(config.WindowSize);
				res.hannTable = arena.Allocate(config.WindowSize);
				res.frames = arena.Allocate(context.GetNumWindows() * res.numFrames * config.WindowSize);

				context.UploadNow(res.hannTable, res.hann.data(), res.hann.size());

				spectraShift += res.numFrames * NumBins(config) * 2;

				resolutions.push_back(std::move(res));
			}

			spectraFloatsPerWindow = spectraShift;
		}

		// The loss term's weight and parameters (Supports() must be true)
		void SetTerm(const cpugrad::LossTerm& term)
		{
			weight = term.Weight;
			logMagWeight = term.Params.at("logmag");
			floorDb = term.Params.at("floor");
		}

		// The size of a window's target spectra, in floats
		size_t GetSpectraFloatsPerWindow() const
		{
			return spectraFloatsPerWindow;
		}

		// The spectra of each target (numSamples samples), as cpugrad's loss computes them (double FFTs), rounded to
		// float: target i's at dest + i * GetSpectraFloatsPerWindow(). Uses every core (but no more threads than targets).
		void ComputeTargetSpectra(const std::vector<const float*>& targets, float* dest) const
		{
			const size_t numThreads = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), std::max<size_t>(targets.size(), 1));

			std::vector<std::thread> threads;

			for (size_t t = 0; t < numThreads; t++)
			{
				threads.emplace_back([&, t]()
					{
						TargetSpectraWorker worker(*this);

						for (size_t i = t; i < targets.size(); i += numThreads)
							worker.Compute(targets[i], dest + i * spectraFloatsPerWindow);
					});
			}

			for (std::thread& thread : threads)
				thread.join();
		}

		// Records adding the loss's gradient to dOutput, for the first numActive windows. offsetsTable and
		// spectraTable are arena tables of each window's offset in the training data and of its target spectra in the
		// data buffer; the target is at targetShift from a window's offset.
		void Record(uint32_t offsetsTable, uint32_t spectraTable, const GpuSpan<1>& output, const GpuSpan<1>& dOutput, uint32_t targetShift,
			size_t numActive, double lossScale)
		{
			const uint32_t numWindows = (uint32_t)context.GetNumWindows();
			const double globalScale = lossScale * weight / (double)NumResolutions;

			for (const Resolution& res : resolutions)
			{
				const size_t n = res.config.FftSize;

				struct
				{
					uint32_t offsets, spectra, spectraShift, outOffset, outStride, targetShift, numSamples, frames, numFrames, numActive, twiddles, hann;
					float logScale, floorPower, scale;
				} push = { offsetsTable, spectraTable, res.spectraShift, output.GetOffset(), output.GetWindowStride(), targetShift, (uint32_t)numSamples,
					res.frames, (uint32_t)res.numFrames, (uint32_t)numActive, twiddleTable, res.hannTable,
					(float)(logMagWeight * ((double)n * 0.5) / (double)(res.numFrames * NumBins(res.config))), FloorPower(res.config),
					(float)(globalScale / (double)n) };

				context.Dispatch("mrstft_frame", { (uint32_t)n, (uint32_t)TwiddleTableSize, (uint32_t)res.config.WindowSize, (uint32_t)res.config.HopSize },
					push, (uint32_t)res.numFrames, numWindows);
			}

			struct
			{
				uint32_t dOutOffset, dOutStride, numSamples, numActive, frames0, numFrames0, frames1, numFrames1, frames2, numFrames2;
			} push = { dOutput.GetOffset(), dOutput.GetWindowStride(), (uint32_t)numSamples, (uint32_t)numActive,
				resolutions[0].frames, (uint32_t)resolutions[0].numFrames, resolutions[1].frames, (uint32_t)resolutions[1].numFrames,
				resolutions[2].frames, (uint32_t)resolutions[2].numFrames };

			std::vector<uint32_t> specialization;

			for (const Resolution& res : resolutions)
				specialization.insert(specialization.end(), { (uint32_t)res.config.FftSize, (uint32_t)res.config.WindowSize, (uint32_t)res.config.HopSize });

			context.Dispatch("mrstft_overlap_add", specialization, push, NumGroups(numSamples), numWindows);
		}

	private:
		static constexpr size_t NumResolutions = 3;		// NUM_RESOLUTIONS in mrstft_overlap_add.comp
		static constexpr size_t TwiddleTableSize = 2048;	// the largest FFT size the kernels support

		struct Resolution
		{
			StftWindowConfig config;
			size_t numFrames = 0;
			uint32_t spectraShift = 0;	// within a window's target spectra
			std::vector<float> hann;
			uint32_t hannTable = 0;		// arena offsets
			uint32_t frames = 0;
		};

		// cpugrad's framing (StftFrameProcessor): reflect padding by FftSize / 2 on each side
		static size_t NumFrames(const StftWindowConfig& res, size_t numSamples)
		{
			return (numSamples / res.HopSize) + 1;
		}

		static size_t NumBins(const StftWindowConfig& res)
		{
			return (res.FftSize / 2) + 1;
		}

		// StftFrameProcessor's periodic Hann window
		static std::vector<float> HannWindow(size_t windowSize)
		{
			std::vector<float> window(windowSize);

			const float denominator = static_cast<float>(windowSize);

			for (size_t i = 0; i < windowSize; ++i)
				window[i] = 0.5f * (1.0f - std::cos(2.0f * std::numbers::pi_v<float> * static_cast<float>(i) / denominator));

			return window;
		}

		// MultiResolutionStftLossT::GetFloorPower()
		float FloorPower(const StftWindowConfig& res) const
		{
			const double sineMagnitude = static_cast<double>(res.WindowSize) * 0.25;
			const double floorMagnitude = sineMagnitude * std::pow(10.0, floorDb / 20.0);

			return static_cast<float>(floorMagnitude * floorMagnitude);
		}

		// One thread's FFTs and buffers for target spectra
		class TargetSpectraWorker
		{
		public:
			explicit TargetSpectraWorker(const GpuMrStftLoss& loss) :
				loss(loss)
			{
				size_t maxFft = 0;

				for (const Resolution& res : loss.resolutions)
				{
					ffts.push_back(std::make_unique<AudioDsp::RealFFT<double>>(res.config.FftSize));

					maxFft = std::max(maxFft, res.config.FftSize);
				}

				maxPad = maxFft / 2;

				fftInput.resize(maxFft);
				spectrum.resize(maxFft / 2 + 1);
				padded.resize(loss.numSamples + 2 * maxPad);
			}

			void Compute(const float* target, float* dest)
			{
				const size_t numSamples = loss.numSamples;

				// MultiResolutionStftLossT::PadSignal()
				for (size_t pos = 0; pos < padded.size(); pos++)
				{
					size_t index;

					if (pos < maxPad)
						index = maxPad - pos;
					else if ((pos - maxPad) < numSamples)
						index = pos - maxPad;
					else
						index = numSamples - 2 - (pos - maxPad - numSamples);

					padded[pos] = target[index];
				}

				for (size_t r = 0; r < loss.resolutions.size(); r++)
				{
					const Resolution& res = loss.resolutions[r];
					const size_t n = res.config.FftSize;
					const size_t bins = NumBins(res.config);
					const size_t frameOffset = (n - res.config.WindowSize) / 2;

					std::fill(fftInput.begin(), fftInput.begin() + n, 0.0);

					float* resDest = dest + res.spectraShift;

					for (size_t frame = 0; frame < res.numFrames; frame++)
					{
						const float* frameSamples = padded.data() + (maxPad - n / 2) + frame * res.config.HopSize + frameOffset;

						for (size_t i = 0; i < res.config.WindowSize; i++)
							fftInput[frameOffset + i] = static_cast<double>(frameSamples[i]) * res.hann[i];

						ffts[r]->Forward({ fftInput.data(), n }, { spectrum.data(), bins });

						for (size_t k = 0; k < bins; k++)
						{
							resDest[2 * k] = static_cast<float>(spectrum[k].real());
							resDest[2 * k + 1] = static_cast<float>(spectrum[k].imag());
						}

						resDest += 2 * bins;
					}
				}
			}

		private:
			const GpuMrStftLoss& loss;
			size_t maxPad = 0;
			std::vector<std::unique_ptr<AudioDsp::RealFFT<double>>> ffts;
			AudioDsp::AlignedVector<double> fftInput;
			AudioDsp::AlignedVector<std::complex<double>> spectrum;
			std::vector<float> padded;
		};

		GpuTrainingContext& context;
		size_t numSamples;

		std::vector<Resolution> resolutions;
		uint32_t twiddleTable = 0;
		size_t spectraFloatsPerWindow = 0;

		double weight = 0;
		double logMagWeight = 1;
		double floorDb = MrStftNoFloorDb;
	};
}
