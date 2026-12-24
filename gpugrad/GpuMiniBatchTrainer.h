// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// cpugrad's MiniBatchTrainerT on the GPU: each step runs every window of the mini-batch at once, on training data kept
// on the GPU. MSE and MR-STFT losses (without spectral convergence) run on the GPU too, so a step is one submit; other
// losses run on the CPU (cpugrad's own, one thread per window) between a forward and a backward submit. The weights
// and gradients are exchanged with the trainer's optimizer, block for block.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include <map>

#include "ModelTrainer.h"
#include "GpuBackend.h"
#include "GpuMrStft.h"

namespace gpugrad
{
	// ModelType: a model built on GpuBackend, with one input and one output channel
	template <typename ModelType>
	class GpuMiniBatchTrainerT : public cpugrad::MiniBatchTrainerT<float>
	{
	public:
		// numWindows is the trainer's mini-batch size, and windowSamples the input samples of a training window (the
		// training size plus the receptive field). modelFloatsPerWindow is the device memory the model's buffers need,
		// per window. discreteOrAppleOnly: use only a discrete GPU or an Apple GPU (see GpuDevice).
		GpuMiniBatchTrainerT(std::unique_ptr<ModelType> model, size_t numWindows, size_t windowSamples, size_t modelFloatsPerWindow, bool discreteOrAppleOnly = false) :
			model(std::move(model)),
			numWindows(numWindows),
			windowSamples(windowSamples),
			device(false, discreteOrAppleOnly),
			context(device, numWindows, 2 * this->model->GetNumWeights(),
				((modelFloatsPerWindow + OwnFloatsPerWindow(windowSamples)) * numWindows) + MaxWeightGradientFloats(numWindows, windowSamples, this->model->GetNumWeights()) +
				GpuMrStftLoss::ArenaFloats(numWindows, windowSamples - this->model->GetReceptiveField()))
		{
			this->model->SetTrainingContext(&context);

			outputSamples = windowSamples - this->model->GetReceptiveField();

			GpuArena& arena = context.GetBufferArena();

			arena.GetBuffer(input, windowSamples);
			arena.GetBuffer(output, outputSamples);
			arena.GetBuffer(dOutput, outputSamples);
			arena.GetBuffer(dInput, windowSamples);

			// Each window's offset in the training data, then the offset of its target spectra in the data buffer
			windowOffsets.resize(2 * numWindows);
			windowOffsetsTable = arena.Allocate(2 * numWindows);

			mrStft = std::make_unique<GpuMrStftLoss>(context, outputSamples);

			hostOutput.resize(numWindows * outputSamples);
			hostDOutput.resize(numWindows * outputSamples);

			if (const char* profileSetting = std::getenv("CPUGRAD_GPU_PROFILE"))
			{
				profile.level = std::atoi(profileSetting);

				context.SetProfiling(profile.level >= 2, profile.level >= 3);
			}

			// A barrier after every kernel, for checking whether a wrong result comes from a missing barrier
			if (const char* fullBarriers = std::getenv("CPUGRAD_GPU_FULL_BARRIERS"))
				context.SetFullBarriers(std::atoi(fullBarriers) != 0);

			// The convolution weights in uniform buffers, for comparing
			if (const char* uniformWeights = std::getenv("CPUGRAD_GPU_UNIFORM_WEIGHTS"))
				context.SetUniformWeights(std::atoi(uniformWeights) != 0);

			SetWeightGradMaxSums(0);
		}

		~GpuMiniBatchTrainerT() override
		{
			if (profile.level > 0)
				PrintProfile();
		}

		std::string GetDescription() override
		{
			return "GPU (" + device.GetName() + ")";
		}

		const GpuDeviceInfo& GetDeviceInfo() const
		{
			return device.GetInfo();
		}

		// See GpuTrainingContext::SetUniformWeights()
		void SetUniformWeights(bool uniform)
		{
			context.SetUniformWeights(uniform);
		}

		// See GpuTrainingContext::SetWeightGradMaxSums(). The environment variable, for comparing, comes first.
		void SetWeightGradMaxSums(uint32_t maxSums)
		{
			if (const char* fromEnvironment = std::getenv("CPUGRAD_GPU_WEIGHT_GRAD_SUMS"))
				maxSums = (uint32_t)std::max(0, std::atoi(fromEnvironment));

			context.SetWeightGradMaxSums(maxSums);
		}

		// The limit in use, whether it was set or is the device's default
		uint32_t GetWeightGradSumLimit() const
		{
			return WeightGradSumLimit(context);
		}

		// Times every kernel from the next step, with a barrier after each (so none overlap, and steps are slower), or
		// stops. The times start from zero.
		void SetKernelTiming(bool enable)
		{
			context.SetProfiling(enable);
			context.SetFullBarriers(enable);
			context.ResetKernelTimes();

			recordedStep.reset();
		}

		// Keeps each step's time on the GPU from the next step, or stops
		void SetStepTiming(bool enable)
		{
			stepTiming = enable;

			stepGpuMicroseconds.clear();
		}

		// The median since SetStepTiming(), in milliseconds. 0 if the device has no timestamps. Only for losses that run on
		// the GPU.
		double GetGpuStepMs() const
		{
			if (stepGpuMicroseconds.empty())
				return 0;

			std::vector<double> sorted = stepGpuMicroseconds;

			std::sort(sorted.begin(), sorted.end());

			return sorted[sorted.size() / 2] / 1000;
		}

		// By kernel, in all since SetKernelTiming(). Empty if the device has no timestamps.
		const std::map<std::string, GpuTrainingContext::KernelTime>& GetKernelTimes() const
		{
			return context.GetKernelTimes();
		}

		// A loss of MSE terms and at most one MR-STFT term that the GPU supports runs on the GPU. For the others,
		// each window gets its own cpugrad loss (losses keep scratch state).
		void SetLoss(const cpugrad::LossSpec& spec) override
		{
			recordedStep.reset();

			mseWeight = 0;
			mrStftWeight = 0;
			gpuLoss = true;

			for (const cpugrad::LossTerm& term : spec)
			{
				if (term.Weight == 0)
					continue;

				if (term.Name == "mse")
				{
					mseWeight += term.Weight;
				}
				else if (GpuMrStftLoss::Supports(term) && (mrStftWeight == 0))
				{
					mrStftWeight = term.Weight;

					mrStft->SetTerm(term);
				}
				else
				{
					gpuLoss = false;
				}
			}

			losses.clear();

			for (size_t window = 0; window < numWindows; window++)
				losses.push_back(cpugrad::CreateLoss<float>(spec));
		}

		// Kept on the GPU: input, then target, then (for an MR-STFT loss on the GPU) each batch's target spectra
		void SetTrainingData(const float* inputData, const float* targetData, size_t numSamples, const std::vector<cpugrad::TrainingDataBatch>& batches) override
		{
			dataSamples = numSamples;
			batchSpectra.clear();

			const size_t spectraFloats = mrStft->GetSpectraFloatsPerWindow();

			if (gpuLoss && (mrStftWeight != 0))
			{
				try
				{
					context.CreateData((2 * numSamples) + (batches.size() * spectraFloats));

					for (size_t b = 0; b < batches.size(); b++)
						batchSpectra[batches[b].Offset] = (uint32_t)((2 * numSamples) + (b * spectraFloats));
				}
				catch (const std::runtime_error&)
				{
					std::printf("Not enough GPU memory for the MR-STFT loss's target spectra (%.2f GB): the loss runs on the CPU\n",
						(double)(batches.size() * spectraFloats * sizeof(float)) / 1e9);

					batchSpectra.clear();
				}
			}

			if (batchSpectra.empty())
			{
				context.CreateData(2 * numSamples);
				context.UploadData(0, { std::span<const float>(inputData, numSamples), std::span<const float>(targetData, numSamples) });

				return;
			}

			// The spectra, a chunk of batches at a time, the first chunk uploaded with the input and target (in one
			// transfer, for data set often, such as each mini-batch's). The chunk buffer is kept too.
			const size_t receptiveField = windowSamples - outputSamples;
			const size_t chunkBatches = std::min<size_t>(64, batches.size());

			std::vector<float>& chunk = spectraChunk;

			chunk.resize(chunkBatches * spectraFloats);

			for (size_t first = 0; first < batches.size(); first += chunkBatches)
			{
				std::vector<const float*> targets;

				for (size_t b = first; b < std::min(batches.size(), first + chunkBatches); b++)
					targets.push_back(targetData + batches[b].Offset + receptiveField);

				mrStft->ComputeTargetSpectra(targets, chunk.data());

				const std::span<const float> spectra(chunk.data(), targets.size() * spectraFloats);

				if (first == 0)
					context.UploadData(0, { std::span<const float>(inputData, numSamples), std::span<const float>(targetData, numSamples), spectra });
				else
					context.UploadData((2 * numSamples) + (first * spectraFloats), { spectra });
			}
		}

		void TrainMiniBatch(const std::vector<cpugrad::TrainingDataBatch>& batches, const float* inputData, const float* targetData, double lossScale,
			cpugrad::AdamOptimizerT<float>& optimizer) override
		{
			(void)inputData;	// the GPU's copy is used

			if (dataSamples == 0)
				throw std::runtime_error("GPU training needs SetTrainingData() first");

			StartStep();

			CheckGradientBlocks(optimizer);

			CopyWeightsFrom(optimizer);

			// A short mini-batch (the epoch's last) fills the remaining windows with its last batch, and zeroes their
			// output gradient, so they add nothing
			for (size_t window = 0; window < numWindows; window++)
			{
				const cpugrad::TrainingDataBatch& batch = batches[std::min(window, batches.size() - 1)];

				if (batch.Size != windowSamples)
					throw std::runtime_error("Training batches must all be the same size on the GPU");

				windowOffsets[window] = (uint32_t)batch.Offset;

				if (!batchSpectra.empty())
				{
					auto found = batchSpectra.find(batch.Offset);

					if (found == batchSpectra.end())
						throw std::runtime_error("A training batch that wasn't given to SetTrainingData()");

					windowOffsets[numWindows + window] = found->second;
				}
			}

			Mark(Phase::Weights);

			const bool lossOnGpu = gpuLoss && ((mrStftWeight == 0) || !batchSpectra.empty());

			// A step with the loss on the GPU is one recording, the same from step to step but for the window offsets
			// (which it uploads) unless the push constants change: it's recorded once and run again
			const RecordedStep step{ batches.size(), lossScale, dataSamples };

			if (lossOnGpu && (recordedStep == step) && context.CanResubmit())
			{
				context.SetHostWords(windowOffsetsTable, windowOffsets.data(), windowOffsets.size());

				Mark(Phase::Record);

				AddGpuTime(context.Resubmit());

				Mark(Phase::Submit);

				AddGradientsTo(optimizer);

				Mark(Phase::AddGradients);

				EndStep();

				return;
			}

			recordedStep.reset();

			context.Begin();

			context.RecordUpload(windowOffsetsTable, windowOffsets.data(), windowOffsets.size());

			RecordGatherInput();

			output.SetZero();

			model->Forward(input, output);

			profile.forwardDispatches = context.GetNumDispatches();

			// The MR-STFT loss runs on the GPU if its target spectra could be stored there
			if (lossOnGpu)
			{
				// One submit: loss and backward follow on the GPU. The MSE kernel also sets dOutput (to zero, without
				// an MSE term).
				RecordMseLoss(batches.size(), lossScale);

				if (mrStftWeight != 0)
				{
					mrStft->Record(windowOffsetsTable, windowOffsetsTable + (uint32_t)numWindows, output, dOutput, (uint32_t)(dataSamples + (windowSamples - outputSamples)),
						batches.size(), lossScale);
				}

				model->Backward(input, dOutput, dInput);

				context.RecordDownloadParameters();

				profile.backwardDispatches = context.GetNumDispatches() - profile.forwardDispatches;

				Mark(Phase::Record);

				AddGpuTime(context.Submit());

				recordedStep = step;

				Mark(Phase::Submit);
			}
			else
			{
				Mark(Phase::Record);

				profile.gpuFirst += context.Submit();

				Mark(Phase::Submit);

				context.Download(output, hostOutput.data());

				Mark(Phase::DownloadOutput);

				ComputeLosses(batches, targetData, lossScale);

				Mark(Phase::Loss);

				context.Upload(dOutput, hostDOutput.data());

				Mark(Phase::UploadDOutput);

				context.Begin();

				model->Backward(input, dOutput, dInput);

				profile.backwardDispatches = context.GetNumDispatches();

				Mark(Phase::RecordBackward);

				profile.gpuSecond += context.Submit();

				Mark(Phase::SubmitBackward);

				context.DownloadParameters();

				Mark(Phase::DownloadParameters);
			}

			AddGradientsTo(optimizer);

			Mark(Phase::AddGradients);

			EndStep();
		}

	private:
		// Step profiling (CPUGRAD_GPU_PROFILE=1 times each part of a step, 2 also times each kernel on the GPU, 3 each kernel
		// by its specialization constants and grid, which tell the layers apart: with CPUGRAD_GPU_FULL_BARRIERS=1, so the
		// weight-gradient kernels don't overlap the kernels after them). The
		// first WarmupSteps steps are left out. Printed when the trainer is destroyed.
		using Clock = std::chrono::steady_clock;

		enum class Phase
		{
			Weights,
			Record,
			Submit,
			DownloadOutput,
			Loss,
			UploadDOutput,
			RecordBackward,
			SubmitBackward,
			DownloadParameters,
			AddGradients,
			Count
		};

		static constexpr size_t NumPhases = (size_t)Phase::Count;
		static constexpr size_t WarmupSteps = 5;

		struct StepProfile
		{
			int level = 0;
			size_t steps = 0;
			std::array<double, NumPhases> microseconds{};
			double gpuFirst = 0;	// the step's first submit (all of it, with the loss on the GPU)
			double gpuSecond = 0;
			size_t forwardDispatches = 0;
			size_t backwardDispatches = 0;
			std::vector<double> betweenSteps;	// from the end of one step to the start of the next (the optimizer, the epoch loop)
			Clock::time_point last;
			Clock::time_point stepEnd;
		};

		// A whole step's, with the loss on the GPU
		void AddGpuTime(double microseconds)
		{
			profile.gpuFirst += microseconds;

			if (stepTiming)
				stepGpuMicroseconds.push_back(microseconds);
		}

		void StartStep()
		{
			if (profile.level == 0)
				return;

			const Clock::time_point now = Clock::now();

			if (profile.steps > WarmupSteps)
				profile.betweenSteps.push_back(std::chrono::duration<double, std::micro>(now - profile.stepEnd).count());

			profile.last = now;
		}

		void Mark(Phase phase)
		{
			if (profile.level == 0)
				return;

			const Clock::time_point now = Clock::now();

			profile.microseconds[(size_t)phase] += std::chrono::duration<double, std::micro>(now - profile.last).count();
			profile.last = now;
		}

		void EndStep()
		{
			if (profile.level == 0)
				return;

			profile.steps++;
			profile.stepEnd = Clock::now();

			// Drop the warmup steps
			if (profile.steps == WarmupSteps)
			{
				profile.microseconds.fill(0);
				profile.gpuFirst = 0;
				profile.gpuSecond = 0;

				context.ResetKernelTimes();
			}
		}

		void PrintProfile()
		{
			if (profile.steps <= WarmupSteps)
				return;

			static const char* names[NumPhases] = { "Weights to host copy", "Record", "Submit (wait)", "Download output", "Loss (CPU)", "Upload dOutput",
				"Record backward", "Submit backward (wait)", "Download parameters", "Add gradients" };

			const double steps = (double)(profile.steps - WarmupSteps);

			double total = 0;

			for (double us : profile.microseconds)
				total += us;

			std::printf("\nGPU step profile: %zu windows, %.0f steps, %zu + %zu dispatches\n", numWindows, steps, profile.forwardDispatches,
				profile.backwardDispatches);

			for (size_t phase = 0; phase < NumPhases; phase++)
				if (profile.microseconds[phase] > 0)
					std::printf("  %-24s %9.0f us  %5.1f%%\n", names[phase], profile.microseconds[phase] / steps, 100.0 * profile.microseconds[phase] / total);

			std::printf("  %-24s %9.0f us\n", "Step total", total / steps);
			std::printf("  %-24s %9.0f us (first submit), %.0f us (second)\n", "GPU time", profile.gpuFirst / steps, profile.gpuSecond / steps);

			if (!profile.betweenSteps.empty())
			{
				std::vector<double> sorted = profile.betweenSteps;

				std::sort(sorted.begin(), sorted.end());

				std::printf("  %-24s %9.0f us (median)\n", "Between steps", sorted[sorted.size() / 2]);
			}

			if (profile.level >= 2)
			{
				std::printf("  Kernels (GPU, each time includes its barrier):\n");

				for (const auto& [shader, time] : context.GetKernelTimes())
					std::printf("    %-20s %9.1f us  %6.1f dispatches\n", shader.c_str(), time.microseconds / steps, (double)time.count / steps);
			}

			std::fflush(stdout);
		}

		// The model's input: each window's from the training data
		void RecordGatherInput()
		{
			struct
			{
				uint32_t offsets, dstOffset, dstStride, numCols;
			} push = { windowOffsetsTable, input.GetOffset(), input.GetWindowStride(), (uint32_t)windowSamples };

			context.Dispatch("gather_windows", {}, push, NumGroups(windowSamples), (uint32_t)numWindows);
		}

		// dOutput from the output and the target: cpugrad's MSELossT, for numActive windows (zero for the rest)
		void RecordMseLoss(size_t numActive, double lossScale)
		{
			const size_t receptiveField = windowSamples - outputSamples;

			struct
			{
				uint32_t offsets, outOffset, outStride, dOutOffset, dOutStride, numCols, targetShift, numActive;
				float scale;
			} push = { windowOffsetsTable, output.GetOffset(), output.GetWindowStride(), dOutput.GetOffset(), dOutput.GetWindowStride(), (uint32_t)outputSamples,
				(uint32_t)(dataSamples + receptiveField), (uint32_t)numActive, (float)(2.0 * lossScale * mseWeight / (double)outputSamples) };

			context.Dispatch("mse_loss", {}, push, NumGroups(outputSamples), (uint32_t)numWindows);
		}

		// The trainer's own buffers: input and dInput (windowSamples each), output and dOutput (fewer)
		static size_t OwnFloatsPerWindow(size_t windowSamples)
		{
			return 4 * (windowSamples + 16);
		}

		// The GPU model's gradient blocks have to be the trainer's model's, in the same order
		void CheckGradientBlocks(cpugrad::AdamOptimizerT<float>& optimizer)
		{
			if (blocksChecked)
				return;

			const auto& gpuBlocks = context.GetGradientBlocks();
			auto& cpuBlocks = optimizer.GetWeightGrads();

			bool match = (gpuBlocks.size() == cpuBlocks.size());

			for (size_t i = 0; match && (i < gpuBlocks.size()); i++)
				match = (gpuBlocks[i].weights.count == cpuBlocks[i].GetNumWeights());

			if (!match)
				throw std::runtime_error("The GPU model's weights don't match the trainer's model");

			blocksChecked = true;
		}

		void CopyWeightsFrom(cpugrad::AdamOptimizerT<float>& optimizer)
		{
			const auto& gpuBlocks = context.GetGradientBlocks();
			auto& cpuBlocks = optimizer.GetWeightGrads();

			for (size_t i = 0; i < gpuBlocks.size(); i++)
				std::copy_n(cpuBlocks[i].GetWeights(), gpuBlocks[i].weights.count, gpuBlocks[i].weights.host);

			context.ZeroGradients();	// also marks the parameters for upload
		}

		void AddGradientsTo(cpugrad::AdamOptimizerT<float>& optimizer)
		{
			const auto& gpuBlocks = context.GetGradientBlocks();
			auto& cpuBlocks = optimizer.GetWeightGrads();

			for (size_t i = 0; i < gpuBlocks.size(); i++)
			{
				const float* source = gpuBlocks[i].dWeights.host;
				float* dest = cpuBlocks[i].GetDWeights();

				for (size_t w = 0; w < gpuBlocks[i].dWeights.count; w++)
					dest[w] += source[w];
			}
		}

		// The output gradient of each window, from the downloaded output, one thread per window
		void ComputeLosses(const std::vector<cpugrad::TrainingDataBatch>& batches, const float* targetData, double lossScale)
		{
			std::fill(hostDOutput.begin(), hostDOutput.end(), 0.0f);

			const size_t receptiveField = windowSamples - outputSamples;

			std::vector<std::thread> threads;

			for (size_t window = 0; window < batches.size(); window++)
			{
				threads.emplace_back([&, window]()
					{
						const float* windowOutput = hostOutput.data() + window * outputSamples;
						const float* windowTarget = targetData + batches[window].Offset + receptiveField;
						float* windowDOutput = hostDOutput.data() + window * outputSamples;

						losses[window]->ComputeLoss(windowOutput, windowTarget, windowDOutput, outputSamples, lossScale);
					});
			}

			for (std::thread& thread : threads)
				thread.join();
		}

		std::unique_ptr<ModelType> model;
		size_t numWindows;
		size_t windowSamples;
		size_t outputSamples = 0;

		GpuDevice device;
		GpuTrainingContext context;

		GpuSpan<1> input;
		GpuSpan<1> output;
		GpuSpan<1> dOutput;
		GpuSpan<1> dInput;

		size_t dataSamples = 0;		// of the training data (input, then target) on the GPU

		// What the last step recorded (with the loss on the GPU) depends on, besides the window offsets: when the next
		// step's is the same, the recording is run again (GpuTrainingContext::Resubmit())
		struct RecordedStep
		{
			size_t numActive;
			double lossScale;
			size_t dataSamples;

			bool operator==(const RecordedStep&) const = default;
		};

		std::optional<RecordedStep> recordedStep;
		std::vector<uint32_t> windowOffsets;	// each window's offset into it, this step
		uint32_t windowOffsetsTable = 0;	// their copy in the arena
		bool gpuLoss = false;			// whether the loss's terms can run on the GPU
		double mseWeight = 0;
		double mrStftWeight = 0;
		std::unique_ptr<GpuMrStftLoss> mrStft;
		std::map<size_t, uint32_t> batchSpectra;	// each batch's target spectra in the data buffer, by its offset
		std::vector<float> spectraChunk;	// target spectra on their way to the GPU (see SetTrainingData())

		std::vector<float> hostOutput;
		std::vector<float> hostDOutput;

		std::vector<std::unique_ptr<LossT<float>>> losses;	// cpugrad's losses are in the global namespace
		bool blocksChecked = false;

		StepProfile profile;

		bool stepTiming = false;
		std::vector<double> stepGpuMicroseconds;
	};
}
