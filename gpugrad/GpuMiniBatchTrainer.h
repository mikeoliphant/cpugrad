#pragma once

// cpugrad's MiniBatchTrainerT on the GPU: each step runs every window of the mini-batch at once. The loss stays on the
// CPU (cpugrad's own, one thread per window); the weights and gradients are exchanged with the trainer's optimizer,
// block for block.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#include "ModelTrainer.h"
#include "GpuBackend.h"

namespace gpugrad
{
	// ModelType: a model built on GpuBackend, with one input and one output channel
	template <typename ModelType>
	class GpuMiniBatchTrainerT : public cpugrad::MiniBatchTrainerT<float>
	{
	public:
		// numWindows is the trainer's mini-batch size, and windowSamples the input samples of a training window (the
		// training size plus the receptive field). modelFloatsPerWindow is the device memory the model's buffers need,
		// per window.
		GpuMiniBatchTrainerT(std::unique_ptr<ModelType> model, size_t numWindows, size_t windowSamples, size_t modelFloatsPerWindow) :
			model(std::move(model)),
			numWindows(numWindows),
			windowSamples(windowSamples),
			context(device, numWindows, 2 * this->model->GetNumWeights(),
				((modelFloatsPerWindow + OwnFloatsPerWindow(windowSamples)) * numWindows) + MaxWeightGradientFloats(numWindows, windowSamples, this->model->GetNumWeights()))
		{
			this->model->SetTrainingContext(&context);

			outputSamples = windowSamples - this->model->GetReceptiveField();

			GpuArena& arena = context.GetBufferArena();

			arena.GetBuffer(input, windowSamples);
			arena.GetBuffer(output, outputSamples);
			arena.GetBuffer(dOutput, outputSamples);
			arena.GetBuffer(dInput, windowSamples);

			hostInput.resize(numWindows * windowSamples);
			hostOutput.resize(numWindows * outputSamples);
			hostDOutput.resize(numWindows * outputSamples);

			if (const char* profileSetting = std::getenv("CPUGRAD_GPU_PROFILE"))
			{
				profile.level = std::atoi(profileSetting);

				context.SetProfiling(profile.level >= 2);
			}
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

		// Losses keep scratch state, so each window gets its own
		void SetLoss(const cpugrad::LossSpec& spec) override
		{
			losses.clear();

			for (size_t window = 0; window < numWindows; window++)
				losses.push_back(cpugrad::CreateLoss<float>(spec));
		}

		void TrainMiniBatch(const std::vector<cpugrad::TrainingDataBatch>& batches, const float* inputData, const float* targetData, double lossScale,
			cpugrad::AdamOptimizerT<float>& optimizer) override
		{
			StartStep();

			CheckGradientBlocks(optimizer);

			CopyWeightsFrom(optimizer);

			Mark(Phase::Weights);

			// A short mini-batch (the epoch's last) fills the remaining windows with its last batch, and zeroes their
			// output gradient, so they add nothing
			for (size_t window = 0; window < numWindows; window++)
			{
				const cpugrad::TrainingDataBatch& batch = batches[std::min(window, batches.size() - 1)];

				if (batch.Size != windowSamples)
					throw std::runtime_error("Training batches must all be the same size on the GPU");

				std::copy_n(inputData + batch.Offset, windowSamples, hostInput.data() + window * windowSamples);
			}

			Mark(Phase::GatherInput);

			context.Upload(input, hostInput.data());

			Mark(Phase::UploadInput);

			context.Begin();

			output.SetZero();

			model->Forward(input, output);

			profile.forwardDispatches = context.GetNumDispatches();

			Mark(Phase::RecordForward);

			profile.gpuForward += context.Submit();

			Mark(Phase::SubmitForward);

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

			profile.gpuBackward += context.Submit();

			Mark(Phase::SubmitBackward);

			context.DownloadParameters();

			Mark(Phase::DownloadParameters);

			AddGradientsTo(optimizer);

			Mark(Phase::AddGradients);

			EndStep();
		}

	private:
		// Step profiling (CPUGRAD_GPU_PROFILE=1 times each part of a step, 2 also times each kernel on the GPU). The
		// first WarmupSteps steps are left out. Printed when the trainer is destroyed.
		using Clock = std::chrono::steady_clock;

		enum class Phase
		{
			Weights,
			GatherInput,
			UploadInput,
			RecordForward,
			SubmitForward,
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
			double gpuForward = 0;
			double gpuBackward = 0;
			size_t forwardDispatches = 0;
			size_t backwardDispatches = 0;
			std::vector<double> betweenSteps;	// from the end of one step to the start of the next (the optimizer, the epoch loop)
			Clock::time_point last;
			Clock::time_point stepEnd;
		};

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
				profile.gpuForward = 0;
				profile.gpuBackward = 0;

				context.ResetKernelTimes();
			}
		}

		void PrintProfile()
		{
			if (profile.steps <= WarmupSteps)
				return;

			static const char* names[NumPhases] = { "Weights to host copy", "Gather input", "Upload input", "Record forward", "Submit forward (wait)",
				"Download output", "Loss (CPU)", "Upload dOutput", "Record backward", "Submit backward (wait)", "Download parameters", "Add gradients" };

			const double steps = (double)(profile.steps - WarmupSteps);

			double total = 0;

			for (double us : profile.microseconds)
				total += us;

			std::printf("\nGPU step profile: %zu windows, %.0f steps, %zu + %zu dispatches\n", numWindows, steps, profile.forwardDispatches,
				profile.backwardDispatches);

			for (size_t phase = 0; phase < NumPhases; phase++)
				std::printf("  %-24s %9.0f us  %5.1f%%\n", names[phase], profile.microseconds[phase] / steps, 100.0 * profile.microseconds[phase] / total);

			std::printf("  %-24s %9.0f us\n", "Step total", total / steps);
			std::printf("  %-24s %9.0f us (forward), %.0f us (backward)\n", "GPU time", profile.gpuForward / steps, profile.gpuBackward / steps);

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
					std::printf("    %-20s %9.0f us  %6.1f dispatches\n", shader.c_str(), time.microseconds / steps, (double)time.count / steps);
			}

			std::fflush(stdout);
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

		std::vector<float> hostInput;
		std::vector<float> hostOutput;
		std::vector<float> hostDOutput;

		std::vector<std::unique_ptr<LossT<float>>> losses;	// cpugrad's losses are in the global namespace
		bool blocksChecked = false;

		StepProfile profile;
	};
}
