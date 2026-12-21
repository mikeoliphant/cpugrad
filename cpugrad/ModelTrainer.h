// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <functional>
#include <thread>
#include <barrier>
#include <atomic>
#include <optional>
#include <random>
#include <stdexcept>

#include "BatchBuffer.h"
#include "Platform.h"
#include "WorkerPool.h"
#include "Optimizer.h"
#include "Loss.h"
#include "MrStft.h"
#include "LossSpec.h"

namespace cpugrad
{
	using Clock = std::chrono::steady_clock;

	struct TrainingDataBatch
	{
		size_t Offset;
		size_t Size;
	};

	class TrainingData
	{
		public:
			TrainingData(size_t totalSamples, size_t trainingSize, size_t warmupSize) :
				gen(123)
			{
				int samplesRemaining = (int)totalSamples;
				size_t currentOffset = 0;

				while (samplesRemaining >= (int)(trainingSize + warmupSize))	// skip last uneven batch
				{
					batches.emplace_back(currentOffset, trainingSize + warmupSize);

					currentOffset += trainingSize;
					samplesRemaining -= (int)trainingSize;
				}
			}

			std::vector<TrainingDataBatch>& Batches()
			{
				return batches;
			}

			void ShuffleBatches()
			{
				std::shuffle(batches.begin(), batches.end(), gen);
			}

		private:
			std::vector<TrainingDataBatch> batches;
			std::mt19937 gen;
	};

	template <typename T, typename ModelType>
	class TrainerWorkerT;

	// A mini-batch trainer that can't be used: thrown by ModelTrainerT::TrainModel() when it fails to start or to match
	// the CPU, and falling back to the CPU workers wasn't allowed (see ModelTrainerT::SetMiniBatchTrainer())
	class MiniBatchTrainerError : public std::runtime_error
	{
		public:
			using std::runtime_error::runtime_error;
	};

	// One mini-batch's weight gradients from a mini-batch trainer, compared with the CPU workers', in two parts: the model,
	// with an MSE loss (anything else wrong shows up here), then the training loss (its own kernels). Each difference is
	// the RMS of the gradients' differences over the RMS of the CPU's gradients (infinite if not all finite).
	struct MiniBatchCheck
	{
		// Float GPU kernels typically differ by 1e-7 to 2e-5 (more at activation kinks); a wrong kernel by 1e-2 or more. A
		// training loss can differ more without being wrong: MR-STFT's log-magnitude gradient is sensitive in quiet
		// frequency bins (up to ~5e-4 seen on an RX 6700).
		static constexpr double MaxModelDifference = 1e-3;
		static constexpr double MaxLossDifference = 1e-2;

		double ModelDifference = 0;
		double LossDifference = 0;
		double MiniBatchTrainerMs = 0;	// the training loss's mini-batch
		double WorkersMs = 0;

		bool Passed() const
		{
			return (ModelDifference <= MaxModelDifference) && (LossDifference <= MaxLossDifference);
		}

		// Why it didn't pass
		std::string Problem() const
		{
			if (ModelDifference > MaxModelDifference)
				return std::format("its gradients don't match the CPU's (they differ by {:.2g}, relative)", ModelDifference);

			return std::format("its training loss's gradients don't match the CPU's (they differ by {:.2g}, relative)", LossDifference);
		}
	};

	// Trains whole mini-batches in place of the CPU workers, on another device (such as a GPU). Its model must register
	// the same weight blocks as the trainer's, in the same order.
	template <typename T>
	class MiniBatchTrainerT
	{
		public:
			virtual ~MiniBatchTrainerT()
			{
			}

			// For the "Training ..." message
			virtual std::string GetDescription() = 0;

			virtual void SetLoss(const LossSpec& spec) = 0;

			// The training data, before the first TrainMiniBatch(): numSamples samples, and every batch that will be
			// trained (in any order)
			virtual void SetTrainingData(const T* input, const T* target, size_t numSamples, const std::vector<TrainingDataBatch>& batches) = 0;

			// Forward, loss and backward for the batches, at the optimizer's weights, adding the weight gradients to the
			// optimizer's. There are at most the trainer's mini-batch size of them, all the same size.
			virtual void TrainMiniBatch(const std::vector<TrainingDataBatch>& batches, const T* input, const T* target, double lossScale, AdamOptimizerT<T>& optimizer) = 0;
	};

	// The training loss is set at runtime with SetLoss() (MSE by default). LossEvalType is the metric used to pick the best checkpoint.
	template <typename T, typename ModelType, typename LossEvalType = ESRLossT<T>>
	class ModelTrainerT
	{
		public:
			ModelTrainerT(size_t numThreads = 0)
				: ModelTrainerT(numThreads, std::mt19937(std::random_device{}()))
			{
			}

			// createModel makes a model for each thread, for models that need constructor arguments
			ModelTrainerT(size_t numThreads, const std::mt19937& rand, const std::function<std::unique_ptr<ModelType>()>& createModel = [] { return std::make_unique<ModelType>(); }) :
				rand(rand),
				lossEvalFunction()
			{
				DenormalManager::DisableDenormals();

				auto coreIds = ThreadAffinityManager::GetPhysicalCores();

				if (numThreads == 0)
				{
					numThreads = coreIds.size();
				}

				for (size_t w = 0; w < numThreads; w++)
				{
					// Threads beyond the number of physical cores aren't pinned, so the system can run them wherever there's room
					const std::optional<uint32_t> coreID = (w < coreIds.size()) ? std::optional<uint32_t>(coreIds[w]) : std::nullopt;

					modelTrainerWorkers.emplace_back(std::make_unique<TrainerWorkerT<T, ModelType>>(coreID, trainingSize, createModel()));
				}

				mainWorker = modelTrainerWorkers[0].get();

				this->modelBackprop = mainWorker->GetModel();

				bestWeights.resize(modelBackprop->GetNumWeights());

				SetLoss(LossSpec{ LossTerm{ "mse", 1.0, {} } });
			}

			// Each worker gets its own loss instance, since losses keep per-call scratch state
			void SetLoss(const LossSpec& spec)
			{
				lossSpec = spec;
				lossFunction = CreateLoss<T>(spec);

				for (auto& worker : modelTrainerWorkers)
				{
					worker->SetLoss(CreateLoss<T>(spec));
				}

				if (miniBatchTrainer)
					miniBatchTrainer->SetLoss(spec);
			}

			// Train mini-batches with this instead of the CPU workers, which still do validation. Null for the CPU workers.
			// TrainModel() first checks it against the CPU workers on one mini-batch. If that fails (or the trainer
			// throws std::exception while starting), it trains on the CPU workers instead with fallBackToWorkers (saying
			// so), and otherwise throws MiniBatchTrainerError.
			void SetMiniBatchTrainer(std::unique_ptr<MiniBatchTrainerT<T>> trainer, bool fallBackToWorkers = false)
			{
				miniBatchTrainer = std::move(trainer);
				miniBatchFallBack = fallBackToWorkers;

				if (miniBatchTrainer)
					miniBatchTrainer->SetLoss(lossSpec);
			}

			// What mini-batches train on: the mini-batch trainer's description, or the number of CPU threads
			std::string GetTrainingDescription()
			{
				return miniBatchTrainer ? miniBatchTrainer->GetDescription() : std::format("{} threads", modelTrainerWorkers.size());
			}

			// Whether mini-batches train on a mini-batch trainer (false after falling back to the CPU workers)
			bool HasMiniBatchTrainer() const
			{
				return miniBatchTrainer != nullptr;
			}

			// For testing a mini-batch trainer: random weights, then one mini-batch of the data compared with the CPU
			// workers. Throws what the mini-batch trainer throws.
			MiniBatchCheck CheckMiniBatchTrainer(const T* input, const T* target, size_t numSamples)
			{
				if (!miniBatchTrainer)
					throw std::logic_error("There's no mini-batch trainer to check");

				modelBackprop->RandomizeWeights(rand);

				TrainingData trainingData(numSamples, trainingSize, modelBackprop->GetReceptiveField());

				miniBatchTrainer->SetTrainingData(input, target, numSamples, trainingData.Batches());

				return CompareMiniBatchTrainer(input, target, trainingData.Batches());
			}

			// For choosing between the CPU workers and a mini-batch trainer: trains on the data from random weights (which
			// are lost), on one or the other, and returns the median time of a full mini-batch and its optimizer step, in
			// milliseconds. Runs for about the given seconds after warming up (a GPU's clocks take a while to rise). Throws
			// what the mini-batch trainer throws.
			double TimeMiniBatches(const T* input, const T* target, size_t numSamples, bool onWorkers, double seconds)
			{
				static constexpr double WarmupSeconds = 0.3;
				static constexpr size_t MinWarmupSteps = 2;
				static constexpr size_t MinSteps = 3;

				if (!onWorkers && !miniBatchTrainer)
					throw std::logic_error("There's no mini-batch trainer to time");

				AdamOptimizerT<T>& optimizer = mainWorker->GetOptimizer();

				modelBackprop->RandomizeWeights(rand);

				optimizer.SetLearningRate(initialLearningRate);
				optimizer.ResetGradients();

				TrainingData trainingData(numSamples, trainingSize, modelBackprop->GetReceptiveField());

				const std::vector<TrainingDataBatch>& batches = trainingData.Batches();
				const size_t numMiniBatches = batches.size() / miniBatchSize;

				if (numMiniBatches == 0)
					throw std::invalid_argument("Timing needs at least one full mini-batch of data");

				if (!onWorkers)
					miniBatchTrainer->SetTrainingData(input, target, numSamples, batches);

				WorkerPoolT<Worker> workerPool(modelTrainerWorkers);

				const double lossScale = 1.0 / (double)miniBatchSize;

				std::vector<double> times;
				size_t step = 0;

				auto runStep = [&]()
				{
					auto first = batches.begin() + ((step++ % numMiniBatches) * miniBatchSize);

					const std::vector<TrainingDataBatch> miniBatch(first, first + miniBatchSize);

					const Clock::time_point start = Clock::now();

					if (onWorkers)
						TrainMiniBatchOnWorkers(workerPool, miniBatch, input, target, lossScale);
					else
						miniBatchTrainer->TrainMiniBatch(miniBatch, input, target, lossScale, optimizer);

					optimizer.ApplyGradients(1.0f);
					optimizer.ResetGradients();

					return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
				};

				auto secondsSince = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };

				const Clock::time_point warmupStart = Clock::now();

				while ((step < MinWarmupSteps) || (secondsSince(warmupStart) < WarmupSeconds))
					runStep();

				const Clock::time_point timingStart = Clock::now();

				while ((times.size() < MinSteps) || (secondsSince(timingStart) < seconds))
					times.push_back(runStep());

				return Median(times);
			}

			// The median time to validate on the data with the last numValidators workers, in milliseconds: the model's
			// output and the training loss. (All of them validate when training on the CPU, and all but the first while a
			// mini-batch trainer trains.)
			double TimeValidation(const T* input, const T* target, size_t numSamples, size_t numValidators)
			{
				static constexpr size_t NumRuns = 3;

				const size_t receptiveField = modelBackprop->GetReceptiveField();
				const size_t firstValidator = modelTrainerWorkers.size() - numValidators;
				const size_t lossSamples = numSamples - receptiveField;
				const size_t numStats = lossFunction->GetNumMeanStatistics();

				for (size_t w = 1; w < modelTrainerWorkers.size(); w++)
					modelTrainerWorkers[w]->CopyWeightsFrom(mainWorker->GetOptimizer());

				WorkerPoolT<Worker> workerPool(modelTrainerWorkers);

				std::vector<T> output(numSamples);
				std::vector<std::vector<double>> stats(modelTrainerWorkers.size(), std::vector<double>(numStats, 0.0));
				std::vector<double> times;

				for (size_t run = 0; run < NumRuns; run++)
				{
					const Clock::time_point start = Clock::now();

					workerPool.Run([&](Worker& worker, size_t w)
					{
						if (w >= firstValidator)
							worker.VerifyModel(input, output.data(), numSamples, w - firstValidator, numValidators);
					});

					workerPool.Run([&](Worker& worker, size_t w)
					{
						if (w < firstValidator)
							return;

						if (numStats > 0)
							worker.GetLoss().AccumulateMeanStatistics(output.data() + receptiveField, target + receptiveField, lossSamples, w - firstValidator, numValidators, stats[w].data());
						else if (w == firstValidator)
							worker.GetLoss().GetMeanLoss(output.data() + receptiveField, target + receptiveField, lossSamples);
					});

					times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
				}

				return Median(times);
			}

			const LossSpec& GetLossSpec() const
			{
				return lossSpec;
			}

			size_t GetReceptiveField()
			{
				return modelBackprop->GetReceptiveField();
			}

			ModelType& GetModel()
			{
				return *modelBackprop;
			}

			void SetMaxEpochs(size_t maxEpochs)
			{
				this->maxEpochs = maxEpochs;
			}

			void SetEpochCallback(std::function<bool(size_t epoch, double loss)> callback)
			{
				this->epochCallback = std::move(callback);
			}

			// The learning rate for TrainModel()'s first epoch (it then decays by GetLearningRateDecay() each epoch)
			void SetLearningRate(float learningRate)
			{
				initialLearningRate = learningRate;
			}

			// The factor the learning rate is multiplied by after each epoch (1 for a constant learning rate)
			void SetLearningRateDecay(float decay)
			{
				learningRateDecay = decay;
			}

			// Weights for TrainModel() to start from, in GetWeights() order, instead of random ones. An empty vector (the
			// default) means random weights. Throws std::invalid_argument if the count doesn't match the model.
			void SetInitialWeights(std::vector<float> weights)
			{
				if (!weights.empty() && (weights.size() != modelBackprop->GetNumWeights()))
					throw std::invalid_argument(std::format("{} initial weights given, but the model has {}", weights.size(), modelBackprop->GetNumWeights()));

				initialWeights = std::move(weights);
			}

			std::vector<float>& GetBestWeights()
			{
				return bestWeights;
			}

			double GetBestLoss()
			{
				return minLoss;
			}

			size_t GetMaxEpochs() const { return maxEpochs; }
			size_t GetEpochsCompleted() const { return epochsCompleted; }
			size_t GetBestEpoch() const { return bestEpoch; }	// 1-based, 0 if no epoch has completed
			size_t GetNumThreads() const { return modelTrainerWorkers.size(); }
			float GetLearningRate() const { return initialLearningRate; }
			float GetLearningRateDecay() const { return learningRateDecay; }
			size_t GetTrainingSize() const { return trainingSize; }
			size_t GetMiniBatchSize() const { return miniBatchSize; }

			void VerifyModel(const T* input, T* output, const size_t totalSamples)
			{
				mainWorker->VerifyModel(input, output, totalSamples);
			}

			void TestBackprop(size_t weightIndex, const T* input, T* target, const size_t numSamples)
			{
				mainWorker->TestBackprop(weightIndex, input, target, numSamples);
			}

			void TrainModel(const T* input, T* target, const size_t trainingSamples, const T* verifyInput, T* verifyTarget, const size_t verifySamples)
			{
				float learningRate = initialLearningRate;

				epochsCompleted = 0;
				bestEpoch = 0;

				if (initialWeights.empty())
				{
					modelBackprop->RandomizeWeights(rand);
				}
				else
				{
					auto it = initialWeights.begin();

					modelBackprop->SetWeights(it);
				}

				size_t receptiveField = modelBackprop->GetReceptiveField();

				TrainingData trainingData(trainingSamples, trainingSize, receptiveField);

				if (miniBatchTrainer)
					StartMiniBatchTrainer(input, target, trainingSamples, trainingData.Batches());

				size_t totBatches = trainingData.Batches().size();
				size_t numMiniBatches = (size_t)std::ceil((float)totBatches / (float)miniBatchSize);

				std::cout << "Training " << trainingData.Batches().size() << " batches of size " << trainingSize << " (+" << receptiveField << ") using " << GetTrainingDescription() << std::endl;

				std::vector<T> verifyOutput(verifySamples);

				minLoss = std::numeric_limits<double>::max();

				double lossScale = 1.0f;

				// Each worker has a thread that runs one task per round, until the pool goes out of scope
				const size_t numWorkers = modelTrainerWorkers.size();

				WorkerPoolT<Worker> workerPool(modelTrainerWorkers);

				// While a mini-batch trainer trains, the CPU workers are free, so each epoch is validated on workers 1 and
				// up while the next one trains. (Worker 0's model is the optimizer's, which training changes.) The results
				// are the same as validating straight away; only the epoch's line is printed an epoch later.
				const bool overlapValidation = (miniBatchTrainer != nullptr) && (numWorkers > 1);

				const size_t numValidators = numWorkers - 1;
				const size_t numLossStats = lossFunction->GetNumMeanStatistics();

				std::barrier<> validatorBarrier((std::ptrdiff_t)std::max(numValidators, (size_t)1));

				std::vector<std::vector<double>> lossStats(numWorkers, std::vector<double>(numLossStats, 0.0));
				double overlappedTrainingLoss = 0;	// for a loss without mean statistics
				std::vector<Clock::time_point> validatorFinish(numWorkers);

				// The epoch being validated in the background
				struct PendingValidation
				{
					size_t Epoch;
					float LearningRate;
					EpochTimes Times;
					Clock::time_point Start;
				};

				std::optional<PendingValidation> pending;

				// Finishes the pending validation, and reports its epoch. Returns false if training should stop.
				auto finishPending = [&]()
				{
					workerPool.Wait();

					Clock::time_point finish = pending->Start;

					for (size_t w = 1; w < numWorkers; w++)
						finish = std::max(finish, validatorFinish[w]);

					pending->Times.Verify = std::chrono::duration<double>(finish - pending->Start).count();

					double trainingLoss = overlappedTrainingLoss;

					if (numLossStats > 0)
					{
						// Added up in the same order as MeanLossOnWorkers(), for the same result
						std::vector<double> stats(numLossStats, 0.0);

						for (auto& partStats : lossStats)
						{
							for (size_t s = 0; s < numLossStats; s++)
								stats[s] += partStats[s];
						}

						trainingLoss = lossFunction->MeanLossFromStatistics(stats.data(), verifySamples - receptiveField);
					}

					// Worker 1 still has the epoch's weights
					const bool keepGoing = ReportEpoch(pending->Epoch, pending->LearningRate, pending->Times, trainingLoss, verifyOutput.data(), verifyTarget, verifySamples,
						*modelTrainerWorkers[1]->GetModel());

					pending.reset();

					return keepGoing;
				};

				for (size_t epoch = 0; epoch < maxEpochs; epoch++)
				{
					auto epochStart = Clock::now();
					auto trainDuration = Clock::duration::zero();

					auto threadTotalDuration = Clock::duration::zero();
					auto threadForwardDuration = Clock::duration::zero();
					auto threadBackDuration = Clock::duration::zero();

					trainingData.ShuffleBatches();

					mainWorker->GetOptimizer().SetLearningRate(learningRate);
					mainWorker->GetOptimizer().ResetGradients();

					size_t currentBatchNum = 0;

					for (auto& worker : modelTrainerWorkers)
					{
						worker->ResetDurations();
					}

					for (size_t currentMiniBatchNum = 0; currentMiniBatchNum < numMiniBatches; currentMiniBatchNum++)
					{						
						size_t thisMiniBatchSize = std::min(miniBatchSize, (totBatches - currentBatchNum));

						lossScale = 1.0f / (float)thisMiniBatchSize;

						if (miniBatchTrainer)
						{
							auto first = trainingData.Batches().begin() + currentBatchNum;

							const std::vector<TrainingDataBatch> miniBatch(first, first + thisMiniBatchSize);

							currentBatchNum += thisMiniBatchSize;

							auto trainStart = Clock::now();

							miniBatchTrainer->TrainMiniBatch(miniBatch, input, target, lossScale, mainWorker->GetOptimizer());

							trainDuration += (Clock::now() - trainStart);

							mainWorker->GetOptimizer().ApplyGradients(1.0f);
							mainWorker->GetOptimizer().ResetGradients();

							continue;
						}

						auto first = trainingData.Batches().begin() + currentBatchNum;

						const std::vector<TrainingDataBatch> miniBatch(first, first + thisMiniBatchSize);

						currentBatchNum += thisMiniBatchSize;

						auto trainStart = Clock::now();

						TrainMiniBatchOnWorkers(workerPool, miniBatch, input, target, lossScale);

						trainDuration += (Clock::now() - trainStart);

						mainWorker->GetOptimizer().ApplyGradients(1.0f);
						mainWorker->GetOptimizer().ResetGradients();
					}

					for (auto& worker : modelTrainerWorkers)
					{
						worker->AddDurations(threadTotalDuration, threadForwardDuration, threadBackDuration);
					}

					EpochTimes times;

					times.Train = std::chrono::duration<double>(trainDuration).count();
					times.ThreadTotal = std::chrono::duration<double>(threadTotalDuration).count();
					times.ThreadForward = std::chrono::duration<double>(threadForwardDuration).count();
					times.ThreadBack = std::chrono::duration<double>(threadBackDuration).count();
					times.Overlapped = overlapValidation;

					if (overlapValidation)
					{
						// The previous epoch's validation ran while this one trained
						const bool keepGoing = pending ? finishPending() : true;

						for (size_t w = 1; w < numWorkers; w++)
						{
							modelTrainerWorkers[w]->CopyWeightsFrom(mainWorker->GetOptimizer());
						}

						for (auto& partStats : lossStats)
							std::fill(partStats.begin(), partStats.end(), 0.0);

						const T* validationOutput = verifyOutput.data() + receptiveField;
						const T* validationTarget = verifyTarget + receptiveField;
						const size_t validationSamples = verifySamples - receptiveField;

						auto validationStart = Clock::now();

						workerPool.Start([&, validationOutput, validationTarget, validationSamples](Worker& worker, size_t w)
						{
							if (w == 0)
								return;

							const size_t v = w - 1;

							worker.VerifyModel(verifyInput, verifyOutput.data(), verifySamples, v, numValidators);

							validatorBarrier.arrive_and_wait();

							// The training loss on the validation data, for display: in numWorkers parts, as
							// MeanLossOnWorkers() splits it, so it adds up to the same result
							if (numLossStats > 0)
							{
								for (size_t part = v; part < numWorkers; part += numValidators)
									worker.GetLoss().AccumulateMeanStatistics(validationOutput, validationTarget, validationSamples, part, numWorkers, lossStats[part].data());
							}
							else if (v == 0)
							{
								overlappedTrainingLoss = worker.GetLoss().GetMeanLoss(validationOutput, validationTarget, validationSamples);
							}

							validatorFinish[w] = Clock::now();
						});

						// The epoch's time is up to here, so the epoch times add up to the time taken
						times.Epoch = std::chrono::duration<double>(Clock::now() - epochStart).count();

						pending = PendingValidation{ epoch, learningRate, times, validationStart };

						if (!keepGoing)
							break;

						learningRate *= learningRateDecay;

						continue;
					}

					auto verifyStart = Clock::now();

					// Validate on all workers, each taking every numWorkers'th chunk. The other workers last got the main
					// weights before the epoch's final update, so refresh them first.
					for (size_t w = 1; w < numWorkers; w++)
					{
						modelTrainerWorkers[w]->CopyWeightsFrom(mainWorker->GetOptimizer());
					}

					workerPool.Run([&](Worker& worker, size_t w) { worker.VerifyModel(verifyInput, verifyOutput.data(), verifySamples, w, numWorkers); });

					times.Verify = std::chrono::duration<double>(Clock::now() - verifyStart).count();

					// The training loss on the validation data, for display (MR-STFT over 9 s takes a while, so split it across workers)
					double trainingLoss = MeanLossOnWorkers(workerPool, verifyOutput.data() + receptiveField, verifyTarget + receptiveField, verifySamples - receptiveField);

					times.Epoch = std::chrono::duration<double>(Clock::now() - epochStart).count();

					if (!ReportEpoch(epoch, learningRate, times, trainingLoss, verifyOutput.data(), verifyTarget, verifySamples, *modelBackprop))
						break;

					learningRate *= learningRateDecay;
				}

				// The last epoch's validation, if it's still running
				if (pending)
					finishPending();
			}

			void TrainIdentity(std::vector<float>& data)
			{
				size_t verifySamples = (size_t)(data.size() * .1f);

				TrainModel(data.data(), data.data(), data.size() - verifySamples, data.data() + verifySamples, data.data() + verifySamples, verifySamples);
			}

			void Train(std::pair<std::vector<float>, std::vector<float>>& dataPair)
			{
				size_t numSamples = dataPair.first.size();
				size_t verifySamples = (size_t)(numSamples * .1f);

				TrainModel(dataPair.first.data(), dataPair.second.data(), numSamples - verifySamples, dataPair.first.data() + verifySamples, dataPair.second.data() + verifySamples, verifySamples);
			}

		private:
			using Worker = TrainerWorkerT<T, ModelType>;

			// An epoch's times, in seconds, for its report
			struct EpochTimes
			{
				double Epoch = 0;
				double Train = 0;
				double Verify = 0;
				double ThreadTotal = 0;
				double ThreadForward = 0;
				double ThreadBack = 0;
				bool Overlapped = false;	// validated while the next epoch trained, so Verify isn't part of Epoch
			};

			static double Median(std::vector<double> values)
			{
				std::sort(values.begin(), values.end());

				return values[values.size() / 2];
			}

			// Forward, loss and backward for a mini-batch on the CPU workers (a batch each, in turn), adding up the weight
			// gradients in the main worker's optimizer
			void TrainMiniBatchOnWorkers(WorkerPoolT<Worker>& workerPool, const std::vector<TrainingDataBatch>& miniBatch, const T* input, const T* target, double lossScale)
			{
				for (auto& worker : modelTrainerWorkers)
				{
					worker->Reset();
				}

				for (size_t w = 1; w < modelTrainerWorkers.size(); w++)
				{
					modelTrainerWorkers[w]->CopyWeightsFrom(mainWorker->GetOptimizer());
				}

				for (size_t b = 0; b < miniBatch.size(); b++)
				{
					modelTrainerWorkers[b % modelTrainerWorkers.size()]->AddBatch(miniBatch[b]);
				}

				workerPool.Run([&](Worker& worker, size_t) { worker.TrainBatches(input, target, lossScale); });

				for (size_t w = 1; w < std::min(modelTrainerWorkers.size(), miniBatch.size()); w++)
				{
					modelTrainerWorkers[w]->AddDWeightsTo(mainWorker->GetOptimizer());
				}
			}

			// Gives the mini-batch trainer the training data and checks it (see SetMiniBatchTrainer()). On a failure,
			// either drops it (training on the CPU workers) or throws MiniBatchTrainerError.
			void StartMiniBatchTrainer(const T* input, const T* target, size_t numSamples, const std::vector<TrainingDataBatch>& batches)
			{
				std::string problem;

				try
				{
					miniBatchTrainer->SetTrainingData(input, target, numSamples, batches);

					const MiniBatchCheck check = CompareMiniBatchTrainer(input, target, batches);

					if (check.Passed())
					{
						std::cout << std::format("Checked {} against the CPU: gradients differ by {:.2g} with MSE, {:.2g} with the training loss (relative)",
							miniBatchTrainer->GetDescription(), check.ModelDifference, check.LossDifference) << std::endl;
					}
					else
					{
						problem = check.Problem();
					}
				}
				catch (const std::exception& e)
				{
					problem = e.what();
				}

				if (problem.empty())
					return;

				const std::string description = miniBatchTrainer->GetDescription();

				if (!miniBatchFallBack)
					throw MiniBatchTrainerError(description + ": " + problem);

				std::cout << "Not training on " << description << ": " << problem << ". Training on the CPU instead." << std::endl;

				miniBatchTrainer.reset();
			}

			// One mini-batch (the last of batches, whose data is at the end of the mini-batch trainer's buffers) on the
			// mini-batch trainer and on the CPU workers, at the current weights, with an MSE loss and then the training
			// loss. Leaves the weights and the optimizer as they were (with no gradients). The mini-batch trainer must
			// have the training data.
			MiniBatchCheck CompareMiniBatchTrainer(const T* input, const T* target, const std::vector<TrainingDataBatch>& batches)
			{
				const size_t count = std::min(miniBatchSize, batches.size());
				const std::vector<TrainingDataBatch> miniBatch(batches.end() - count, batches.end());
				const double lossScale = 1.0 / (double)count;

				MiniBatchCheck check;

				const LossSpec trainingLoss = lossSpec;

				SetLoss(LossSpec{ LossTerm{ "mse", 1.0, {} } });

				check.ModelDifference = CompareGradients(miniBatch, input, target, lossScale, check);

				SetLoss(trainingLoss);

				check.LossDifference = CompareGradients(miniBatch, input, target, lossScale, check);

				// For testing the fallback: CPUGRAD_FAIL_MINI_BATCH_CHECK=1 fails every check
				if (const char* fail = std::getenv("CPUGRAD_FAIL_MINI_BATCH_CHECK"))
				{
					if (std::atoi(fail) != 0)
						check.ModelDifference = std::numeric_limits<double>::infinity();
				}

				return check;
			}

			// The mini-batch's gradients on the mini-batch trainer and on the CPU workers, with the current loss: their
			// difference (see MiniBatchCheck), with the times put in check
			double CompareGradients(const std::vector<TrainingDataBatch>& miniBatch, const T* input, const T* target, double lossScale, MiniBatchCheck& check)
			{
				AdamOptimizerT<T>& optimizer = mainWorker->GetOptimizer();

				auto gradients = [&]()
				{
					std::vector<T> all;

					for (auto& block : optimizer.GetWeightGrads())
						all.insert(all.end(), block.GetDWeights(), block.GetDWeights() + block.GetNumWeights());

					return all;
				};

				auto millisecondsSince = [](Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };

				optimizer.ResetGradients();

				Clock::time_point start = Clock::now();

				miniBatchTrainer->TrainMiniBatch(miniBatch, input, target, lossScale, optimizer);

				check.MiniBatchTrainerMs = millisecondsSince(start);

				const std::vector<T> trainerGradients = gradients();

				{
					WorkerPoolT<Worker> workerPool(modelTrainerWorkers);

					start = Clock::now();

					TrainMiniBatchOnWorkers(workerPool, miniBatch, input, target, lossScale);

					check.WorkersMs = millisecondsSince(start);
				}

				const std::vector<T> workerGradients = gradients();

				optimizer.ResetGradients();

				double squaredDifferences = 0;
				double squaredGradients = 0;
				bool finite = true;

				for (size_t i = 0; i < workerGradients.size(); i++)
				{
					const double difference = (double)trainerGradients[i] - (double)workerGradients[i];

					finite = finite && std::isfinite(trainerGradients[i]);

					squaredDifferences += difference * difference;
					squaredGradients += (double)workerGradients[i] * (double)workerGradients[i];
				}

				if (!finite)
					return std::numeric_limits<double>::infinity();

				return std::sqrt(squaredDifferences / std::max(squaredGradients, std::numeric_limits<double>::min()));
			}

			// Prints an epoch's line (and for the first, its times), and keeps its weights (from weightsModel, which has
			// them) if it's the best so far. verifyOutput is the model's output on the validation data. Returns false if
			// the epoch callback says to stop.
			bool ReportEpoch(size_t epoch, float learningRate, const EpochTimes& times, double trainingLoss, const T* verifyOutput, const T* verifyTarget, size_t verifySamples,
				ModelType& weightsModel)
			{
				const size_t receptiveField = modelBackprop->GetReceptiveField();

				if (epoch == 0)
				{
					if (times.Overlapped)
						std::cout << "Train: " << times.Train << " Other: " << (times.Epoch - times.Train) << " Verify: " << times.Verify << " (during the next epoch)" << std::endl;
					else
						std::cout << "Train: " << times.Train << " Verify: " << times.Verify << " Other: " << (times.Epoch - times.Train - times.Verify) << std::endl;

					std::cout << "Thread - Forward: " << times.ThreadForward << " Back: " << times.ThreadBack << " Other: " << (times.ThreadTotal - times.ThreadForward - times.ThreadBack) << std::endl;
				}

				std::cout << "Epoch " << std::format("{:3d}", (epoch + 1)) << ": " << std::format("{:.2f}", times.Epoch) << "s LR: " << std::format("{:.5f}", learningRate) << " " << lossFunction->GetName() << ": " << std::format("{:.8f}", trainingLoss);

				// The best epoch is picked by the evaluation loss, computed on one thread so the choice doesn't depend on the thread count
				double err = lossEvalFunction.GetMeanLoss(verifyOutput + receptiveField, verifyTarget + receptiveField, verifySamples - receptiveField);

				if (lossEvalFunction.GetName() != lossFunction->GetName())
				{
					std::cout << " " << lossEvalFunction.GetName() << ": " << std::format("{:.8f}", err);
				}

				if (err < minLoss)
				{
					// save weights
					auto it = bestWeights.begin();

					weightsModel.GetWeights(it);

					std::cout << " *";

					minLoss = err;
					bestEpoch = epoch + 1;
				}

				std::cout << std::endl;

				epochsCompleted = epoch + 1;

				if (epochCallback)
					return epochCallback(epoch, err);

				return true;
			}

			// Mean training loss, split across the workers (each with its own loss instance) if the loss supports it
			double MeanLossOnWorkers(WorkerPoolT<Worker>& workerPool, const T* output, const T* target, size_t numSamples)
			{
				const size_t numStats = lossFunction->GetNumMeanStatistics();

				if (numStats == 0)
					return lossFunction->GetMeanLoss(output, target, numSamples);

				const size_t numWorkers = modelTrainerWorkers.size();

				std::vector<std::vector<double>> workerStats(numWorkers, std::vector<double>(numStats, 0.0));

				workerPool.Run([&](Worker& worker, size_t w) { worker.GetLoss().AccumulateMeanStatistics(output, target, numSamples, w, numWorkers, workerStats[w].data()); });

				std::vector<double> stats(numStats, 0.0);

				for (auto& partStats : workerStats)
				{
					for (size_t s = 0; s < numStats; s++)
						stats[s] += partStats[s];
				}

				return lossFunction->MeanLossFromStatistics(stats.data(), numSamples);
			}

			size_t trainingSize = 8192;
			size_t miniBatchSize = 16;
			float initialLearningRate = 0.004f;
			float learningRateDecay = 0.993f;
			size_t epochsCompleted = 0;
			size_t bestEpoch = 0;
			std::mt19937 rand;
			std::vector<std::unique_ptr<Worker>> modelTrainerWorkers;
			std::unique_ptr<MiniBatchTrainerT<T>> miniBatchTrainer;	// null: the workers train
			bool miniBatchFallBack = false;	// on a failed start or check, train on the workers instead
			Worker* mainWorker;
			ModelType* modelBackprop;
			LossSpec lossSpec;
			std::unique_ptr<LossT<T>> lossFunction;	// for reporting the training loss on the validation data
			LossEvalType lossEvalFunction;
			size_t maxEpochs = 1000;
			std::vector<float> bestWeights;
			std::vector<float> initialWeights;	// empty: start from random weights
			double minLoss;
			std::function<bool(size_t epoch, double loss)> epochCallback;
	};

	template <typename T, typename ModelType>
	class TrainerWorkerT : public TrainingContextT<T>
	{
		public:
			// coreID: the core to pin the worker's thread to, or none to leave it unpinned
			TrainerWorkerT(std::optional<uint32_t> coreID, size_t trainingSize, std::unique_ptr<ModelType> model = std::make_unique<ModelType>()) :
				coreID(coreID),
				modelBackprop(std::move(model)),
				optimizer(),
				bufferArena(modelBackprop->GetMaxScratchBufferSize(trainingSize))
			{
				this->modelBackprop->SetTrainingContext(static_cast<TrainingContextT<T>*>(this));
			}

			void SetLoss(std::unique_ptr<LossT<T>> loss)
			{
				lossFunction = std::move(loss);
			}

			LossT<T>& GetLoss()
			{
				return *lossFunction;
			}

			ModelType* GetModel()
			{
				return modelBackprop.get();
			}

			AdamOptimizerT<T>& GetOptimizer()
			{
				return optimizer;
			}

			BatchBufferArenaT<T>& GetBufferArena() override
			{
				return bufferArena;
			}

			void CopyWeightsFrom(AdamOptimizerT<T>& optimizer)
			{
				this->optimizer.CopyWeightsFrom(optimizer);
			}

			void AddDWeightsTo(AdamOptimizerT<T>& optimizer)
			{
				this->optimizer.AddDWeightsTo(optimizer);
			}

			void AddWeightGradient(T* weights, T* dWeights, size_t numWeights, float learningRateScale = 1.0f) override
			{
				optimizer.AddWeightGradient(weights, dWeights, numWeights, learningRateScale);
			}

			void Reset()
			{
				batches.clear();
				optimizer.ResetGradients();
			}

			void AddBatch(const TrainingDataBatch& batch)
			{
				batches.push_back(batch);
			}

			void ResetDurations()
			{
				totalDuration = Clock::duration::zero();
				forwardDuration = Clock::duration::zero();
				backDuration = Clock::duration::zero();
			}

			void AddDurations(Clock::duration& total, Clock::duration& forward, Clock::duration& back)
			{
				total += totalDuration;
				forward += forwardDuration;
				back += backDuration;
			}
	
			void ApplyHPF(T* data, size_t numSamples)
			{
				constexpr T coefficient = T(0.85);

				for (size_t n = numSamples - 1; n > 0; --n)
				{
					data[n] = data[n] - (coefficient * data[n - 1]);
				}

				data[0] = data[0] * (1.0f - coefficient);
			}

			void PinThread()
			{
				if (coreID)
					ThreadAffinityManager::PinCurrentThread(*coreID);

				//ThreadAffinityManager::SetHighPerformancePriority();
			}

			// Forward, loss and backward for the batches added since the last Reset(), accumulating weight gradients
			void TrainBatches(const T* input, const T* target, double lossScale)
			{
				auto totalStart = Clock::now();

				for (auto& b : batches)
				{
					size_t numSamples = b.Size;

					size_t receptiveField = modelBackprop->GetReceptiveField();
					size_t outputSize = numSamples - receptiveField;

					bufferArena.template GetBuffer<1>(batchInput, numSamples);

					float* batchInPtr = batchInput.GetData();
					std::copy(input + b.Offset, input + b.Offset + numSamples, batchInPtr);

					bufferArena.template GetBuffer<1>(forwardOutput, outputSize);

					forwardOutput.SetZero();

					auto forwardStart = Clock::now();
					modelBackprop->Forward(batchInput, forwardOutput);
					forwardDuration += (Clock::now() - forwardStart);

					auto outputGradient = bufferArena.template GetScratchBuffer<1>(outputSize);
					outputGradient.SetZero();

					auto batchTarget = bufferArena.template GetScratchBuffer<1>(outputSize);

					auto batchTargetPtr = batchTarget.GetData();
					std::copy(target + b.Offset + receptiveField, target + b.Offset + numSamples, batchTargetPtr);

					//ApplyHPF(batchTargetPtr, outputSize);
					//ApplyHPF(forwardOutput.GetData(), outputSize);

					lossFunction->ComputeLoss(forwardOutput.GetDataConst(), batchTarget.GetDataConst(), outputGradient.GetData(), outputSize, lossScale);

					//std::cout << "Batch loss: " << lossFunction->GetMeanLoss(forwardOutput.GetDataConst(), batchTarget.GetDataConst(), outputSize) / (float)outputSize << std::endl;

					bufferArena.FreeScratchBuffer(batchTarget);

					// Really shouldn't need this
					auto layerOutputGradient = bufferArena.template GetScratchBuffer<1>(numSamples);

					auto backStart = Clock::now();
					modelBackprop->Backward(batchInput, outputGradient, layerOutputGradient);
					backDuration += (Clock::now() - backStart);

					bufferArena.FreeScratchBuffer(layerOutputGradient);
					bufferArena.FreeScratchBuffer(outputGradient);
				}

				totalDuration += (Clock::now() - totalStart);
			}

			// Model output, computed in chunks of VerifyChunkSize output samples. firstChunk and chunkStride let several
			// workers split the work: each computes every chunkStride'th chunk, starting at firstChunk.
			void VerifyModel(const T* input, T* output, const size_t totalSamples, size_t firstChunk = 0, size_t chunkStride = 1)
			{
				size_t outputSize = VerifyChunkSize;
				size_t receptiveField = modelBackprop->GetReceptiveField();
				size_t batchSize = outputSize + receptiveField;
				size_t currentOffset = receptiveField + (firstChunk * outputSize);	// ** NOTE - we will have invalid data for the initial receptive field

				bufferArena.template GetBuffer<1>(forwardOutput, outputSize);
				bufferArena.template GetBuffer<1>(batchInput, batchSize);

				while (currentOffset < totalSamples)
				{
					size_t samplesRemaining = totalSamples - currentOffset;

					size_t trainingStart = currentOffset - receptiveField;

					T* batchInPtr = batchInput.GetData();

					std::copy(input + trainingStart, input + trainingStart + receptiveField + std::min(outputSize, samplesRemaining), batchInPtr);

					forwardOutput.SetZero();

					modelBackprop->Forward(batchInput, forwardOutput);

					size_t toCopy = std::min(outputSize, samplesRemaining);
					T* forwardOutputPtr = forwardOutput.GetData();
					std::copy(forwardOutputPtr, forwardOutputPtr + toCopy, output + currentOffset);

					currentOffset += outputSize * chunkStride;
				}
			}

			void TestBackprop(size_t weightIndex, const T* input, T* target, const size_t numSamples)
			{
				T* weightPtr = optimizer.GetWeightPtr(weightIndex);
				T* dWeightPtr = optimizer.GetDWeightPtr(weightIndex);

				modelBackprop->RandomizeWeights();

				size_t receptiveField = modelBackprop->GetReceptiveField();
				size_t outputSize = numSamples - receptiveField;

				if (forwardOutput.GetNumCols() == 0)
				{
					forwardOutput = bufferArena.template GetBuffer<1>(outputSize);
				}

				if (batchInput.GetNumCols() == 0)
				{
					batchInput = bufferArena.template GetBuffer<1>(numSamples);
				}

				float* batchInPtr = batchInput.GetData();
				std::copy(input, input + numSamples, batchInPtr);

				auto batchTarget = bufferArena.template GetScratchBuffer<1>(outputSize);
				auto batchTargetPtr = batchTarget.GetData();
				std::copy(target, target + numSamples, batchTargetPtr);

				double delta = 0.001;

				T originalWeight = *weightPtr;

				*weightPtr = originalWeight + (T)delta;

				forwardOutput.SetZero();

				modelBackprop->Forward(batchInput.Slice(numSamples), forwardOutput);

				double upErr = lossFunction->GetMeanLoss(forwardOutput.GetDataConst(), batchTarget.Slice(receptiveField, outputSize).GetDataConst(), outputSize);

				*weightPtr = originalWeight - (T)delta;

				forwardOutput.SetZero();

				modelBackprop->Forward(batchInput.Slice(numSamples), forwardOutput.Slice(outputSize));

				double downErr = lossFunction->GetMeanLoss(forwardOutput.GetDataConst(), batchTarget.Slice(receptiveField, outputSize).GetDataConst(), outputSize);

				*weightPtr = originalWeight;

				forwardOutput.SetZero();

				optimizer.ResetGradients();

				modelBackprop->Forward(batchInput.Slice(numSamples), forwardOutput);

				auto outputGradient = bufferArena.template GetScratchBuffer<1>(outputSize);
				outputGradient.SetZero();

				lossFunction->ComputeLoss(forwardOutput.GetDataConst(), batchTarget.Slice(receptiveField, outputSize).GetDataConst(), outputGradient.GetData(), outputSize, 1.0f);

				modelBackprop->Backward(batchInput.Slice(numSamples), outputGradient.Slice(outputSize), forwardOutput.Slice(numSamples));

				bufferArena.FreeScratchBuffer(outputGradient);

				bufferArena.FreeScratchBuffer(batchTarget);

				double numGrad = (upErr - downErr) / (2.0 * delta);

				double relErr = (*dWeightPtr - numGrad) / std::max({ std::abs((double)*dWeightPtr), std::abs(numGrad), 1e-8 });

				std::cout << "DWeight: " << *dWeightPtr << " NumGrad: " << numGrad << " RelErr: " << relErr << std::endl;
			}


		private:
			static constexpr size_t VerifyChunkSize = 8192;

			std::optional<uint32_t> coreID;
			std::vector<TrainingDataBatch> batches;
			std::unique_ptr<ModelType> modelBackprop;
			std::unique_ptr<LossT<T>> lossFunction;
			AdamOptimizerT<T> optimizer;
			BatchBufferArenaT<T> bufferArena;
			ChannelBufferDynamic<float, 1> batchInput;
			ChannelBufferDynamic<float, 1> forwardOutput;
			Clock::duration forwardDuration = Clock::duration::zero();
			Clock::duration backDuration = Clock::duration::zero();
			Clock::duration totalDuration = Clock::duration::zero();

	};
}
