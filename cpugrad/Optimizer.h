// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <stdexcept> 
#include <vector>

#include "BatchBuffer.h"

namespace cpugrad
{
	template <typename T>
	class TrainingContextT
	{
	public:
		virtual ~TrainingContextT() {}

		virtual BatchBufferArenaT<T>& GetBufferArena() = 0;

		// The learning rate is multiplied by learningRateScale for these weights
		virtual void AddWeightGradient(T* weights, T* dWeights, size_t numWeights, float learningRateScale = 1.0f)
		{
			(void)weights;
			(void)dWeights;
			(void)numWeights;
			(void)learningRateScale;
		}
	};

	template <typename T>
	class AdamWeightGradientT
	{
		public:
			AdamWeightGradientT(T* weights, T* dWeights, size_t numWeights, float learningRateScale = 1.0f) :
				weights(weights),
				dWeights(dWeights),
				v(numWeights),
				m(numWeights),
				numWeights(numWeights),
				learningRateScale(learningRateScale)
			{
			}

			void ResetGradients()
			{
				std::fill(dWeights, dWeights + numWeights, 0);
			}

			T* GetWeights()
			{
				return weights;
			}

			T* GetDWeights()
			{
				return dWeights;
			}

			size_t GetNumWeights()
			{
				return numWeights;
			}

			// Adam's state (moments and timestep), for saving and restoring training checkpoints
			std::vector<T>& GetFirstMoment()
			{
				return m;
			}

			std::vector<T>& GetSecondMoment()
			{
				return v;
			}

			size_t GetTimestep() const
			{
				return t;
			}

			void SetTimestep(size_t timestep)
			{
				t = timestep;
			}

			double GetSumSquareDWeights()
			{
				double totalSumSq = 0.0;

				for (size_t w = 0; w < numWeights; w++)
				{
					totalSumSq += static_cast<double>(dWeights[w] * dWeights[w]);
				}

				return totalSumSq;
			}

			void ApplyGradients(float learningRate, float scaleFactor = 1.0f,
				float weightDecay = 0, // 0.01f,
				float beta1 = 0.9f,
				float beta2 = 0.999f,
				float epsilon = 1e-8f)
			{
				t++;

				learningRate *= learningRateScale;

				const float biasCorrection1 = 1.0f - (float)std::pow(beta1, t);
				const float biasCorrection2 = 1.0f - (float)std::pow(beta2, t);

				for (size_t w = 0; w < numWeights; w++)
				{
					// Apply scaling factor to the gradient uniformly
					float clipped_dw = dWeights[w] * scaleFactor;

					// AdamW Parameter Updates
					weights[w] -= learningRate * weightDecay * weights[w];

					m[w] = beta1 * m[w] + (1.0f - beta1) * clipped_dw;
					v[w] = beta2 * v[w] + (1.0f - beta2) * (clipped_dw * clipped_dw);

					float m_hat = m[w] / biasCorrection1;
					float v_hat = v[w] / biasCorrection2;

					//weights[w] -= (learningRate * m_hat) / ((float)std::sqrt(v_hat + epsilon));
					weights[w] -= (learningRate * m_hat) / ((float)std::sqrt(v_hat) + epsilon);
				}
			}

		private:
			T* weights;
			T* dWeights;
			std::vector<T> v;	// Second moment vector (moving average of squared gradients)
			std::vector<T> m;	// First moment vector (moving average of gradients)
			size_t t = 0;	// Timestep counter
			size_t numWeights;
			float learningRateScale;
	};

	template <typename T>
	class OptimizerT
	{
		public:
			virtual ~OptimizerT() = default;

			virtual void AddWeightGradient(T* weights, T* dWeights, size_t numWeights, float learningRateScale = 1.0f)
			{
				(void)weights;
				(void)dWeights;
				(void)numWeights;
				(void)learningRateScale;
			}

			virtual void SetLearningRate(float learningRate)
			{
				(void)learningRate;
			}

			virtual void ResetGradients()
			{
			}

			virtual void ApplyGradients(float externalScaleFactor)
			{
				(void)externalScaleFactor;
			}

			size_t GetTotWeights()
			{
				return totWeights;
			}

			virtual T* GetWeightPtr(size_t weightIndex)
			{
				(void)weightIndex;
			
				return nullptr;
			}

			virtual T* GetDWeightPtr(size_t weightIndex)
			{
				(void)weightIndex;

				return nullptr;
			}

		protected:
			size_t totWeights = 0;
	};

	template <typename T>
	class AdamOptimizerT : public OptimizerT<T>
	{
		public:
			void AddWeightGradient(T* weights, T* dWeights, size_t numWeights, float learningRateScale = 1.0f) override
			{
				weightGrads.emplace_back(weights, dWeights, numWeights, learningRateScale);

				this->totWeights += numWeights;
			}

			void SetLearningRate(float learningRate) override
			{
				this->learningRate = learningRate;
			}

			void CopyWeightsFrom(AdamOptimizerT& otherOptimizer)
			{
				for (size_t i = 0; i < weightGrads.size(); i++)
				{
					size_t numWeights = weightGrads[i].GetNumWeights();

					std::copy(otherOptimizer.GetWeightGrads()[i].GetWeights(), otherOptimizer.GetWeightGrads()[i].GetWeights() + numWeights, weightGrads[i].GetWeights());
				}
			}

			void AddDWeightsTo(AdamOptimizerT& otherOptimizer)
			{
				for (size_t i = 0; i < weightGrads.size(); i++)
				{
					size_t numWeights = weightGrads[i].GetNumWeights();

					const T* src = weightGrads[i].GetDWeights();
					T* dest = otherOptimizer.GetWeightGrads()[i].GetDWeights();

					for (size_t w = 0; w < numWeights; w++)
						dest[w] += src[w];
				}
			}

			void ResetGradients() override
			{
				for (AdamWeightGradientT<T>& grad : weightGrads)
				{
					grad.ResetGradients();
				}
			}

			void ApplyGradients(float scaleFactor) override
			{
				double totalSumSq = 0;

				for (AdamWeightGradientT<T>& grad : weightGrads)
				{
					totalSumSq += grad.GetSumSquareDWeights();
				}

				float gradNorm = std::sqrt(static_cast<float>(totalSumSq));

				float scaledMaxNorm = maxNorm / scaleFactor;

				if ((gradNorm > scaledMaxNorm) && (gradNorm > 0.0f))
				{
					scaleFactor = scaledMaxNorm / gradNorm;
				}

				for (AdamWeightGradientT<T>& grad : weightGrads)
				{
					grad.ApplyGradients(learningRate, scaleFactor);
				}
			}

			std::vector<AdamWeightGradientT<T>>& GetWeightGrads()
			{
				return weightGrads;
			}

			T* GetWeightPtr(size_t weightIndex) override
			{
				size_t weightsSoFar = 0;

				for (AdamWeightGradientT<T>& grad : weightGrads)
				{
					size_t gradNumWeights = grad.GetNumWeights();

					if (weightIndex < (weightsSoFar + gradNumWeights))
					{
						return grad.GetWeights() + (weightIndex - weightsSoFar);
					}

					weightsSoFar += gradNumWeights;
				}

				throw std::runtime_error("Weight index out of bounds");
			}

			T* GetDWeightPtr(size_t weightIndex) override
			{
				size_t weightsSoFar = 0;

				for (AdamWeightGradientT<T>& grad : weightGrads)
				{
					size_t gradNumWeights = grad.GetNumWeights();

					if (weightIndex < (weightsSoFar + gradNumWeights))
					{
						return grad.GetDWeights() + (weightIndex - weightsSoFar);
					}

					weightsSoFar += gradNumWeights;
				}

				throw std::runtime_error("Weight index out of bounds");
			}

		private:
			std::vector<AdamWeightGradientT<T>> weightGrads;
			float learningRate = 0.004;
			float learningRateDecay = 0.993f;
			float maxNorm = 1.0f;
	};
}
