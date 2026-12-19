// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include "BackpropModel.h"
#include "PaddedWeights.h"

namespace cpugrad
{

	template <typename T, int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation>
	class Conv1DBackpropT : public BackpropModelT<T, InChannels, OutChannels>
	{
		using BackpropModelT<T, InChannels, OutChannels>::ComputeDW;
		using BackpropModelT<T, InChannels, OutChannels>::trainingContext;

	public:
		Conv1DBackpropT()
		{}

		void Forward(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& output) override
		{
			assert(input.GetNumCols() == (output.GetNumCols() + GetReceptiveField()));

			const size_t numSamplesOut = output.GetNumCols();

			PaddedWeightsT<T, InChannels, OutChannels, KernelSize> paddedWeights;

			for (int k = 0; k < KernelSize; k++)
				for (int j = 0; j < InChannels; j++)
					for (int i = 0; i < OutChannels; i++)
						paddedWeights(k, i, j) = weights[k](i, j);

			// In blocks, so that the output is still in the L1 cache when the bias is added
			for (size_t start = 0; start < numSamplesOut; start += ForwardBlockSize)
			{
				const size_t numSamples = std::min(ForwardBlockSize, numSamplesOut - start);

				auto outputBlock = output.Slice(start, numSamples);

				paddedWeights.template Process<EOutputInit::Accumulate>(input.GetDataConst(start + GetReceptiveField()), outputBlock.GetData(), Dilation, numSamples);

				if constexpr (DoBias)
					outputBlock.GetEigenMap().colwise() += bias;
			}
		}

		void Backward(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& dOutput, const ChannelRowSpan<T, InChannels>& dInput) override
		{
			assert(input.GetNumCols() == (dOutput.GetNumCols() + GetReceptiveField()));
			assert(input.GetNumCols() == dInput.GetNumCols());

			const size_t numSamplesOut = dOutput.GetNumCols();
			const auto doutMap = dOutput.GetEigenMapConst();

			if constexpr (DoBias)
			{
				dBias.noalias() += doutMap.rowwise().sum();
			}

			for (size_t k = 0; k < KernelSize; k++)
			{
				const int inputOffset = Dilation * (int)k;

				const auto inBlock = input.Slice(inputOffset, numSamplesOut);

				ComputeDW(dOutput.GetDataConst(), inBlock.GetDataConst(), dWeights[k].GetData(), numSamplesOut);
			}

			AccumulateInputGradients(dOutput, dInput);
		}

		size_t GetNumFeatures() override
		{
			return InChannels * KernelSize;
		}

		size_t GetReceptiveField() override
		{
			return (KernelSize - 1) * Dilation;
		}

		size_t GetNumWeights() override
		{
			return OutChannels * InChannels * KernelSize + (DoBias ? OutChannels : 0);
		}

		void RandomizeWeights(std::mt19937& rand) override
		{
			BackpropModelT<T, InChannels, OutChannels>::RandomizeWeights(rand);

			//if constexpr (DoBias)
			//{
			//	bias.setZero();
			//}
		}

		void SetWeights(std::vector<float>::iterator& inWeights) override
		{
			for (size_t i = 0; i < OutChannels; i++)
				for (size_t j = 0; j < InChannels; j++)
					for (size_t k = 0; k < KernelSize; k++)
						weights[k](i, j) = *(inWeights++);

			if constexpr (DoBias)
			{
				for (size_t i = 0; i < OutChannels; i++)
					bias(i) = *(inWeights++);
			}
		}

		void GetWeights(std::vector<float>::iterator& outWeights) override
		{
			for (size_t i = 0; i < OutChannels; i++)
				for (size_t j = 0; j < InChannels; j++)
					for (size_t k = 0; k < KernelSize; k++)
						*(outWeights++) = weights[k](i, j);

			if constexpr (DoBias)
			{
				for (size_t i = 0; i < OutChannels; i++)
					*(outWeights++) = bias(i);
			}
		}

		void AddWeightGradients() override
		{
			for (int k = 0; k < KernelSize; k++)
			{
				trainingContext->AddWeightGradient(weights[k].GetData(), dWeights[k].GetData(), OutChannels * InChannels);
			}

			if constexpr (DoBias)
			{
				trainingContext->AddWeightGradient(bias.data(), dBias.data(), OutChannels);
			}
		}

	private:
		static constexpr size_t ForwardBlockSize = 256;

		// The input gradients are a convolution of the output gradients with the transposed weights, running the other way in time:
		// dInput[s] += sum over k of (weights[k]^T * dOutput[s - (k * Dilation)])
		void AccumulateInputGradients(const ChannelRowSpan<T, OutChannels>& dOutput, const ChannelRowSpan<T, InChannels>& dInput)
		{
			const size_t numSamplesOut = dOutput.GetNumCols();
			const size_t receptiveField = GetReceptiveField();

			// Too short for any sample to be reached by the whole kernel
			if (numSamplesOut <= receptiveField)
			{
				for (size_t k = 0; k < KernelSize; k++)
					AccumulateInputGradients(k, dOutput.GetDataConst(), dInput.GetData(k * Dilation), numSamplesOut);

				return;
			}

			// The samples that the whole kernel reaches
			PaddedWeightsT<T, OutChannels, InChannels, KernelSize> transposedWeights;

			for (int k = 0; k < KernelSize; k++)
				for (int i = 0; i < OutChannels; i++)
					for (int j = 0; j < InChannels; j++)
						transposedWeights(KernelSize - 1 - k, j, i) = weights[k](i, j);

			transposedWeights.template Process<EOutputInit::Accumulate>(dOutput.GetDataConst(receptiveField), dInput.GetData(receptiveField), Dilation, numSamplesOut - receptiveField);

			// The samples at both ends, which are only reached by part of the kernel
			for (size_t k = 0; k < KernelSize; k++)
			{
				const size_t offset = k * Dilation;

				AccumulateInputGradients(k, dOutput.GetDataConst(), dInput.GetData(offset), receptiveField - offset);
				AccumulateInputGradients(k, dOutput.GetDataConst(numSamplesOut - offset), dInput.GetData(numSamplesOut), offset);
			}
		}

		// For a single kernel position
		void AccumulateInputGradients(size_t k, const T* dOutput, T* dInput, size_t numSamples)
		{
			if (numSamples == 0)
				return;

			PaddedWeightsT<T, OutChannels, InChannels, 1> transposedWeights;

			for (int i = 0; i < OutChannels; i++)
				for (int j = 0; j < InChannels; j++)
					transposedWeights(0, j, i) = weights[k](i, j);

			transposedWeights.template Process<EOutputInit::Accumulate>(dOutput, dInput, 1, numSamples);
		}

		alignas(CHANNEL_BUFFER_ALIGN) std::array<ChannelBuffer<T, OutChannels, InChannels>, KernelSize> weights;
		Eigen::Vector<T, OutChannels> bias;
		alignas(CHANNEL_BUFFER_ALIGN) std::array<ChannelBuffer<T, OutChannels, InChannels>, KernelSize> dWeights;
		Eigen::Vector<T, OutChannels> dBias;
	};
}
