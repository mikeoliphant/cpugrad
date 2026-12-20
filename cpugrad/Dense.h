// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include "BackpropModel.h"
#include "PaddedWeights.h"

namespace cpugrad
{
	// Layers up to this many channels in and out use the code written for the audio-shaped case (few channels, many
	// samples): fixed-size Eigen maps and NeuralAudio's MatMul kernels forward, NeuralAudio's tiled kernel for the input
	// gradient, with a transposed copy of the weights made for each use (which costs little next to the multiplication),
	// and OuterProductSum for the weight gradient (one accumulator per output channel, padded to a power of two).
	//
	// Larger layers use Eigen's matrix products on run-time-sized maps of the weights in place, so that a layer that is
	// wide, or used on only a few columns (such as one per capture), isn't dominated by copying its weights, needs no
	// large buffers on the stack, and doesn't trip Eigen's compile-time heuristics for fixed sizes (which overflow for
	// matrices of millions of values).
	//
	// Measured backward times (ClangCL, AVX2, 5700X) put the crossover between 64 and 128 channels: the kernels are faster up
	// to 64 (24 or 32 channels on 8192 columns: about 1.5-2x; 64: even), Eigen from about 128 (1.5x at 128 on 64 columns),
	// and much faster for wide layers on few columns (32 -> 1870 on 8 columns: 4x).
	inline constexpr int DenseMaxTiledChannels = 64;

	template <typename T, int InChannels, int OutChannels, bool DoBias>
	class DenseBackpropT : public BackpropModelT<T, InChannels, OutChannels>
	{
		using BackpropModelT<T, InChannels, OutChannels>::ComputeDW;
		using BackpropModelT<T, InChannels, OutChannels>::trainingContext;

	public:
		DenseBackpropT()
		{}

		void Forward(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& output) override
		{
			assert(input.GetNumCols() == output.GetNumCols());

			if constexpr (!UseTiledKernels)
			{
				auto outputMap = MapMatrix(output.GetData(), OutChannels, output.GetNumCols());

				outputMap.noalias() = MapMatrix(weights.GetDataConst(), OutChannels, InChannels) * MapMatrix(input.GetDataConst(), InChannels, input.GetNumCols());

				if constexpr (DoBias)
					outputMap.colwise() += MapVector(bias.GetDataConst(), OutChannels);
			}
			else if constexpr (DoBias)
			{
				MATMUL_BIAS(output, input, weights, bias, input.GetNumCols())

					//output.GetEigenMap().noalias() = (weights.GetEigenMapConst() * input.GetEigenMapConst()).colwise() + bias;
			}
			else
			{
				MATMUL(output, input, weights, input.GetNumCols())

					//output.GetEigenMap().noalias() = weights.GetEigenMapConst() * input.GetEigenMapConst();
			}
		}

		void Backward(const ChannelRowSpan<T, InChannels>& input,
			const ChannelRowSpan<T, OutChannels>& dOutput,
			const ChannelRowSpan<T, InChannels>& dInput) override
		{
			assert((input.GetNumCols() == dOutput.GetNumCols()) && (input.GetNumCols() == dInput.GetNumCols()));

			if constexpr (UseTiledKernels)
			{
				PaddedWeightsT<T, OutChannels, InChannels, 1> transposedWeights;

				for (int i = 0; i < OutChannels; i++)
					for (int j = 0; j < InChannels; j++)
						transposedWeights(0, j, i) = weights(i, j);

				transposedWeights.template Process<EOutputInit::Zero>(dOutput.GetDataConst(), dInput.GetData(), 1, dOutput.GetNumCols());
			}
			else
			{
				auto dInputMap = MapMatrix(dInput.GetData(), InChannels, dInput.GetNumCols());

				dInputMap.noalias() = MapMatrix(weights.GetDataConst(), OutChannels, InChannels).transpose() * MapMatrix(dOutput.GetDataConst(), OutChannels, dOutput.GetNumCols());
			}

			AccumulateDWeights(input, dOutput);
			AccumulateDBias(dOutput);
		}

		void BackwardNoDInput(const ChannelRowSpan<T, InChannels>& input,
			const ChannelRowSpan<T, OutChannels>& dOutput) override
		{
			assert(input.GetNumCols() == dOutput.GetNumCols());

			AccumulateDWeights(input, dOutput);
			AccumulateDBias(dOutput);
		}

		size_t GetNumWeights() override
		{
			return OutChannels * InChannels + (DoBias ? OutChannels : 0);
		}

		void RandomizeWeights(std::mt19937& rand) override
		{
			BackpropModelT<T, InChannels, OutChannels>::RandomizeWeights(rand);
		}

		void SetWeights(std::vector<float>::iterator& inWeights) override
		{
			for (size_t i = 0; i < OutChannels; i++)
				for (size_t j = 0; j < InChannels; j++)
					weights(i, j) = *(inWeights++);

			if constexpr (DoBias)
			{
				for (size_t i = 0; i < OutChannels; i++)
					bias(i, 0) = *(inWeights++);
			}
		}

		void GetWeights(std::vector<float>::iterator& outWeights) override
		{
			for (size_t i = 0; i < OutChannels; i++)
				for (size_t j = 0; j < InChannels; j++)
					*(outWeights++) = weights(i, j);

			if constexpr (DoBias)
			{
				for (size_t i = 0; i < OutChannels; i++)
					*(outWeights++) = bias(i, 0);
			}
		}

		void AddWeightGradients() override
		{
			trainingContext->AddWeightGradient(weights.GetData(), dWeights.GetData(), InChannels * OutChannels);

			if constexpr (DoBias)
			{
				trainingContext->AddWeightGradient(bias.GetData(), dBias.GetData(), OutChannels);
			}
		}

	private:
		static constexpr bool UseTiledKernels = (InChannels <= DenseMaxTiledChannels) && (OutChannels <= DenseMaxTiledChannels);

		// Run-time-sized maps (column-major, as ChannelBuffer stores its data), for large layers
		static Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> MapMatrix(T* data, size_t rows, size_t cols)
		{
			return Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>(data, (Eigen::Index)rows, (Eigen::Index)cols);
		}

		static Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> MapMatrix(const T* data, size_t rows, size_t cols)
		{
			return Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>>(data, (Eigen::Index)rows, (Eigen::Index)cols);
		}

		static Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>> MapVector(T* data, size_t size)
		{
			return Eigen::Map<Eigen::Vector<T, Eigen::Dynamic>>(data, (Eigen::Index)size);
		}

		static Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>> MapVector(const T* data, size_t size)
		{
			return Eigen::Map<const Eigen::Vector<T, Eigen::Dynamic>>(data, (Eigen::Index)size);
		}

		void AccumulateDWeights(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& dOutput)
		{
			if constexpr (UseTiledKernels)
			{
				ComputeDW(dOutput.GetDataConst(), input.GetDataConst(), dWeights.GetData(), dOutput.GetNumCols());
			}
			else
			{
				auto dWeightsMap = MapMatrix(dWeights.GetData(), OutChannels, InChannels);

				dWeightsMap.noalias() += MapMatrix(dOutput.GetDataConst(), OutChannels, dOutput.GetNumCols()) * MapMatrix(input.GetDataConst(), InChannels, input.GetNumCols()).transpose();
			}
		}

		void AccumulateDBias(const ChannelRowSpan<T, OutChannels>& dOutput)
		{
			if constexpr (DoBias && UseTiledKernels)
			{
				auto dBiasMap = dBias.GetEigenMap();

				dBiasMap.noalias() += dOutput.GetEigenMapConst().rowwise().sum();
			}
			else if constexpr (DoBias)
			{
				auto dBiasMap = MapVector(dBias.GetData(), OutChannels);

				dBiasMap.noalias() += MapMatrix(dOutput.GetDataConst(), OutChannels, dOutput.GetNumCols()).rowwise().sum();
			}
		}

		ChannelBuffer<T, OutChannels, InChannels> weights;
		ChannelBuffer<T, OutChannels, 1> bias;
		ChannelBuffer<T, OutChannels, InChannels> dWeights;
		ChannelBuffer<T, OutChannels, 1> dBias;
	};
}