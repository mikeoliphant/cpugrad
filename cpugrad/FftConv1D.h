// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cassert>
#include <complex>
#include <type_traits>
#include <vector>

#include "AudioDsp/AlignedVector.h"
#include "AudioDsp/RealFFT.h"

#include "BackpropModel.h"
#include "Conv1D.h"

namespace cpugrad
{
	// A drop-in replacement for Conv1DBackpropT (without dilation) for long kernels, computed with FFTs: its cost barely
	// depends on the kernel size. The results match Conv1DBackpropT's up to rounding, and the weights have the same order.
	//
	// Backward() reuses the spectra computed by Forward(), so it must follow the Forward() call for the same input, with the
	// weights unchanged in between. The input size is fixed by the first Forward().
	//
	// The kernel size is set at runtime (FftConv1DBackpropT has a fixed one). The weights are in buffers from the training
	// context's arena, so they can only be set or read after SetTrainingContext().
	//
	// FftT is the FFTs' precision.
	template <typename T, int InChannels, int OutChannels, bool DoBias, typename FftT = double>
	class FftConv1DBackpropDynamicT : public BackpropModelT<T, InChannels, OutChannels>
	{
		using BackpropModelT<T, InChannels, OutChannels>::trainingContext;

	public:
		// The trainer's learning rate is multiplied by learningRateScale for this layer's weights
		explicit FftConv1DBackpropDynamicT(size_t kernelSize, float learningRateScale = 1.0f) :
			kernelSize(kernelSize),
			learningRateScale(learningRateScale)
		{
		}

		// Like Conv1DBackpropT, adds to the output:
		//   output(i, t) += sum over input channels j and taps k of kernel(i, j)[k] * input(j, t + k)
		void Forward(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& output) override
		{
			assert(input.GetNumCols() == (output.GetNumCols() + GetReceptiveField()));

			AllocateBuffers(input.GetNumCols());

			for (int j = 0; j < InChannels; j++)
				ForwardFft(input, j, inputSpectra[j]);

			for (int n = 0; n < NumKernels; n++)
				ForwardFft<1>(kernels[n], 0, kernelSpectra[n]);

			auto sum = sumSpectrum.GetEigenMap();

			for (int i = 0; i < OutChannels; i++)
			{
				sum.setZero();

				// A correlation, so the kernel's spectrum is conjugated
				for (int j = 0; j < InChannels; j++)
					sum += kernelSpectra[KernelIndex(i, j)].GetEigenMapConst().conjugate().cwiseProduct(inputSpectra[j].GetEigenMapConst());

				InverseFftAccumulate(output, i);
			}

			if constexpr (DoBias)
				output.GetEigenMap().colwise() += bias;
		}

		// Like Conv1DBackpropT, adds to dInput and to the weight gradients
		void Backward(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& dOutput, const ChannelRowSpan<T, InChannels>& dInput) override
		{
			assert(input.GetNumCols() == dInput.GetNumCols());

			BackwardNoDInput(input, dOutput);

			auto sum = sumSpectrum.GetEigenMap();

			for (int j = 0; j < InChannels; j++)
			{
				sum.setZero();

				for (int i = 0; i < OutChannels; i++)
					sum += kernelSpectra[KernelIndex(i, j)].GetEigenMapConst().cwiseProduct(dOutputSpectra[i].GetEigenMapConst());

				InverseFftAccumulate(dInput, j);
			}
		}

		void BackwardNoDInput(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& dOutput) override
		{
			(void)input;

			assert(input.GetNumCols() == (dOutput.GetNumCols() + GetReceptiveField()));
			assert(input.GetNumCols() == inputSize);	// Forward() has to have run on this input

			if constexpr (DoBias)
				dBias.noalias() += dOutput.GetEigenMapConst().rowwise().sum();

			auto product = sumSpectrum.GetEigenMap();

			for (int i = 0; i < OutChannels; i++)
			{
				ForwardFft(dOutput, i, dOutputSpectra[i]);

				for (int j = 0; j < InChannels; j++)
				{
					product = dOutputSpectra[i].GetEigenMapConst().conjugate().cwiseProduct(inputSpectra[j].GetEigenMapConst());

					InverseFftAccumulate<1>(dKernels[KernelIndex(i, j)], 0);
				}
			}
		}

		size_t GetNumFeatures() override
		{
			return InChannels * kernelSize;
		}

		size_t GetReceptiveField() override
		{
			return kernelSize - 1;
		}

		size_t GetNumWeights() override
		{
			return (NumKernels * kernelSize) + (DoBias ? OutChannels : 0);
		}

		void SetWeights(std::vector<float>::iterator& inWeights) override
		{
			for (auto& kernel : kernels)
				for (size_t k = 0; k < kernelSize; k++)
					kernel(0, k) = *(inWeights++);

			if constexpr (DoBias)
			{
				for (size_t i = 0; i < OutChannels; i++)
					bias(i) = *(inWeights++);
			}
		}

		void GetWeights(std::vector<float>::iterator& outWeights) override
		{
			for (auto& kernel : kernels)
				for (size_t k = 0; k < kernelSize; k++)
					*(outWeights++) = kernel(0, k);

			if constexpr (DoBias)
			{
				for (size_t i = 0; i < OutChannels; i++)
					*(outWeights++) = bias(i);
			}
		}

		void SetTrainingContext(TrainingContextT<T>* context) override
		{
			for (auto* buffers : { &kernels, &dKernels })
			{
				for (auto& buffer : *buffers)
				{
					context->GetBufferArena().GetBuffer(buffer, kernelSize);

					buffer.SetZero();
				}
			}

			BackpropModelT<T, InChannels, OutChannels>::SetTrainingContext(context);
		}

		void AddWeightGradients() override
		{
			for (int n = 0; n < NumKernels; n++)
			{
				trainingContext->AddWeightGradient(kernels[n].GetData(), dKernels[n].GetData(), kernelSize, learningRateScale);
			}

			if constexpr (DoBias)
			{
				trainingContext->AddWeightGradient(bias.data(), dBias.data(), OutChannels, learningRateScale);
			}
		}

	private:
		using Bin = std::complex<FftT>;

		static constexpr int NumKernels = InChannels * OutChannels;

		static_assert(CHANNEL_BUFFER_ALIGN >= AudioDsp::SIMD_ALIGNMENT, "ChannelBuffers have to be aligned enough for RealFFT");

		// The kernel from input channel j to output channel i (in the order of GetWeights())
		static int KernelIndex(int i, int j)
		{
			return (i * InChannels) + j;
		}

		void AllocateBuffers(size_t numSamplesIn)
		{
			if (inputSize != 0)
			{
				assert(numSamplesIn == inputSize);

				return;
			}

			inputSize = numSamplesIn;

			// An FFT as long as the input is enough. Samples do wrap around, but not into the ones that are kept.
			// Sizes have to be 2^a * 3^b * 5^c with a >= 5, so multiples of 32.
			size_t fftSize = ((inputSize + 31) / 32) * 32;

			while (!AudioDsp::RealFFT<FftT>::IsValidSize(fftSize))
				fftSize += 32;

			fft.Init(fftSize);

			auto& arena = trainingContext->GetBufferArena();

			arena.GetBuffer(timeBuffer, fftSize);
			arena.GetBuffer(sumSpectrum, fft.GetNumBins());

			for (auto& spectrum : inputSpectra)
				arena.GetBuffer(spectrum, fft.GetNumBins());

			for (auto& spectrum : kernelSpectra)
				arena.GetBuffer(spectrum, fft.GetNumBins());

			for (auto& spectrum : dOutputSpectra)
				arena.GetBuffer(spectrum, fft.GetNumBins());
		}

		// The spectrum of one channel, zero-padded to the FFT size
		template <int Channels>
		void ForwardFft(const ChannelRowSpan<T, Channels>& samples, int channel, ChannelBufferDynamic<Bin, 1>& spectrum)
		{
			const size_t numSamples = samples.GetNumCols();

			timeBuffer.Slice(numSamples).GetEigenMap() = samples.GetEigenMapConst().row(channel).template cast<FftT>();
			timeBuffer.SetZero(numSamples, timeBuffer.GetNumCols() - numSamples);

			fft.Forward({ timeBuffer.GetDataConst(), timeBuffer.GetNumCols() }, { spectrum.GetData(), spectrum.GetNumCols() });
		}

		// Adds the start of sumSpectrum's inverse to one channel
		template <int Channels>
		void InverseFftAccumulate(const ChannelRowSpan<T, Channels>& samples, int channel)
		{
			fft.Inverse({ sumSpectrum.GetData(), sumSpectrum.GetNumCols() }, { timeBuffer.GetData(), timeBuffer.GetNumCols() });

			samples.GetEigenMap().row(channel) += (timeBuffer.Slice(samples.GetNumCols()).GetEigenMapConst() * fft.GetInverseScale()).template cast<T>();
		}

		const size_t kernelSize;
		const float learningRateScale;

		// Each kernel is stored as a one-channel signal, with a column per tap
		std::array<ChannelBufferDynamic<T, 1>, NumKernels> kernels;
		std::array<ChannelBufferDynamic<T, 1>, NumKernels> dKernels;
		Eigen::Vector<T, OutChannels> bias;
		Eigen::Vector<T, OutChannels> dBias;

		AudioDsp::RealFFT<FftT> fft;
		size_t inputSize = 0;

		// One buffer per spectrum, because the FFTs need each channel's samples and bins to be contiguous
		ChannelBufferDynamic<FftT, 1> timeBuffer;
		ChannelBufferDynamic<Bin, 1> sumSpectrum;
		std::array<ChannelBufferDynamic<Bin, 1>, InChannels> inputSpectra;
		std::array<ChannelBufferDynamic<Bin, 1>, NumKernels> kernelSpectra;
		std::array<ChannelBufferDynamic<Bin, 1>, OutChannels> dOutputSpectra;
	};

	template <typename T, int InChannels, int OutChannels, int KernelSize, bool DoBias, typename FftT = double>
	class FftConv1DBackpropT : public FftConv1DBackpropDynamicT<T, InChannels, OutChannels, DoBias, FftT>
	{
	public:
		FftConv1DBackpropT() :
			FftConv1DBackpropDynamicT<T, InChannels, OutChannels, DoBias, FftT>(KernelSize)
		{
		}
	};

	// Conv1DBackpropT for short kernels, FftConv1DBackpropT for long ones. FFTs are already slightly faster at 16 taps (with
	// one output channel), but short kernels stay direct so that existing models train exactly as before.
	template <typename T, int InChannels, int OutChannels, int KernelSize, bool DoBias>
	using AutoConv1DBackpropT = std::conditional_t<(KernelSize > 32),
		FftConv1DBackpropT<T, InChannels, OutChannels, KernelSize, DoBias>,
		Conv1DBackpropT<T, InChannels, OutChannels, KernelSize, DoBias, 1>>;
}
