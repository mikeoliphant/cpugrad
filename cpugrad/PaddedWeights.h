// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include "ChannelBuffer.h"
#include "MatMul.h"

namespace cpugrad
{
	using namespace NeuralAudio;

	// A copy of the weights of a convolution (or a matrix, if the kernel size is 1), laid out for NeuralAudio's TiledConvolution:
	// [kernel][in channel][out channel], with the out channels padded to a SIMD-friendly width.
	//
	// The copy is tiny compared to the number of samples that are processed with it, so it can be made for every use.
	template <typename T, int InChannels, int OutChannels, int KernelSize>
	class PaddedWeightsT
	{
	public:
		PaddedWeightsT()
		{
			panel.SetZero();
		}

		T& operator()(size_t k, size_t outChannel, size_t inChannel)
		{
			return panel(outChannel, (k * InChannels) + inChannel);
		}

		// "input" must be preceded by (KernelSize - 1) * dilation samples
		template <EOutputInit Init>
		void Process(const T* input, T* output, size_t dilation, size_t numSamples) const
		{
			static_assert(Init != EOutputInit::Colwise, "There is no bias");

			const T* weights = panel.GetDataConst();

			TiledConvolution<OutChannels, Width, Init>::template Process<TileFrames>(input, output,
				[weights](size_t k) { return weights + (k * InChannels * Width); }, static_cast<const T*>(nullptr),
				ConstSize<InChannels>{}, ConstSize<OutChannels>{}, ConstSize<KernelSize>{}, dilation, numSamples);
		}

	private:
		static constexpr size_t Width = ConvolutionPanels<OutChannels>::GetPanelWidth(OutChannels);

		// Wide panels use fewer frames, so that the accumulators still fit in the registers
		static constexpr size_t TileFrames = (Width <= 8) ? DefaultTileFrames : std::max<size_t>(1, (DefaultTileFrames * 8) / Width);

		ChannelBuffer<T, Width, InChannels * KernelSize> panel;
	};
}
