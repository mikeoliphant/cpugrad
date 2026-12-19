// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <Eigen/Core>

namespace cpugrad
{
	// Adds the sum over time of the outer products of two signals to "output": [column][row] += rows[t][row] * columns[t][column]
	//
	// It uses explicit SIMD like NeuralAudio's TiledConvolution, so that the speed doesn't depend on the compiler vectorizing it.
	template <typename T, int NumRows, int NumCols>
	struct OuterProductSum
	{
	private:
		static constexpr size_t GetWidth()
		{
			size_t width = 4;

			while (width < NumRows)
				width *= 2;

			return width;
		}

		static constexpr size_t Width = GetWidth();

		using Packet = typename Eigen::internal::find_best_packet<T, (int)Width>::type;

		static constexpr size_t PacketSize = Eigen::internal::unpacket_traits<Packet>::size;
		static constexpr size_t NumPackets = Width / PacketSize;

		// About 8 accumulators keep two multiply-add units busy
		static constexpr size_t TargetAccumulators = 8;

		// At most 4 columns at a time. With 8, Clang keeps every column's value in a register as well as the accumulators, and
		// runs out of registers, which is twice as slow.
		static constexpr size_t MaxBlockCols = std::min<size_t>(4, std::max<size_t>(1, TargetAccumulators / NumPackets));

		// Long signals are split up, so that the data stays in the L1 cache for all blocks of columns
		static constexpr size_t ChunkFrames = 256;

		template <size_t BlockCols>
		static inline void ProcessBlock(const T* rows, const T* columns, T* output, size_t numFrames)
		{
			constexpr size_t FrameAccumulators = BlockCols * NumPackets;
			constexpr size_t Unroll = (TargetAccumulators + FrameAccumulators - 1) / FrameAccumulators;

			Packet acc[Unroll][BlockCols][NumPackets];

			for (size_t u = 0; u < Unroll; u++)
				for (size_t c = 0; c < BlockCols; c++)
					for (size_t p = 0; p < NumPackets; p++)
						acc[u][c][p] = Eigen::internal::pset1<Packet>(T(0));

			size_t frame = 0;

			for (; (frame + Unroll) <= numFrames; frame += Unroll)
			{
				for (size_t u = 0; u < Unroll; u++)
					AddFrame<BlockCols>(rows + ((frame + u) * NumRows), columns + ((frame + u) * NumCols), acc[u]);
			}

			for (; frame < numFrames; frame++)
				AddFrame<BlockCols>(rows + (frame * NumRows), columns + (frame * NumCols), acc[0]);

			for (size_t c = 0; c < BlockCols; c++)
			{
				T values[Width];

				for (size_t p = 0; p < NumPackets; p++)
				{
					Packet sum = acc[0][c][p];

					for (size_t u = 1; u < Unroll; u++)
						sum = Eigen::internal::padd(sum, acc[u][c][p]);

					Eigen::internal::pstoreu(values + (p * PacketSize), sum);
				}

				for (size_t r = 0; r < NumRows; r++)
					output[(c * NumRows) + r] += values[r];
			}
		}

		template <size_t BlockCols>
		static inline void AddFrame(const T* rows, const T* columns, Packet (&acc)[BlockCols][NumPackets])
		{
			Packet row[NumPackets];

			for (size_t p = 0; p < NumPackets; p++)
				row[p] = Eigen::internal::ploadu<Packet>(rows + (p * PacketSize));

			for (size_t c = 0; c < BlockCols; c++)
			{
				const Packet column = Eigen::internal::pset1<Packet>(columns[c]);

				for (size_t p = 0; p < NumPackets; p++)
					acc[c][p] = Eigen::internal::pmadd(row[p], column, acc[c][p]);

			}
		}

		template <size_t Col = 0>
		static inline void ProcessBlocks(const T* rows, const T* columns, T* output, size_t numFrames)
		{
			constexpr size_t BlockCols = std::min<size_t>(MaxBlockCols, NumCols - Col);

			ProcessBlock<BlockCols>(rows, columns + Col, output + (Col * NumRows), numFrames);

			if constexpr ((Col + BlockCols) < NumCols)
				ProcessBlocks<Col + BlockCols>(rows, columns, output, numFrames);
		}

	public:
		static void Accumulate(const T* rows, const T* columns, T* output, size_t numFrames)
		{
			// Rows are loaded at the padded width, so the last frames are done separately to not read past the end
			constexpr size_t TailFrames = (Width - 1) / NumRows;

			const size_t numFullFrames = (numFrames > TailFrames) ? (numFrames - TailFrames) : 0;

			for (size_t start = 0; start < numFullFrames; start += ChunkFrames)
				ProcessBlocks(rows + (start * NumRows), columns + (start * NumCols), output, std::min(ChunkFrames, numFullFrames - start));

			for (size_t frame = numFullFrames; frame < numFrames; frame++)
				for (size_t c = 0; c < NumCols; c++)
					for (size_t r = 0; r < NumRows; r++)
						output[(c * NumRows) + r] += rows[(frame * NumRows) + r] * columns[(frame * NumCols) + c];
		}
	};

	// Weight gradients, in the layout of the weights: [in channel][out channel]
	template <typename T, int InChannels, int OutChannels>
	inline void AccumulateWeightGradients(const T* dOutput, const T* input, T* dWeights, size_t numFrames)
	{
		// With a single output channel, vectorize over the input channels instead: the layout is the same
		if constexpr (OutChannels == 1)
			OuterProductSum<T, InChannels, 1>::Accumulate(input, dOutput, dWeights, numFrames);
		else
			OuterProductSum<T, OutChannels, InChannels>::Accumulate(dOutput, input, dWeights, numFrames);
	}
}
