// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <stdexcept>
#include <vector>

#include "GpuSpan.h"

namespace gpugrad
{
	// Device memory for activations and scratch buffers, with the interface of cpugrad's BatchBufferArenaT: buffers
	// that persist (allocated from the bottom) and a stack of scratch buffers (from the top). Every buffer holds all
	// windows of the batch. Offsets are in floats, in the context's storage buffer.
	class GpuArena
	{
	public:
		GpuArena(GpuTrainingContext* context, uint32_t start, size_t capacity, size_t numWindows) :
			context(context),
			bottom(start),
			top(AlignDown(start + (uint32_t)capacity)),	// scratch buffers count down from here
			numWindows(numWindows)
		{
		}

		template <int Channels>
		void GetBuffer(GpuSpan<Channels>& buf, size_t numCols)
		{
			if (buf.GetNumCols() != 0)
				return;

			const uint32_t windowStride = (uint32_t)(numCols * Channels);
			const uint32_t size = Align(windowStride * (uint32_t)numWindows);

			if ((bottom + size) > top)
				throw std::runtime_error("GPU arena is full");

			buf = GpuSpan<Channels>(context, bottom, numCols, windowStride);

			bottom += size;
		}

		template <int Channels>
		GpuSpan<Channels> GetScratchBuffer(size_t numCols)
		{
			const uint32_t windowStride = (uint32_t)(numCols * Channels);

			return GpuSpan<Channels>(context, AllocateScratch(windowStride * numWindows), numCols, windowStride);
		}

		template <int Channels>
		void FreeScratchBuffer(const GpuSpan<Channels>& buf)
		{
			FreeScratch(buf.GetOffset());
		}

		// Untyped memory that persists, like GetBuffer()'s
		uint32_t Allocate(size_t numFloats)
		{
			const uint32_t size = Align((uint32_t)numFloats);

			if ((bottom + size) > top)
				throw std::runtime_error("GPU arena is full");

			const uint32_t result = bottom;

			bottom += size;

			return result;
		}

		// Untyped scratch memory, freed in reverse order like scratch buffers
		uint32_t AllocateScratch(size_t numFloats)
		{
			const uint32_t size = Align((uint32_t)numFloats);

			if ((top - size) < bottom)
				throw std::runtime_error("GPU arena is full");

			top -= size;

			scratchSizes.push_back(size);

			return top;
		}

		void FreeScratch(uint32_t offset)
		{
			if (scratchSizes.empty() || (offset != top))
				throw std::runtime_error("Freed a GPU scratch buffer that was not top of the stack");

			top += scratchSizes.back();

			scratchSizes.pop_back();
		}

	private:
		// 64 bytes, so buffers start on a cache line
		static uint32_t Align(uint32_t numFloats)
		{
			return (numFloats + 15) & ~15u;
		}

		static uint32_t AlignDown(uint32_t offset)
		{
			return offset & ~15u;
		}

		GpuTrainingContext* context;
		uint32_t bottom;
		uint32_t top;
		size_t numWindows;
		std::vector<uint32_t> scratchSizes;
	};
}
