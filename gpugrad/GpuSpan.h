// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace gpugrad
{
	class GpuTrainingContext;

	// A range of arena words, [begin, end). An empty range overlaps nothing.
	struct GpuRange
	{
		uint32_t begin = 0;
		uint32_t end = 0;

		bool Overlaps(const GpuRange& other) const
		{
			return (begin < other.end) && (other.begin < end);
		}
	};

	// A range of columns of a GPU buffer, covering every window of the batch. Element (window, col, channel) is at
	// offset + window * windowStride + col * Channels + channel in the context's arena: cpugrad's ChannelBuffer layout,
	// one window after another. Like ChannelRowSpan, but it only describes memory; it doesn't own any.
	template <int Channels>
	class GpuSpan
	{
	public:
		GpuSpan()
		{
		}

		GpuSpan(GpuTrainingContext* context, uint32_t offset, size_t numCols, uint32_t windowStride) :
			context(context),
			offset(offset),
			numCols(numCols),
			windowStride(windowStride)
		{
		}

		GpuSpan Slice(size_t startCol, size_t sliceCols) const
		{
			assert((startCol + sliceCols) <= numCols);

			return GpuSpan(context, offset + (uint32_t)(startCol * Channels), sliceCols, windowStride);
		}

		GpuSpan Slice(size_t sliceCols) const
		{
			return Slice(0, sliceCols);
		}

		size_t GetNumCols() const
		{
			return numCols;
		}

		uint32_t GetOffset() const
		{
			return offset;
		}

		uint32_t GetWindowStride() const
		{
			return windowStride;
		}

		GpuTrainingContext* GetContext() const
		{
			return context;
		}

		// Records zeroing the span (defined in GpuOps.h)
		void SetZero() const;

	private:
		GpuTrainingContext* context = nullptr;
		uint32_t offset = 0;
		size_t numCols = 0;
		uint32_t windowStride = 0;
	};
}
