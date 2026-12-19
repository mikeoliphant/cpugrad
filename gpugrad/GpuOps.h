// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Span operations that aren't modules: zero, copy, add, scale

#include "GpuContext.h"

namespace gpugrad
{
	enum class ElementwiseOp : uint32_t
	{
		Zero = 0,
		Copy = 1,
		Add = 2,
		Scale = 3,
		CopyZeroFront = 4
	};

	template <int Channels>
	void RecordElementwise(ElementwiseOp op, const GpuSpan<Channels>& from, const GpuSpan<Channels>& to, float scale, uint32_t front);

	template <int Channels>
	void RecordElementwise(ElementwiseOp op, const GpuSpan<Channels>& from, const GpuSpan<Channels>& to, float scale = 1.0f)
	{
		assert(from.GetNumCols() == to.GetNumCols());

		if (to.GetNumCols() == 0)
			return;

		RecordElementwise(op, from, to, scale, 0);
	}

	// to = from in its last from.GetNumCols() columns, zero before them
	template <int Channels>
	void RecordCopyZeroFront(const GpuSpan<Channels>& from, const GpuSpan<Channels>& to)
	{
		assert(from.GetNumCols() <= to.GetNumCols());

		if (to.GetNumCols() == 0)
			return;

		RecordElementwise(ElementwiseOp::CopyZeroFront, from, to, 1.0f, (uint32_t)(to.GetNumCols() - from.GetNumCols()));
	}

	// front: CopyZeroFront's zeroed columns
	template <int Channels>
	void RecordElementwise(ElementwiseOp op, const GpuSpan<Channels>& from, const GpuSpan<Channels>& to, float scale, uint32_t front)
	{
		struct
		{
			uint32_t srcOffset, srcStride, dstOffset, dstStride, numCols;
			float scale;
			uint32_t front;
		} push = { from.GetOffset(), from.GetWindowStride(), to.GetOffset(), to.GetWindowStride(), (uint32_t)to.GetNumCols(), scale, front };

		GpuTrainingContext* context = to.GetContext();

		context->DispatchWrites({ context->RangeOf(to) }, "elementwise", { Channels, (uint32_t)op }, push, NumGroups(to.GetNumCols()), (uint32_t)context->GetNumWindows());
	}

	template <int Channels>
	void GpuSpan<Channels>::SetZero() const
	{
		RecordElementwise(ElementwiseOp::Zero, *this, *this);
	}
}
