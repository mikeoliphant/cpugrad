// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include "Activation.h"	// cpugrad's, for ActivationType
#include "GpuModel.h"

namespace gpugrad
{
	// cpugrad's ActivationT on the GPU: an activation chosen at run time. In place is fine.
	template <int Channels>
	class GpuActivationT : public GpuModelT<Channels, Channels>
	{
	public:
		explicit GpuActivationT(cpugrad::ActivationType type) :
			type(type)
		{
		}

		cpugrad::ActivationType GetType() const
		{
			return type;
		}

		// Whether BackwardFromOutput() can be used, so the pre-activation values don't have to be kept
		bool CanBackwardFromOutput() const
		{
			return type == cpugrad::ActivationType::LeakyReLU;
		}

		void Forward(const GpuSpan<Channels>& input, const GpuSpan<Channels>& output) override
		{
			Record(Mode::Forward, input, input, output);
		}

		// Forward(), then the last tailTo.GetNumCols() columns of the output added to tailTo, in one kernel
		void ForwardAddTail(const GpuSpan<Channels>& input, const GpuSpan<Channels>& output, const GpuSpan<Channels>& tailTo)
		{
			assert(tailTo.GetNumCols() <= output.GetNumCols());

			Record(Mode::Forward, input, input, output, tailTo);
		}

		void Backward(const GpuSpan<Channels>& input, const GpuSpan<Channels>& dOutput, const GpuSpan<Channels>& dInput) override
		{
			Record(Mode::Backward, input, dOutput, dInput);
		}

		// Only if CanBackwardFromOutput()
		void BackwardFromOutput(const GpuSpan<Channels>& output, const GpuSpan<Channels>& dOutput, const GpuSpan<Channels>& dInput)
		{
			assert(CanBackwardFromOutput());

			Record(Mode::BackwardFromOutput, output, dOutput, dInput);
		}

	private:
		enum class Mode : uint32_t
		{
			Forward = 0,
			Backward = 1,
			BackwardFromOutput = 2
		};

		// activation.comp: c = f(a), or c = b * f'(a); then (if it has columns) c's last tailTo.GetNumCols() columns added to tailTo
		void Record(Mode mode, const GpuSpan<Channels>& a, const GpuSpan<Channels>& b, const GpuSpan<Channels>& c,
			const GpuSpan<Channels>& tailTo = GpuSpan<Channels>())
		{
			assert((a.GetNumCols() == b.GetNumCols()) && (a.GetNumCols() == c.GetNumCols()));

			struct
			{
				uint32_t aOffset, aStride, bOffset, bStride, cOffset, cStride, numCols, tailOffset, tailStride, tailCols;
			} push = { a.GetOffset(), a.GetWindowStride(), b.GetOffset(), b.GetWindowStride(), c.GetOffset(), c.GetWindowStride(), (uint32_t)c.GetNumCols(),
				tailTo.GetOffset(), tailTo.GetWindowStride(), (uint32_t)tailTo.GetNumCols() };

			const bool addTail = (tailTo.GetNumCols() > 0);

			// vec4 access where the channels and every offset involved allow it (b is only read backward)
			const bool vec = ((Channels % 4) == 0) && Vec4Aligned({ a.GetOffset(), a.GetWindowStride(), c.GetOffset(), c.GetWindowStride() }) &&
				((mode == Mode::Forward) || Vec4Aligned({ b.GetOffset(), b.GetWindowStride() })) && (!addTail || Vec4Aligned({ tailTo.GetOffset(), tailTo.GetWindowStride() }));

			GpuTrainingContext* context = c.GetContext();

			context->DispatchWrites({ context->RangeOf(c), context->RangeOf(tailTo) }, "activation", { Channels, (uint32_t)type, (uint32_t)mode, addTail, vec }, push, NumGroups(c.GetNumCols()),
				(uint32_t)context->GetNumWindows());
		}

		cpugrad::ActivationType type;
	};
}
