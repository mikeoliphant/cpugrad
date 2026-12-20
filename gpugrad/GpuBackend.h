// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// The GPU backend for models written once against a backend (see CpuBackend.h for the CPU's)

#include <type_traits>

#include "GpuActivation.h"
#include "GpuConv1D.h"
#include "GpuDense.h"

namespace gpugrad
{
	struct GpuBackend
	{
		template <int InChannels, int OutChannels>
		using Model = GpuModelT<InChannels, OutChannels>;

		using Context = GpuTrainingContext;

		template <int Channels>
		using Span = GpuSpan<Channels>;

		template <int Channels>
		using Buffer = GpuSpan<Channels>;

		template <int InChannels, int OutChannels, bool DoBias>
		using Dense = GpuDenseT<InChannels, OutChannels, DoBias>;

		template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation>
		using Conv1D = GpuConv1DT<InChannels, OutChannels, KernelSize, DoBias, Dilation>;

		// An undilated convolution (always direct here)
		template <int InChannels, int OutChannels, int KernelSize, bool DoBias>
		using AutoConv1D = GpuConv1DT<InChannels, OutChannels, KernelSize, DoBias, 1>;

		template <int Channels>
		using Activation = GpuActivationT<Channels>;

		// to = from
		template <int Channels>
		static void Copy(const Span<Channels>& from, const Span<Channels>& to)
		{
			RecordElementwise(ElementwiseOp::Copy, from, to);
		}

		// to += from
		template <int Channels>
		static void AddTo(const Span<Channels>& from, const Span<Channels>& to)
		{
			RecordElementwise(ElementwiseOp::Add, from, to);
		}

		// span *= scale
		template <int Channels>
		static void Scale(const Span<Channels>& span, float scale)
		{
			RecordElementwise(ElementwiseOp::Scale, span, span, scale);
		}

		// Combined operations (see CpuBackend.h), one kernel each

		template <int Channels>
		static void CopyZeroFront(const Span<Channels>& from, std::type_identity_t<const Span<Channels>&> to)
		{
			RecordCopyZeroFront(from, to);
		}

		template <int InChannels, int OutChannels, bool DoBias>
		static void DenseForwardAdd(Dense<InChannels, OutChannels, DoBias>& dense, std::type_identity_t<const Span<InChannels>&> input, std::type_identity_t<const Span<OutChannels>&> output,
			std::type_identity_t<const Span<OutChannels>&> addend)
		{
			dense.ForwardAdd(input, output, addend);
		}

		template <int InChannels, int OutChannels, bool DoBias>
		static void DenseBackwardAdd(Dense<InChannels, OutChannels, DoBias>& dense, std::type_identity_t<const Span<InChannels>&> input, std::type_identity_t<const Span<OutChannels>&> dOutput,
			std::type_identity_t<const Span<InChannels>&> dInput, std::type_identity_t<const Span<InChannels>&> dAddend)
		{
			dense.BackwardAdd(input, dOutput, dInput, dAddend);
		}

		template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation>
		static void Conv1DBackwardAdd(Conv1D<InChannels, OutChannels, KernelSize, DoBias, Dilation>& conv, std::type_identity_t<const Span<InChannels>&> input,
			std::type_identity_t<const Span<OutChannels>&> dOutput, std::type_identity_t<const Span<InChannels>&> dInput, std::type_identity_t<const Span<InChannels>&> dAddend)
		{
			conv.BackwardAdd(input, dOutput, dInput, dAddend);
		}

		template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation, int MixChannels, bool MixBias>
		static void Conv1DForwardMixIn(Conv1D<InChannels, OutChannels, KernelSize, DoBias, Dilation>& conv, std::type_identity_t<const Span<InChannels>&> input,
			Dense<MixChannels, OutChannels, MixBias>& mixIn, std::type_identity_t<const Span<MixChannels>&> mixInput, std::type_identity_t<const Span<OutChannels>&> output)
		{
			conv.ForwardMixIn(input, mixIn, mixInput, output);
		}

		// One kernel if the activation is one the convolution kernel can apply (LeakyReLU), else Conv1DForwardMixIn()
		// then ActivationForwardAddTail() (see CpuBackend.h)
		template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation, int MixChannels, bool MixBias>
		static void Conv1DForwardMixInActivation(Conv1D<InChannels, OutChannels, KernelSize, DoBias, Dilation>& conv, std::type_identity_t<const Span<InChannels>&> input,
			Dense<MixChannels, OutChannels, MixBias>& mixIn, std::type_identity_t<const Span<MixChannels>&> mixInput, Activation<OutChannels>& activation,
			std::type_identity_t<const Span<OutChannels>&> output, std::type_identity_t<const Span<OutChannels>&> tailTo)
		{
			assert(activation.CanBackwardFromOutput());

			const ConvActivation fused = FusedConvActivation(activation.GetType());

			if (fused != ConvActivation::None)
			{
				conv.ForwardMixInActivation(input, mixIn, mixInput, fused, output, tailTo);

				return;
			}

			conv.ForwardMixIn(input, mixIn, mixInput, output);

			activation.ForwardAddTail(output, output, tailTo);
		}

		// One kernel (plus the weight gradient's) if the activation is one the Dense's input-gradient kernel can apply
		// (LeakyReLU), else DenseBackwardAdd() then the activation's BackwardFromOutput() (see CpuBackend.h)
		template <int InChannels, int OutChannels, bool DoBias>
		static void DenseBackwardAddActivation(Dense<InChannels, OutChannels, DoBias>& dense, std::type_identity_t<const Span<InChannels>&> input,
			std::type_identity_t<const Span<OutChannels>&> dOutput, std::type_identity_t<const Span<InChannels>&> dInput, std::type_identity_t<const Span<InChannels>&> dAddend,
			Activation<InChannels>& activation, std::type_identity_t<const Span<InChannels>&> activationOutput)
		{
			assert(activation.CanBackwardFromOutput());

			const ConvActivation fused = FusedConvActivation(activation.GetType());

			if (fused != ConvActivation::None)
			{
				dense.BackwardAddActivation(input, dOutput, dInput, dAddend, fused, activationOutput);

				return;
			}

			dense.BackwardAdd(input, dOutput, dInput, dAddend);

			activation.BackwardFromOutput(activationOutput, dInput, dInput);
		}

		template <int Channels>
		static void ActivationForwardAddTail(Activation<Channels>& activation, std::type_identity_t<const Span<Channels>&> input, std::type_identity_t<const Span<Channels>&> output,
			std::type_identity_t<const Span<Channels>&> tailTo)
		{
			activation.ForwardAddTail(input, output, tailTo);
		}
	};
}
