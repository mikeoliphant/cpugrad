// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// The CPU backend, for models written once against a backend: cpugrad's own modules and spans. A model takes the
// backend as a template parameter and uses its types, plus the few span operations below, so the same code builds
// for the CPU or (with gpugrad's GpuBackend) the GPU.

#include <type_traits>

#include "Activation.h"
#include "BackpropModel.h"
#include "Conv1D.h"
#include "Dense.h"
#include "FftConv1D.h"

namespace cpugrad
{
	template <typename T>
	struct CpuBackendT
	{
		template <int InChannels, int OutChannels>
		using Model = BackpropModelT<T, InChannels, OutChannels>;

		using Context = TrainingContextT<T>;

		template <int Channels>
		using Span = ChannelRowSpan<T, Channels>;

		template <int Channels>
		using Buffer = ChannelBufferDynamic<T, Channels>;

		template <int InChannels, int OutChannels, bool DoBias>
		using Dense = DenseBackpropT<T, InChannels, OutChannels, DoBias>;

		template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation>
		using Conv1D = Conv1DBackpropT<T, InChannels, OutChannels, KernelSize, DoBias, Dilation>;

		// An undilated convolution, by FFT if the kernel is long
		template <int InChannels, int OutChannels, int KernelSize, bool DoBias>
		using AutoConv1D = AutoConv1DBackpropT<T, InChannels, OutChannels, KernelSize, DoBias>;

		template <int Channels>
		using Activation = ActivationT<T, Channels>;

		// to = from
		template <int Channels>
		static void Copy(const Span<Channels>& from, const Span<Channels>& to)
		{
			to.GetEigenMap().noalias() = from.GetEigenMapConst();
		}

		// to += from
		template <int Channels>
		static void AddTo(const Span<Channels>& from, const Span<Channels>& to)
		{
			to.GetEigenMap().noalias() += from.GetEigenMapConst();
		}

		// span *= scale
		template <int Channels>
		static void Scale(const Span<Channels>& span, T scale)
		{
			span.GetEigenMap() *= scale;
		}

		// Combined operations, one GPU kernel each. Here they are the separate steps, so results are the same as
		// calling those.

		// to = from in its last from.GetNumCols() columns, zero before them
		template <int Channels>
		static void CopyZeroFront(const Span<Channels>& from, std::type_identity_t<const Span<Channels>&> to)
		{
			const size_t front = to.GetNumCols() - from.GetNumCols();

			Copy(from, to.Slice(front, from.GetNumCols()));

			to.Slice(0, front).SetZero();
		}

		// output = dense(input), then addend added to the last addend.GetNumCols() columns of output
		template <int InChannels, int OutChannels, bool DoBias>
		static void DenseForwardAdd(Dense<InChannels, OutChannels, DoBias>& dense, std::type_identity_t<const Span<InChannels>&> input, std::type_identity_t<const Span<OutChannels>&> output,
			std::type_identity_t<const Span<OutChannels>&> addend)
		{
			dense.Forward(input, output);

			AddTo(addend, output.Slice(output.GetNumCols() - addend.GetNumCols(), addend.GetNumCols()));
		}

		// dense.Backward(), then dAddend added to the last dAddend.GetNumCols() columns of dInput
		template <int InChannels, int OutChannels, bool DoBias>
		static void DenseBackwardAdd(Dense<InChannels, OutChannels, DoBias>& dense, std::type_identity_t<const Span<InChannels>&> input, std::type_identity_t<const Span<OutChannels>&> dOutput,
			std::type_identity_t<const Span<InChannels>&> dInput, std::type_identity_t<const Span<InChannels>&> dAddend)
		{
			dense.Backward(input, dOutput, dInput);

			AddTo(dAddend, dInput.Slice(dInput.GetNumCols() - dAddend.GetNumCols(), dAddend.GetNumCols()));
		}

		// dInput = the convolution's input gradient, plus dAddend in its last dAddend.GetNumCols() columns. Unlike
		// conv.Backward(), dInput is set, not added to.
		template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation>
		static void Conv1DBackwardAdd(Conv1D<InChannels, OutChannels, KernelSize, DoBias, Dilation>& conv, std::type_identity_t<const Span<InChannels>&> input,
			std::type_identity_t<const Span<OutChannels>&> dOutput, std::type_identity_t<const Span<InChannels>&> dInput, std::type_identity_t<const Span<InChannels>&> dAddend)
		{
			CopyZeroFront(dAddend, dInput);

			conv.Backward(input, dOutput, dInput);
		}

		// output = conv(input) + mixIn(mixInput): a Dense of a second input (such as WaveNet's condition) mixed into a
		// convolution's output, with mixInput's columns lined up with the output's. Optional: it is exactly
		// mixIn.Forward(mixInput, output) then conv.Forward(input, output), which a model can call instead. The GPU does
		// both in the convolution's kernel, saving a kernel and a pass over the output. The backward pass is the two
		// modules' own (mixIn's weight gradient, the convolution's backward), as without it.
		template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation, int MixChannels, bool MixBias>
		static void Conv1DForwardMixIn(Conv1D<InChannels, OutChannels, KernelSize, DoBias, Dilation>& conv, std::type_identity_t<const Span<InChannels>&> input,
			Dense<MixChannels, OutChannels, MixBias>& mixIn, std::type_identity_t<const Span<MixChannels>&> mixInput, std::type_identity_t<const Span<OutChannels>&> output)
		{
			mixIn.Forward(mixInput, output);

			conv.Forward(input, output);
		}

		// output = activation(conv(input) + mixIn(mixInput)), then output's last tailTo.GetNumCols() columns added to
		// tailTo: a WaveNet layer's convolution, condition and activation (whose output also goes to the head). Optional:
		// it is exactly Conv1DForwardMixIn() then ActivationForwardAddTail() in place, which a model can call instead.
		// Only for an activation that can do its backward from its output (activation.CanBackwardFromOutput()), since
		// the pre-activation values aren't kept. The GPU does it all in the convolution's kernel for LeakyReLU, saving
		// the activation's kernel and a pass over the output; for other activations it does the separate steps.
		template <int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation, int MixChannels, bool MixBias>
		static void Conv1DForwardMixInActivation(Conv1D<InChannels, OutChannels, KernelSize, DoBias, Dilation>& conv, std::type_identity_t<const Span<InChannels>&> input,
			Dense<MixChannels, OutChannels, MixBias>& mixIn, std::type_identity_t<const Span<MixChannels>&> mixInput, Activation<OutChannels>& activation,
			std::type_identity_t<const Span<OutChannels>&> output, std::type_identity_t<const Span<OutChannels>&> tailTo)
		{
			assert(activation.CanBackwardFromOutput());

			Conv1DForwardMixIn(conv, input, mixIn, mixInput, output);

			ActivationForwardAddTail(activation, output, output, tailTo);
		}

		// dInput = the slope of the activation whose output is activationOutput, times (the Dense's input gradient plus
		// dAddend in dInput's last dAddend.GetNumCols() columns): the backward of an activation followed by a Dense (such
		// as a WaveNet layer's 1x1). Optional: it is exactly DenseBackwardAdd() then activation.BackwardFromOutput() in
		// place, which a model can call instead. Only if activation.CanBackwardFromOutput(). The GPU does the slope in
		// the Dense's input-gradient kernel for LeakyReLU, saving the activation's kernel and a pass over dInput; for
		// other activations it does the separate steps.
		template <int InChannels, int OutChannels, bool DoBias>
		static void DenseBackwardAddActivation(Dense<InChannels, OutChannels, DoBias>& dense, std::type_identity_t<const Span<InChannels>&> input,
			std::type_identity_t<const Span<OutChannels>&> dOutput, std::type_identity_t<const Span<InChannels>&> dInput, std::type_identity_t<const Span<InChannels>&> dAddend,
			Activation<InChannels>& activation, std::type_identity_t<const Span<InChannels>&> activationOutput)
		{
			assert(activation.CanBackwardFromOutput());

			DenseBackwardAdd(dense, input, dOutput, dInput, dAddend);

			activation.BackwardFromOutput(activationOutput, dInput, dInput);
		}

		// output = activation(input), then the last tailTo.GetNumCols() columns of output added to tailTo
		template <int Channels>
		static void ActivationForwardAddTail(Activation<Channels>& activation, std::type_identity_t<const Span<Channels>&> input, std::type_identity_t<const Span<Channels>&> output,
			std::type_identity_t<const Span<Channels>&> tailTo)
		{
			activation.Forward(input, output);

			AddTo(output.Slice(output.GetNumCols() - tailTo.GetNumCols(), tailTo.GetNumCols()), tailTo);
		}
	};
}
