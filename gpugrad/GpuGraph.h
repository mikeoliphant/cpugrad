// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Graphs on the GPU, with gpugrad's modules and kernels. Running a plan records its kernels.

#include "GpuBackend.h"
#include "GraphOps.h"

namespace cpugrad
{
	template <>
	struct GraphTraits<gpugrad::GpuBackend>
	{
		using Backend = gpugrad::GpuBackend;
		using Scalar = float;
		using MixIn = gpugrad::ConvMixIn;

		// Every window's, Stride floats apart
		struct Memory
		{
			gpugrad::GpuTrainingContext* Context = nullptr;
			uint32_t Offset = 0;
			uint32_t Stride = 0;
		};

		static constexpr bool HasFusedKernels = true;

		static Memory Allocate(gpugrad::GpuTrainingContext& context, size_t size)
		{
			return { &context, context.GetBufferArena().Allocate(size * context.GetNumWindows()), (uint32_t)size };
		}

		// The same memory for something smaller
		static Memory Resize(const Memory& memory, size_t size)
		{
			return { memory.Context, memory.Offset, (uint32_t)size };
		}

		template <int Channels>
		static Memory GetMemory(const gpugrad::GpuSpan<Channels>& span)
		{
			return { span.GetContext(), span.GetOffset(), span.GetWindowStride() };
		}

		template <int Channels>
		static gpugrad::GpuSpan<Channels> MakeBuffer(const Memory& memory, size_t startCol, size_t numCols)
		{
			return gpugrad::GpuSpan<Channels>(memory.Context, memory.Offset + (uint32_t)(startCol * Channels), numCols, memory.Stride);
		}
	};

	inline gpugrad::ConvActivation ToConvActivation(const GraphOpT<gpugrad::GpuBackend>* op)
	{
		return ((op != nullptr) && (op->GetActivation() == GraphActivation::LeakyReLU)) ? gpugrad::ConvActivation::LeakyReLU : gpugrad::ConvActivation::None;
	}

	// Runs gpugrad's convolution kernels, which can do everything in a GraphFusionT. (A Dense is a convolution with one
	// tap.)
	template <typename ModuleType, int In, int Out, int KernelSize, bool DoBias, int Dilation>
	class GraphGpuKernelsT
	{
		using Ref = GraphRefT<gpugrad::GpuBackend>;
		using Fusion = GraphFusionT<gpugrad::GpuBackend>;

		static constexpr bool IsDense = (KernelSize == 1);

		public:
			using Backend = gpugrad::GpuBackend;

			static constexpr int InChannels = In;
			static constexpr int OutChannels = Out;
			static constexpr bool CanSkipInputGradient = true;

			static void Forward(ModuleType& module, const Ref& input, const Ref& output, const Fusion& fusion)
			{
				const bool accumulate = !IsDense && !fusion.SetsOutput;

				gpugrad::GpuSpan<Out> addend;
				gpugrad::GpuSpan<Out> tailTo;
				gpugrad::ConvMixIn mixIn;

				if (fusion.Addend)
					addend = fusion.Addend.template Get<Out>();

				if (fusion.AddTailTo)
					tailTo = fusion.AddTailTo.template Get<Out>();

				if (fusion.MixIn != nullptr)
					mixIn = fusion.MixIn->GetMixIn();

				gpugrad::RecordConvForward<In, Out>(input.template Get<In>(), output.template Get<Out>(), module.GetParameters(), KernelSize, IsDense ? 0 : Dilation, DoBias, accumulate,
					addend, mixIn, ToConvActivation(fusion.Activation), tailTo);
			}

			// The order of the two kernels is the modules'
			static void Backward(ModuleType& module, const Ref& input, const Ref& dOutput, const Ref& dInput, const Fusion& fusion)
			{
				if (!IsDense || !dInput)
					RecordWeightGradient(module, input, dOutput);

				if (!dInput)
					return;

				gpugrad::GpuSpan<In> addend;
				gpugrad::GpuSpan<In> activationOutput;

				if (fusion.Addend)
					addend = fusion.Addend.template Get<In>();

				if (fusion.Activation != nullptr)
					activationOutput = fusion.Activation->Output->GetData().template Get<In>();

				gpugrad::RecordConvInputGradient<In, Out>(dOutput.template Get<Out>(), dInput.template Get<In>(), module.GetParameters(), KernelSize, IsDense ? 0 : Dilation,
					!IsDense && !fusion.SetsOutput, addend, ToConvActivation(fusion.Activation), activationOutput);

				if (IsDense)
					RecordWeightGradient(module, input, dOutput);
			}

			static gpugrad::ConvMixIn GetMixIn(ModuleType& module, const Ref& input)
			{
				const auto span = input.template Get<In>();

				return { (uint32_t)In, span.GetOffset(), span.GetWindowStride(), module.GetParameters().offset, DoBias };
			}

		private:
			static void RecordWeightGradient(ModuleType& module, const Ref& input, const Ref& dOutput)
			{
				gpugrad::RecordConvWeightGradient<In, Out>(input.template Get<In>(), dOutput.template Get<Out>(), module.GetParameterGradients(), KernelSize, IsDense ? 0 : Dilation, DoBias);
			}
	};

	template <int In, int Out, bool DoBias>
	class GraphKernelsT<gpugrad::GpuDenseT<In, Out, DoBias>> : public GraphGpuKernelsT<gpugrad::GpuDenseT<In, Out, DoBias>, In, Out, 1, DoBias, 0>
	{
		public:
			static constexpr const char* Name = "dense";
			static constexpr GraphWrite Write = GraphWrite::Set;
			static constexpr bool CanMixIn = true;
	};

	template <int In, int Out, int KernelSize, bool DoBias, int Dilation>
	class GraphKernelsT<gpugrad::GpuConv1DT<In, Out, KernelSize, DoBias, Dilation>> :
		public GraphGpuKernelsT<gpugrad::GpuConv1DT<In, Out, KernelSize, DoBias, Dilation>, In, Out, KernelSize, DoBias, Dilation>
	{
		static_assert(KernelSize > 1, "Use a Dense for a convolution with one tap");

		public:
			static constexpr const char* Name = "conv";
			static constexpr GraphWrite Write = GraphWrite::Add;
			static constexpr bool CanMixIn = false;
	};

	template <int Channels>
	struct GraphActivationModuleT<gpugrad::GpuActivationT<Channels>>
	{
		using Backend = gpugrad::GpuBackend;

		static constexpr bool IsActivation = true;
		static constexpr int NumChannels = Channels;
	};
}
