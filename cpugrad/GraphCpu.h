// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Graphs on the CPU, with cpugrad's modules. It has no fused kernels yet: the graph finds the same fusions as on the GPU,
// but runs each one as the separate steps it's made of.

#include "CpuBackend.h"
#include "GraphOps.h"

namespace cpugrad
{
	template <typename T>
	struct GraphTraits<CpuBackendT<T>>
	{
		using Backend = CpuBackendT<T>;
		using Scalar = T;
		using Memory = T*;

		struct MixIn
		{
		};

		static constexpr bool HasFusedKernels = false;

		static Memory Allocate(TrainingContextT<T>& context, size_t size)
		{
			ChannelBufferDynamic<T, 1> buffer;

			context.GetBufferArena().template GetBuffer<1>(buffer, size);

			return buffer.GetData();
		}

		// The same memory for something smaller
		static Memory Resize(Memory memory, size_t size)
		{
			(void)size;

			return memory;
		}

		template <int Channels>
		static Memory GetMemory(const ChannelRowSpan<T, Channels>& span)
		{
			return span.GetData();
		}

		template <int Channels>
		static ChannelBufferDynamic<T, Channels> MakeBuffer(Memory memory, size_t startCol, size_t numCols)
		{
			return ChannelBufferDynamic<T, Channels>(memory + (startCol * Channels), numCols);
		}
	};

	// Runs a cpugrad module with weights
	template <typename T, typename ModuleType, int In, int Out>
	class GraphCpuKernelsT
	{
		using Ref = GraphRefT<CpuBackendT<T>>;
		using Fusion = GraphFusionT<CpuBackendT<T>>;

		public:
			using Backend = CpuBackendT<T>;

			static constexpr int InChannels = In;
			static constexpr int OutChannels = Out;

			static void Forward(ModuleType& module, const Ref& input, const Ref& output, const Fusion& fusion)
			{
				(void)fusion;

				auto inputBuffer = input.template Get<In>();
				auto outputBuffer = output.template Get<Out>();

				module.Forward(inputBuffer, outputBuffer);
			}

			static void Backward(ModuleType& module, const Ref& input, const Ref& dOutput, const Ref& dInput, const Fusion& fusion)
			{
				(void)fusion;

				auto inputBuffer = input.template Get<In>();
				auto dOutputBuffer = dOutput.template Get<Out>();

				if (!dInput)
				{
					module.BackwardNoDInput(inputBuffer, dOutputBuffer);

					return;
				}

				auto dInputBuffer = dInput.template Get<In>();

				module.Backward(inputBuffer, dOutputBuffer, dInputBuffer);
			}

			static typename GraphTraits<Backend>::MixIn GetMixIn(ModuleType& module, const Ref& input)
			{
				(void)module;
				(void)input;

				return {};
			}
	};

	template <typename T, int In, int Out, bool DoBias>
	class GraphKernelsT<DenseBackpropT<T, In, Out, DoBias>> : public GraphCpuKernelsT<T, DenseBackpropT<T, In, Out, DoBias>, In, Out>
	{
		public:
			static constexpr const char* Name = "dense";
			static constexpr GraphWrite Write = GraphWrite::Set;
			static constexpr bool CanSkipInputGradient = true;
			static constexpr bool CanMixIn = true;
	};

	template <typename T, int In, int Out, int KernelSize, bool DoBias, int Dilation>
	class GraphKernelsT<Conv1DBackpropT<T, In, Out, KernelSize, DoBias, Dilation>> : public GraphCpuKernelsT<T, Conv1DBackpropT<T, In, Out, KernelSize, DoBias, Dilation>, In, Out>
	{
		public:
			static constexpr const char* Name = "conv";
			static constexpr GraphWrite Write = GraphWrite::Add;
			static constexpr bool CanSkipInputGradient = false;		// it doesn't implement BackwardNoDInput(), which would do nothing
			static constexpr bool CanMixIn = false;
	};

	template <typename T, int In, int Out, int KernelSize, bool DoBias, typename FftT>
	class GraphKernelsT<FftConv1DBackpropT<T, In, Out, KernelSize, DoBias, FftT>> : public GraphCpuKernelsT<T, FftConv1DBackpropT<T, In, Out, KernelSize, DoBias, FftT>, In, Out>
	{
		public:
			static constexpr const char* Name = "FFT conv";
			static constexpr GraphWrite Write = GraphWrite::Add;
			static constexpr bool CanSkipInputGradient = true;
			static constexpr bool CanMixIn = false;
	};

	template <typename T, int Channels>
	struct GraphActivationModuleT<ActivationT<T, Channels>>
	{
		using Backend = CpuBackendT<T>;

		static constexpr bool IsActivation = true;
		static constexpr int NumChannels = Channels;
	};
}
