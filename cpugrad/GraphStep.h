// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// The pieces a plan is made of: memory, references to columns of it, and steps. Steps are data rather than code, so
// that the fusion pass (GraphFusion.h) can see what they do and combine them.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cpugrad
{
	// What the graph needs from a backend, besides its modules and spans. Specialized in GraphCpu.h and gpugrad's GpuGraph.h.
	template <typename Backend>
	struct GraphTraits;

	template <typename Backend>
	class GraphNodeT;

	template <typename Backend>
	class GraphOpT;

	// Memory for a value or its gradient, possibly shared by several
	template <typename Backend>
	struct GraphStorageT
	{
		size_t Size = 0;				// in numbers (on the GPU, per window)
		typename GraphTraits<Backend>::Memory Memory{};	// set by the plan
		bool External = false;			// the caller's: the model's input, output and output gradient

		// The steps that use it
		size_t FirstStep = SIZE_MAX;
		size_t LastStep = 0;
	};

	// A range of columns of a value or gradient
	template <typename Backend>
	struct GraphRefT
	{
		GraphStorageT<Backend>* Storage = nullptr;
		const GraphNodeT<Backend>* Node = nullptr;	// what's stored there, for its number of channels
		size_t StartCol = 0;
		size_t NumCols = 0;

		explicit operator bool() const
		{
			return Storage != nullptr;
		}

		// Whether these are the last columns of the other range
		bool IsEndOf(const GraphRefT& other) const
		{
			return (Storage == other.Storage) && ((StartCol + NumCols) == (other.StartCol + other.NumCols)) && (StartCol >= other.StartCol);
		}

		bool operator==(const GraphRefT& other) const
		{
			return (Storage == other.Storage) && (StartCol == other.StartCol) && (NumCols == other.NumCols);
		}

		// As a backend buffer, to give to modules
		template <int Channels>
		auto Get() const
		{
			return GraphTraits<Backend>::template MakeBuffer<Channels>(Storage->Memory, StartCol, NumCols);
		}
	};

	// An elementwise function that a kernel can apply to its output
	enum class GraphActivation
	{
		None,
		LeakyReLU
	};

	// What a kernel does besides its own operation, in this order. Its "output" is what it writes: for a backward
	// kernel, the gradient of its input.
	template <typename Backend>
	struct GraphFusionT
	{
		bool SetsOutput = false;					// for an operation that normally adds to its output
		GraphOpT<Backend>* MixIn = nullptr;			// adds this operation's output
		GraphRefT<Backend> Addend;					// adds this to the output's last columns
		GraphOpT<Backend>* Activation = nullptr;	// applies this (backward: multiplies by its slope)
		GraphRefT<Backend> AddTailTo;				// adds the output's last columns to this
	};

	template <typename Backend>
	struct GraphStepT
	{
		using Ref = GraphRefT<Backend>;
		using Storage = GraphStorageT<Backend>;

		enum class Kind
		{
			Zero,		// To = 0
			Copy,		// To = From
			Add,		// To += From
			Forward,	// of Op
			Backward	// of Op
		};

		static constexpr size_t MaxInputs = 4;

		// Memory a step uses
		struct Use
		{
			Storage* Memory;
			bool Written;
		};

		Kind Type;
		std::string Name;
		Ref From;
		Ref To;
		GraphOpT<Backend>* Op = nullptr;
		std::array<Ref, MaxInputs> InputGradients;	// where Backward writes each input's (empty: it isn't needed)

		// For a fused step: the kernel's extra work, and the steps it was made from, in order
		GraphFusionT<Backend> Fusion;
		std::vector<GraphStepT> Parts;

		bool RunsOp() const
		{
			return (Type == Kind::Forward) || (Type == Kind::Backward);
		}

		// Whether it's a backward step that only adds to weight gradients
		bool IsWeightsOnly() const
		{
			if (Type != Kind::Backward)
				return false;

			for (const Ref& gradient : InputGradients)
			{
				if (gradient)
					return false;
			}

			return true;
		}

		// What a kernel writes, if that's a single range
		Ref GetOutput() const
		{
			if (Type == Kind::Forward)
				return Op->Output->GetData();

			if ((Type == Kind::Backward) && (Op->Inputs.size() == 1))
				return InputGradients[0];

			return Ref();
		}

		std::vector<Use> GetUses() const
		{
			std::vector<Use> uses;

			for (const GraphStepT& part : Parts)
			{
				for (const Use& use : part.GetUses())
					uses.push_back(use);
			}

			if (!Parts.empty())
				return uses;

			if (From)
				uses.push_back({ From.Storage, false });

			if (To)
				uses.push_back({ To.Storage, true });

			if (Type == Kind::Forward)
			{
				for (auto* input : Op->Inputs)
					uses.push_back({ input->Data, false });

				uses.push_back({ Op->Output->Data, true });
			}

			if (Type == Kind::Backward)
			{
				uses.push_back({ Op->Output->Gradient, false });

				if (Op->BackwardReadsOutput())
					uses.push_back({ Op->Output->Data, false });

				for (size_t i = 0; i < Op->Inputs.size(); i++)
				{
					if (Op->BackwardReadsInput())
						uses.push_back({ Op->Inputs[i]->Data, false });

					if (InputGradients[i])
						uses.push_back({ InputGradients[i].Storage, true });
				}
			}

			return uses;
		}

		void Run() const
		{
			// Without fused kernels, a fused step is the steps it was made from
			if constexpr (!GraphTraits<Backend>::HasFusedKernels)
			{
				if (!Parts.empty())
				{
					for (const GraphStepT& part : Parts)
						part.Run();

					return;
				}
			}

			switch (Type)
			{
				case Kind::Zero:
					To.Node->SetZero(To);
					break;
				case Kind::Copy:
					To.Node->Copy(From, To);
					break;
				case Kind::Add:
					To.Node->Add(From, To);
					break;
				case Kind::Forward:
					Op->Forward(Fusion);
					break;
				case Kind::Backward:
					Op->Backward(InputGradients.data(), Fusion);
					break;
			}
		}
	};
}
