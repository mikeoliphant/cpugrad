// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// A static graph of a model's forward pass. The model only says how its operations connect. The graph works out which
// columns each value needs and which buffers can be shared, derives the backward pass (GraphPlan.h), and combines steps
// into the kernels the backend has (GraphFusion.h).
//
// Every value is a signal: channels x columns, one column per sample. Values are lined up at their ends (their newest
// samples), so a value that has lost columns to a convolution's receptive field can be added to one that hasn't.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "GraphStep.h"

namespace cpugrad
{
	template <typename Backend>
	class GraphNodeT
	{
		using Ref = GraphRefT<Backend>;
		using Storage = GraphStorageT<Backend>;

		public:
			struct Use
			{
				GraphOpT<Backend>* Op;
				bool GradientAdded = false;	// for a sum: its gradient has been added to this value's
			};

			virtual ~GraphNodeT() = default;

			// On columns of any value with this one's number of channels
			virtual void SetZero(const Ref& to) const = 0;
			virtual void Copy(const Ref& from, const Ref& to) const = 0;
			virtual void Add(const Ref& from, const Ref& to) const = 0;

			// The last numCols columns
			Ref GetData(size_t numCols) const { return { Data, this, NumCols - numCols, numCols }; }
			Ref GetGradient(size_t numCols) const { return { Gradient, this, NumCols - numCols, numCols }; }

			Ref GetData() const { return GetData(NumCols); }
			Ref GetGradient() const { return GetGradient(NumCols); }

			size_t NumChannels = 0;
			size_t ReceptiveField = 0;				// the columns lost since the model's input
			GraphOpT<Backend>* Producer = nullptr;	// null for the model's input
			std::string Name;

			// The rest is set when the graph is compiled
			bool Live = false;				// the output depends on it
			bool IsOutput = false;
			bool NeedsGradient = false;		// there are weights behind it
			size_t StartCol = 0;			// the first column needed, in columns of the model's input
			size_t NumCols = 0;
			std::vector<Use> Uses;			// by live operations
			Storage* Data = nullptr;
			Storage* Gradient = nullptr;
			bool HasGradient = false;		// something has been written to Gradient
	};

	template <typename Backend, int Channels>
	class GraphTypedNodeT : public GraphNodeT<Backend>
	{
		using Ref = GraphRefT<Backend>;

		public:
			GraphTypedNodeT()
			{
				this->NumChannels = Channels;
			}

			void SetZero(const Ref& to) const override
			{
				auto toBuffer = to.template Get<Channels>();

				toBuffer.SetZero();
			}

			void Copy(const Ref& from, const Ref& to) const override
			{
				auto fromBuffer = from.template Get<Channels>();
				auto toBuffer = to.template Get<Channels>();

				Backend::template Copy<Channels>(fromBuffer, toBuffer);
			}

			void Add(const Ref& from, const Ref& to) const override
			{
				auto fromBuffer = from.template Get<Channels>();
				auto toBuffer = to.template Get<Channels>();

				Backend::template AddTo<Channels>(fromBuffer, toBuffer);
			}
	};

	// Whether an operation overwrites what it writes to, or adds to it
	enum class GraphWrite
	{
		Set,
		Add
	};

	// One operation. To add a new one, derive from this: the graph only knows what is declared here.
	template <typename Backend>
	class GraphOpT
	{
		public:
			using Ref = GraphRefT<Backend>;
			using Fusion = GraphFusionT<Backend>;

			virtual ~GraphOpT() = default;

			virtual std::string GetName() const = 0;

			virtual size_t GetReceptiveField() const { return 0; }

			virtual bool HasWeights() const { return false; }

			virtual GraphWrite GetForwardWrite() const { return GraphWrite::Set; }

			virtual GraphWrite GetBackwardWrite() const { return GraphWrite::Set; }

			// What Backward() reads, besides the output's gradient. Data that nothing reads isn't kept.
			virtual bool BackwardReadsInput() const { return true; }

			virtual bool BackwardReadsOutput() const { return false; }

			// Whether the output can be the same memory as the (only) input, and the same for their gradients
			virtual bool CanRunInPlace() const { return false; }

			// Whether Backward() can leave out the gradient of an input that doesn't need one
			virtual bool CanSkipInputGradient() const { return true; }

			// Fusion: whether this operation's kernels can also do this. By default, nothing extra.
			virtual bool CanFuseForward(const Fusion& fusion) const { (void)fusion; return false; }

			virtual bool CanFuseBackward(const Fusion& fusion) const { (void)fusion; return false; }

			// Fusion: what this operation can be in another's kernel
			virtual bool CanMixIn() const { return false; }

			virtual GraphActivation GetActivation() const { return GraphActivation::None; }

			virtual typename GraphTraits<Backend>::MixIn GetMixIn() const { return {}; }

			// fusion is only ever something that CanFuseForward() accepted, or nothing
			virtual void Forward(const Fusion& fusion) = 0;

			// Weight gradients are added to. dInputs has the place for each input's gradient, for the columns that
			// Forward() read, or nothing if it isn't needed.
			virtual void Backward(const Ref* dInputs, const Fusion& fusion) = 0;

			// The input columns that the output needs
			size_t GetNumInputCols() const
			{
				return Output->NumCols + GetReceptiveField();
			}

			Ref GetInput(size_t i = 0) const
			{
				return Inputs[i]->GetData(GetNumInputCols());
			}

			std::vector<GraphNodeT<Backend>*> Inputs;
			GraphNodeT<Backend>* Output = nullptr;
	};

	// The sum of any number of values. It has no code of its own: the plan adds each value as soon as it's ready, or has
	// the operation that makes it write straight into the sum, and gradients pass through.
	template <typename Backend>
	class GraphSumOpT : public GraphOpT<Backend>
	{
		public:
			using typename GraphOpT<Backend>::Ref;
			using typename GraphOpT<Backend>::Fusion;

			std::string GetName() const override { return "sum"; }

			bool BackwardReadsInput() const override { return false; }

			void Forward(const Fusion& fusion) override
			{
				(void)fusion;
			}

			void Backward(const Ref* dInputs, const Fusion& fusion) override
			{
				(void)dInputs;
				(void)fusion;
			}

			// Used by the plan
			GraphNodeT<Backend>* Opener = nullptr;			// the value whose operation sets the sum, if there is one
			bool Opened = false;							// something has been written to it
			bool GradientReady = false;
			std::vector<GraphNodeT<Backend>*> Waiting;		// ready before the opener
	};

	template <typename Backend>
	GraphSumOpT<Backend>* AsSum(GraphOpT<Backend>* op)
	{
		return dynamic_cast<GraphSumOpT<Backend>*>(op);
	}

	template <typename Backend>
	class GraphT
	{
		using Node = GraphNodeT<Backend>;
		using Op = GraphOpT<Backend>;

		public:
			template <int Channels>
			Node* AddInput()
			{
				input = AddNode<Channels>("input");

				return input;
			}

			// Operations can only use values that already exist, so the order they're added in is one they can run in
			template <int OutChannels>
			Node* AddOp(std::unique_ptr<Op> op, const std::vector<Node*>& inputs)
			{
				if (inputs.empty())
					throw std::logic_error("A graph operation needs an input");

				if ((AsSum<Backend>(op.get()) == nullptr) && (inputs.size() > GraphStepT<Backend>::MaxInputs))
					throw std::logic_error("Too many inputs for a graph operation");

				Node* output = AddNode<OutChannels>(op->GetName() + " " + std::to_string(ops.size()));

				for (Node* node : inputs)
					output->ReceptiveField = std::max(output->ReceptiveField, node->ReceptiveField);

				output->ReceptiveField += op->GetReceptiveField();
				output->Producer = op.get();

				op->Inputs = inputs;
				op->Output = output;

				ops.push_back(std::move(op));

				return output;
			}

			void SetOutput(Node* node)
			{
				if (node->Producer == nullptr)
					throw std::logic_error("A graph's output can't be its input");

				output = node;
				output->IsOutput = true;
			}

			size_t GetReceptiveField() const
			{
				return output->ReceptiveField;
			}

			Node* GetInput() const { return input; }
			Node* GetOutput() const { return output; }
			const std::vector<std::unique_ptr<Op>>& GetOps() const { return ops; }

			// Works out, for a number of input columns: which operations the output depends on, the columns needed of each
			// value, and which values need gradients
			void Resolve(size_t numInputCols)
			{
				if (numInputCols <= GetReceptiveField())
					throw std::invalid_argument("The input is no longer than the model's receptive field");

				for (auto& node : nodes)
				{
					node->Live = false;
					node->NeedsGradient = false;
					node->StartCol = SIZE_MAX;
					node->Uses.clear();
					node->Data = nullptr;
					node->Gradient = nullptr;
					node->HasGradient = false;
				}

				output->Live = true;
				output->StartCol = output->ReceptiveField;

				for (auto op = ops.rbegin(); op != ops.rend(); ++op)
				{
					if (!(*op)->Output->Live)
						continue;

					for (Node* node : (*op)->Inputs)
					{
						node->Live = true;
						node->StartCol = std::min(node->StartCol, (*op)->Output->StartCol - (*op)->GetReceptiveField());
					}
				}

				if (!input->Live)
					throw std::logic_error("The graph's output doesn't depend on its input");

				for (auto& node : nodes)
				{
					if (node->Live)
						node->NumCols = numInputCols - node->StartCol;
				}

				// The caller's buffer has every column, even if the model were to need fewer
				input->StartCol = 0;
				input->NumCols = numInputCols;

				for (auto& op : ops)
				{
					if (!op->Output->Live)
						continue;

					op->Output->NeedsGradient = op->HasWeights();

					for (Node* node : op->Inputs)
					{
						node->Uses.push_back({ op.get() });

						if (node->NeedsGradient)
							op->Output->NeedsGradient = true;
					}
				}
			}

		private:
			template <int Channels>
			Node* AddNode(const std::string& name)
			{
				nodes.push_back(std::make_unique<GraphTypedNodeT<Backend, Channels>>());

				nodes.back()->Name = name;

				return nodes.back().get();
			}

			std::vector<std::unique_ptr<Node>> nodes;
			std::vector<std::unique_ptr<Op>> ops;
			Node* input = nullptr;
			Node* output = nullptr;
	};
}
