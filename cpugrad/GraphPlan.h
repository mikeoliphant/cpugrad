// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Turns a graph into two flat lists of steps, forward and backward, for a fixed number of input columns, and gives every
// value memory. Everything is decided here, once. Running the plan just runs the steps in order (on the GPU, that
// records them).

#include <ostream>

#include "Graph.h"
#include "GraphFusion.h"

namespace cpugrad
{
	template <typename Backend>
	class GraphPlanT
	{
		using Traits = GraphTraits<Backend>;
		using Context = typename Backend::Context;
		using Memory = typename Traits::Memory;
		using Node = GraphNodeT<Backend>;
		using Op = GraphOpT<Backend>;
		using Sum = GraphSumOpT<Backend>;
		using Storage = GraphStorageT<Backend>;
		using Ref = GraphRefT<Backend>;
		using Step = GraphStepT<Backend>;
		using Kind = typename Step::Kind;

		public:
			GraphPlanT(GraphT<Backend>& graph, size_t numInputCols, Context& context, bool fuse) :
				numInputCols(numInputCols)
			{
				graph.Resolve(numInputCols);

				inputNode = graph.GetInput();
				outputNode = graph.GetOutput();

				PlanForward(graph);

				outputNode->Data->External = true;

				if (fuse)
					steps = GraphFuserT<Backend>::Fuse(steps);

				forwardSteps.swap(steps);

				PlanBackward();
				MoveWeightGradientsUp();

				if (fuse)
					steps = GraphFuserT<Backend>::Fuse(steps);

				backwardSteps.swap(steps);

				Allocate(context);
			}

			size_t GetNumInputCols() const
			{
				return numInputCols;
			}

			void Forward(const Memory& input, const Memory& output)
			{
				inputNode->Data->Memory = input;
				outputNode->Data->Memory = output;

				for (const Step& step : forwardSteps)
					step.Run();
			}

			// After a Forward() with the same input and output. dOutput is used as working memory.
			void Backward(const Memory& dOutput)
			{
				if (outputNode->Gradient == nullptr)
					return;

				outputNode->Gradient->Memory = dOutput;

				for (const Step& step : backwardSteps)
					step.Run();
			}

			size_t GetNumSteps() const
			{
				return forwardSteps.size() + backwardSteps.size();
			}

			// The steps in the order they run (fused ones in brackets), and the memory used
			void Print(std::ostream& stream) const
			{
				stream << "Forward\n";

				for (const Step& step : forwardSteps)
					stream << "  " << step.Name << "\n";

				stream << "Backward\n";

				for (const Step& step : backwardSteps)
					stream << "  " << step.Name << "\n";

				stream << GetNumSteps() << " steps. Memory: " << (keptSize * sizeof(typename Traits::Scalar) / 1024)
					<< " KB kept from forward to backward, " << (reusedSize * sizeof(typename Traits::Scalar) / 1024) << " KB in " << numReused << " reused buffers" << std::endl;
			}

		private:
			Storage* NewStorage(size_t size)
			{
				storages.push_back(std::make_unique<Storage>());
				storages.back()->Size = size;

				return storages.back().get();
			}

			Storage* NewStorage(const Node* node)
			{
				return NewStorage(node->NumChannels * node->NumCols);
			}

			void AddStep(Kind kind, const std::string& name, const Ref& from, const Ref& to)
			{
				Step step{ kind, name };

				step.From = from;
				step.To = to;

				steps.push_back(step);
			}

			void AddZeroStep(const std::string& name, const Ref& to)
			{
				AddStep(Kind::Zero, name + " = 0", Ref(), to);
			}

			// ---- Forward

			void PlanForward(GraphT<Backend>& graph)
			{
				inputNode->Data = NewStorage(inputNode);
				inputNode->Data->External = true;

				for (auto& op : graph.GetOps())
				{
					Sum* sum = AsSum(op.get());

					if ((sum == nullptr) || !op->Output->Live)
						continue;

					sum->Opened = false;
					sum->GradientReady = false;
					sum->Waiting.clear();
					sum->Opener = nullptr;

					// An operation that sets its output can write straight into the sum if it goes first. That's worth having
					// one value wait for it, but not more: in a long sum, each value is best added while it's in the cache.
					for (size_t i = 0; (i < sum->Inputs.size()) && (i < 2) && (sum->Opener == nullptr); i++)
					{
						Node* node = sum->Inputs[i];

						if (CanWriteIntoSum(node) && (node->Producer->GetForwardWrite() == GraphWrite::Set))
							sum->Opener = node;
					}
				}

				AddToSums(inputNode);

				for (auto& op : graph.GetOps())
				{
					if (!op->Output->Live)
						continue;

					if (AsSum(op.get()) != nullptr)
					{
						executed.push_back(op.get());	// its steps are already there

						AddToSums(op->Output);
					}
					else if (CanWriteIntoSum(op->Output))
					{
						Sum* sum = AsSum(op->Output->Uses[0].Op);

						if (MustWait(sum, op->Output))
							sum->Waiting.push_back(op->Output);
						else
							RunIntoSum(sum, op->Output);
					}
					else
					{
						RunForward(op.get());

						AddToSums(op->Output);
					}
				}
			}

			// Whether the only thing that needs a value is a sum, so that it doesn't need memory of its own
			static bool CanWriteIntoSum(const Node* node)
			{
				return !node->IsOutput && (node->Uses.size() == 1) && (AsSum(node->Uses[0].Op) != nullptr)
					&& (node->Producer != nullptr) && (AsSum(node->Producer) == nullptr) && !node->Producer->BackwardReadsOutput();
			}

			static bool MustWait(const Sum* sum, const Node* node)
			{
				return !sum->Opened && (sum->Opener != nullptr) && (sum->Opener != node);
			}

			void MakeData(Node* node)
			{
				if (node->Data == nullptr)
					node->Data = NewStorage(node);
			}

			// Adds a value that's ready to the sums that use it
			void AddToSums(Node* node)
			{
				for (auto& use : node->Uses)
				{
					Sum* sum = AsSum(use.Op);

					if (sum == nullptr)
						continue;

					if (MustWait(sum, node))
						sum->Waiting.push_back(node);
					else
						AddToSum(sum, node);
				}
			}

			void AddToSum(Sum* sum, Node* node)
			{
				Node* to = sum->Output;

				MakeData(to);

				AddStep(sum->Opened ? Kind::Add : Kind::Copy, to->Name + (sum->Opened ? " += " : " = ") + node->Name, node->GetData(to->NumCols), to->GetData());

				sum->Opened = true;
			}

			void RunIntoSum(Sum* sum, Node* node)
			{
				Op* op = node->Producer;
				Node* to = sum->Output;

				if (sum->Opened && (op->GetForwardWrite() == GraphWrite::Set))
				{
					RunForward(op);
					AddToSum(sum, node);

					return;
				}

				MakeData(to);

				node->Data = to->Data;

				if (!sum->Opened && (op->GetForwardWrite() == GraphWrite::Add))
					AddZeroStep(to->Name, to->GetData());

				AddForwardStep(op);

				if (sum->Opened)
					return;

				sum->Opened = true;

				// Now the values that were ready before the sum could be started
				for (Node* waiting : sum->Waiting)
				{
					if (CanWriteIntoSum(waiting))
						RunIntoSum(sum, waiting);
					else
						AddToSum(sum, waiting);
				}
			}

			// Runs an operation whose output has its own memory, or takes over its input's
			void RunForward(Op* op)
			{
				if (CanTakeOverInput(op))
					op->Output->Data = op->Inputs[0]->Data;

				MakeData(op->Output);

				if (op->GetForwardWrite() == GraphWrite::Add)
					AddZeroStep(op->Output->Name, op->Output->GetData());

				AddForwardStep(op);
			}

			static bool CanTakeOverInput(const Op* op)
			{
				const Node* node = op->Inputs[0];

				return op->CanRunInPlace() && !op->BackwardReadsInput() && !node->IsOutput && (node->Uses.size() == 1)
					&& (node->Producer != nullptr) && !node->Producer->BackwardReadsOutput();
			}

			void AddForwardStep(Op* op)
			{
				Step step{ Kind::Forward, op->Output->Name + ((op->Output->Data == op->Inputs[0]->Data) ? " (in place)" : "") };

				step.Op = op;

				steps.push_back(step);
				executed.push_back(op);
			}

			// ---- Backward

			// The forward operations in reverse. By the time an operation is reached, everything that used its output has
			// been, so the output's gradient is complete.
			void PlanBackward()
			{
				if (!outputNode->NeedsGradient)
					return;

				outputNode->Gradient = NewStorage(outputNode);
				outputNode->Gradient->External = true;
				outputNode->HasGradient = true;

				for (auto op = executed.rbegin(); op != executed.rend(); ++op)
				{
					if (!(*op)->Output->NeedsGradient)
						continue;

					AddSumGradients((*op)->Output);

					if (Sum* sum = AsSum(*op))
						sum->GradientReady = true;
					else
						RunBackward(*op);
				}
			}

			// Whether a value's gradient is just the gradient of the sum it goes to
			static bool SharesSumGradient(const Node* node)
			{
				return !node->IsOutput && (node->Uses.size() == 1) && (AsSum(node->Uses[0].Op) != nullptr);
			}

			void MakeGradient(Node* node)
			{
				if (node->Gradient != nullptr)
					return;

				if (SharesSumGradient(node))
				{
					Node* sum = node->Uses[0].Op->Output;

					MakeGradient(sum);

					node->Gradient = sum->Gradient;
					node->HasGradient = true;
					node->Uses[0].GradientAdded = true;
				}
				else
				{
					node->Gradient = NewStorage(node);
				}
			}

			// Adds the gradients that are ready of the sums a value goes to. Each covers the value's last columns.
			void AddSumGradients(Node* node)
			{
				MakeGradient(node);

				for (auto& use : node->Uses)
				{
					Sum* sum = AsSum(use.Op);

					if ((sum == nullptr) || use.GradientAdded || !sum->GradientReady)
						continue;

					Node* from = sum->Output;

					if (!node->HasGradient)
						ZeroFront(node, from->NumCols);

					AddStep(node->HasGradient ? Kind::Add : Kind::Copy, "d(" + node->Name + ")" + (node->HasGradient ? " += d(" : " = d(") + from->Name + ")",
						from->GetGradient(), node->GetGradient(from->NumCols));

					node->HasGradient = true;
					use.GradientAdded = true;
				}
			}

			void RunBackward(Op* op)
			{
				const size_t numInputs = op->Inputs.size();
				const size_t numCols = op->GetNumInputCols();
				const bool adds = (op->GetBackwardWrite() == GraphWrite::Add);

				Step step{ Kind::Backward, "backward of " + op->Output->Name };

				step.Op = op;

				// Input gradients that go to temporary memory first, and are then added to the input's
				std::array<bool, Step::MaxInputs> temporary{};

				for (size_t i = 0; i < numInputs; i++)
				{
					Node* node = op->Inputs[i];

					if (!node->NeedsGradient)
					{
						if (op->CanSkipInputGradient())
							continue;

						step.InputGradients[i] = NewTemporary(node, numCols);

						if (adds)
							AddZeroStep("unused gradient", step.InputGradients[i]);

						continue;
					}

					if (!adds && CanTakeOverOutputGradient(op))
					{
						node->Gradient = op->Output->Gradient;
						step.Name += " (in place)";
					}

					MakeGradient(node);

					if (adds)
					{
						AddSumGradients(node);

						if (!node->HasGradient)
							AddZeroStep("d(" + node->Name + ")", node->GetGradient());
					}
					else if (node->HasGradient)
					{
						temporary[i] = true;
					}
					else
					{
						ZeroFront(node, numCols);
					}

					node->HasGradient = true;

					step.InputGradients[i] = temporary[i] ? NewTemporary(node, numCols) : node->GetGradient(numCols);
				}

				steps.push_back(step);

				for (size_t i = 0; i < numInputs; i++)
				{
					Node* node = op->Inputs[i];

					if (temporary[i])
						AddStep(Kind::Add, "d(" + node->Name + ") += its gradient from " + op->Output->Name, step.InputGradients[i], node->GetGradient(numCols));

					if (node->NeedsGradient)
						AddSumGradients(node);
				}
			}

			Ref NewTemporary(const Node* node, size_t numCols)
			{
				return { NewStorage(node->NumChannels * numCols), node, 0, numCols };
			}

			// Whether the output's gradient isn't needed any more after this, so the input's can replace it. (If it's a sum's,
			// the sum's other values need it.)
			static bool CanTakeOverOutputGradient(const Op* op)
			{
				const Node* node = op->Inputs[0];

				return op->CanRunInPlace() && (op->Inputs.size() == 1) && (node->Gradient == nullptr) && !SharesSumGradient(node)
					&& !SharesSumGradient(op->Output) && (node->NumCols == op->Output->NumCols);
			}

			// Zeroes the columns of a gradient before the last numCols
			void ZeroFront(Node* node, size_t numCols)
			{
				if (numCols < node->NumCols)
					AddZeroStep("d(" + node->Name + ") front", Ref{ node->Gradient, node, 0, node->NumCols - numCols });
			}

			// Steps that only add to weight gradients go as early as they can: right after the gradient they read is
			// complete. The GPU can then run them alongside the steps after them, and they don't get between steps that
			// could be fused.
			void MoveWeightGradientsUp()
			{
				for (size_t i = 1; i < steps.size(); i++)
				{
					if (!steps[i].IsWeightsOnly())
						continue;

					const auto uses = steps[i].GetUses();

					auto isIndependent = [&uses](const Step& earlier)
					{
						for (const auto& earlierUse : earlier.GetUses())
						{
							for (const auto& use : uses)
							{
								if (earlierUse.Written && (earlierUse.Memory == use.Memory))
									return false;
							}
						}

						return true;
					};

					for (size_t j = i; (j > 0) && !steps[j - 1].IsWeightsOnly() && isIndependent(steps[j - 1]); j--)
						std::swap(steps[j], steps[j - 1]);
				}
			}

			// ---- Memory

			// What the backward pass reads from the forward pass gets its own memory. Everything else is only needed for a
			// few steps, so it shares a few buffers, which also keeps it in the cache.
			void Allocate(Context& context)
			{
				struct Buffer
				{
					Memory Start;
					std::vector<Storage*> Users;
				};

				size_t index = 0;

				for (const auto* list : { &forwardSteps, &backwardSteps })
				{
					for (const Step& step : *list)
					{
						for (const auto& use : step.GetUses())
						{
							use.Memory->FirstStep = std::min(use.Memory->FirstStep, index);
							use.Memory->LastStep = std::max(use.Memory->LastStep, index);
						}

						index++;
					}
				}

				std::vector<Storage*> temporary;

				for (auto& storage : storages)
				{
					if (storage->External || (storage->FirstStep == SIZE_MAX))
						continue;

					if ((storage->FirstStep < forwardSteps.size()) && (storage->LastStep >= forwardSteps.size()))
					{
						storage->Memory = Traits::Allocate(context, storage->Size);

						keptSize += storage->Size;
					}
					else
					{
						temporary.push_back(storage.get());
					}
				}

				// Largest first, so that a buffer fits everything that comes after its first user
				std::stable_sort(temporary.begin(), temporary.end(), [](const Storage* a, const Storage* b) { return a->Size > b->Size; });

				std::vector<Buffer> buffers;

				for (Storage* storage : temporary)
				{
					auto isFree = [storage](const Buffer& buffer)
					{
						return std::none_of(buffer.Users.begin(), buffer.Users.end(), [storage](const Storage* user)
							{ return (user->FirstStep <= storage->LastStep) && (storage->FirstStep <= user->LastStep); });
					};

					auto buffer = std::find_if(buffers.begin(), buffers.end(), isFree);

					if (buffer == buffers.end())
					{
						buffers.push_back({ Traits::Allocate(context, storage->Size), {} });
						buffer = buffers.end() - 1;

						reusedSize += storage->Size;
					}

					buffer->Users.push_back(storage);
					storage->Memory = Traits::Resize(buffer->Start, storage->Size);
				}

				numReused = buffers.size();
			}

			const size_t numInputCols;
			Node* inputNode;
			Node* outputNode;
			std::vector<Op*> executed;			// in forward order
			std::vector<std::unique_ptr<Storage>> storages;
			std::vector<Step> steps;			// being planned
			std::vector<Step> forwardSteps;
			std::vector<Step> backwardSteps;
			size_t keptSize = 0;
			size_t reusedSize = 0;
			size_t numReused = 0;
	};
}
