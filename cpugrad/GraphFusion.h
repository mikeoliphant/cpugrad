// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Combines steps into fewer kernels. This decides what is correct to combine, from what the steps read and write. Which
// of those combinations a kernel can do is up to its operation: GraphOpT::CanFuseForward() and CanFuseBackward().
//
// A kernel can take on the steps right before and after it that work on its output (W):
//
//   before:  W = 0                                    the kernel sets W instead of adding to it
//            W = X (zero before X's columns)          the same, and it adds X
//            W = another operation's output           the same, and it computes that too (a mix-in)
//   after:   W += X                                   it adds X
//            W = activation(W), or backward: W *= its slope
//            Y += W, or Y = W                         it adds W's last columns to Y (zeroed first, for Y = W)

#include <vector>

#include "Graph.h"

namespace cpugrad
{
	template <typename Backend>
	class GraphFuserT
	{
		using Op = GraphOpT<Backend>;
		using Ref = GraphRefT<Backend>;
		using Step = GraphStepT<Backend>;
		using Kind = typename Step::Kind;
		using Fusion = GraphFusionT<Backend>;

		public:
			static std::vector<Step> Fuse(const std::vector<Step>& steps)
			{
				std::vector<Step> fused;

				for (size_t i = 0; i < steps.size(); i++)
				{
					Step step = steps[i];

					if (step.RunsOp() && step.GetOutput())
					{
						TakeStepsBefore(step, fused);

						while (((i + 1) < steps.size()) && TakeStepAfter(step, steps[i + 1], fused))
							i++;
					}

					fused.push_back(step);
				}

				return fused;
			}

		private:
			// done: the steps before the kernel. Any it takes on are removed.
			static void TakeStepsBefore(Step& kernel, std::vector<Step>& done)
			{
				const GraphWrite write = (kernel.Type == Kind::Forward) ? kernel.Op->GetForwardWrite() : kernel.Op->GetBackwardWrite();

				if (done.empty() || (write != GraphWrite::Add))
					return;

				const Ref output = kernel.GetOutput();
				const Step& last = done.back();

				Fusion fusion = kernel.Fusion;
				size_t numTaken = 1;

				fusion.SetsOutput = true;

				if ((last.Type == Kind::Zero) && (last.To == output))
				{
				}
				else if ((last.Type == Kind::Copy) && last.To.IsEndOf(output))
				{
					fusion.Addend = last.From;

					// The columns before the copied ones have to be zeroed just before
					if (last.To.NumCols < output.NumCols)
					{
						if (done.size() < 2)
							return;

						const Step& front = done[done.size() - 2];

						if ((front.Type != Kind::Zero) || (front.To.Storage != output.Storage) || (front.To.StartCol != output.StartCol) ||
							((front.To.NumCols + last.To.NumCols) != output.NumCols))
							return;

						numTaken = 2;
					}
				}
				else if ((last.Type == Kind::Forward) && (kernel.Type == Kind::Forward) && last.Parts.empty() && last.Op->CanMixIn() && (last.GetOutput() == output))
				{
					fusion.MixIn = last.Op;
				}
				else
				{
					return;
				}

				if (!CanFuse(kernel, fusion))
					return;

				const std::vector<Step> taken(done.end() - numTaken, done.end());

				done.resize(done.size() - numTaken);

				AddParts(kernel, taken, true);

				kernel.Fusion = fusion;
			}

			// Returns whether the kernel took the step on. done: the steps before the kernel.
			static bool TakeStepAfter(Step& kernel, const Step& next, std::vector<Step>& done)
			{
				const Ref output = kernel.GetOutput();

				Fusion fusion = kernel.Fusion;
				Step part = next;

				const bool addsToOutput = (next.Type == Kind::Add) && next.To.IsEndOf(output) && (next.From.Storage != output.Storage);
				const bool usesOutput = ((next.Type == Kind::Add) || (next.Type == Kind::Copy)) && next.From.IsEndOf(output) && !Uses(kernel, next.To.Storage);

				if (addsToOutput && !fusion.Addend && (fusion.Activation == nullptr) && !fusion.AddTailTo)
				{
					fusion.Addend = next.From;
				}
				else if ((next.Type == kernel.Type) && IsInPlace(next, output) && (fusion.Activation == nullptr) && !fusion.AddTailTo)
				{
					fusion.Activation = next.Op;
				}
				else if (usesOutput && !fusion.AddTailTo)
				{
					fusion.AddTailTo = next.To;
				}
				else
				{
					return false;
				}

				if (!CanFuse(kernel, fusion))
					return false;

				if (next.Type == Kind::Copy)
				{
					Step zero{ Kind::Zero, next.To.Node->Name + " = 0" };

					zero.To = next.To;

					done.push_back(zero);

					part.Type = Kind::Add;
				}

				AddParts(kernel, { part }, false);

				kernel.Fusion = fusion;

				return true;
			}

			static bool Uses(const Step& step, const GraphStorageT<Backend>* storage)
			{
				for (const auto& use : step.GetUses())
				{
					if (use.Memory == storage)
						return true;
				}

				return false;
			}

			// Whether an operation's step works on the kernel's output, in place
			static bool IsInPlace(const Step& step, const Ref& output)
			{
				if ((step.Op->Inputs.size() != 1) || !(step.GetOutput() == output))
					return false;

				return (step.Type == Kind::Forward) ? (step.Op->Inputs[0]->GetData() == output) : (step.Op->Output->GetGradient() == output);
			}

			static bool CanFuse(const Step& kernel, const Fusion& fusion)
			{
				return (kernel.Type == Kind::Forward) ? kernel.Op->CanFuseForward(fusion) : kernel.Op->CanFuseBackward(fusion);
			}

			static void AddParts(Step& kernel, const std::vector<Step>& parts, bool before)
			{
				if (kernel.Parts.empty())
				{
					const Step original = kernel;

					kernel.Parts.push_back(original);
				}

				kernel.Parts.insert(before ? kernel.Parts.begin() : kernel.Parts.end(), parts.begin(), parts.end());

				kernel.Name.clear();

				for (const Step& part : kernel.Parts)
					kernel.Name += (kernel.Name.empty() ? "[" : " | ") + part.Name;

				kernel.Name += "]";
			}
	};
}
