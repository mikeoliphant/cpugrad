// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// A model defined by its graph, on a backend. It works anywhere the backend's models do, such as in ModelTrainerT (on the
// CPU) and GpuMiniBatchTrainerT.

#include <optional>

#include "GraphOps.h"
#include "GraphPlan.h"

namespace cpugrad
{
	// Derive from this, register the modules that have weights with AddModules(), and implement Build(). The model's
	// weights are in the order the modules were registered in, whatever the graph looks like (even if it doesn't use them).
	template <typename Backend, int InChannels, int OutChannels>
	class GraphModelT : public Backend::template Model<InChannels, OutChannels>
	{
		using Base = typename Backend::template Model<InChannels, OutChannels>;
		using Context = typename Backend::Context;

		template <int Channels>
		using Span = typename Backend::template Span<Channels>;

		using Traits = GraphTraits<Backend>;

		public:
			GraphModelT() = default;

			// The graph refers to the modules
			GraphModelT(const GraphModelT&) = delete;
			GraphModelT& operator=(const GraphModelT&) = delete;

			// Whether to combine steps into fused kernels (for comparing). Call before the first Forward().
			void SetFusion(bool enable)
			{
				fuse = enable;
			}

			// The output is set, not added to
			void Forward(const Span<InChannels>& input, const Span<OutChannels>& output) override
			{
				assert(input.GetNumCols() == (output.GetNumCols() + GetReceptiveField()));

				if (!plan)
					plan.emplace(GetGraph(), input.GetNumCols(), *this->trainingContext, fuse);

				if (plan->GetNumInputCols() != input.GetNumCols())
					throw std::logic_error("A graph model's input can't change size");	// the arena can't free the old buffers

				plan->Forward(Traits::template GetMemory<InChannels>(input), Traits::template GetMemory<OutChannels>(output));
			}

			// dInput isn't calculated. dOutput is used as working memory.
			void Backward(const Span<InChannels>& input, const Span<OutChannels>& dOutput, const Span<InChannels>& dInput) override
			{
				(void)input;
				(void)dInput;

				plan->Backward(Traits::template GetMemory<OutChannels>(dOutput));
			}

			size_t GetReceptiveField() override
			{
				return GetGraph().GetReceptiveField();
			}

			size_t GetNumWeights() override
			{
				size_t numWeights = 0;

				for (auto& module : modules)
					numWeights += module->GetNumWeights();

				return numWeights;
			}

			size_t GetMaxScratchBufferSize(size_t inputBufferSize) override
			{
				return inputBufferSize + GetReceptiveField();	// only the trainer's own
			}

			void RandomizeWeights(std::mt19937& rand) override
			{
				for (auto& module : modules)
					module->RandomizeWeights(rand);
			}

			void SetWeights(std::vector<float>::iterator& inWeights) override
			{
				for (auto& module : modules)
					module->SetWeights(inWeights);
			}

			void GetWeights(std::vector<float>::iterator& outWeights) override
			{
				for (auto& module : modules)
					module->GetWeights(outWeights);
			}

			void SetTrainingContext(Context* context) override
			{
				Base::SetTrainingContext(context);

				for (auto& module : modules)
					module->SetTrainingContext(context);
			}

			// After the first Forward(): what it does, step by step
			void PrintPlan(std::ostream& stream) const
			{
				plan->Print(stream);
			}

			// Also after the first Forward(): how many steps that is, with fused ones as one
			size_t GetNumSteps() const
			{
				return plan->GetNumSteps();
			}

		protected:
			// The forward pass. Called once.
			virtual ValueT<Backend, OutChannels> Build(const ValueT<Backend, InChannels>& input) = 0;

			template <typename... Modules>
			void AddModules(Modules&... added)
			{
				(modules.push_back(std::make_unique<ModuleRefT<Modules>>(added)), ...);
			}

		private:
			// The backends' modules have no base class in common
			class ModuleRef
			{
				public:
					virtual ~ModuleRef() = default;

					virtual size_t GetNumWeights() = 0;
					virtual void RandomizeWeights(std::mt19937& rand) = 0;
					virtual void SetWeights(std::vector<float>::iterator& inWeights) = 0;
					virtual void GetWeights(std::vector<float>::iterator& outWeights) = 0;
					virtual void SetTrainingContext(Context* context) = 0;
			};

			template <typename ModuleType>
			class ModuleRefT : public ModuleRef
			{
				public:
					explicit ModuleRefT(ModuleType& module) :
						module(module)
					{
					}

					size_t GetNumWeights() override { return module.GetNumWeights(); }
					void RandomizeWeights(std::mt19937& rand) override { module.RandomizeWeights(rand); }
					void SetWeights(std::vector<float>::iterator& inWeights) override { module.SetWeights(inWeights); }
					void GetWeights(std::vector<float>::iterator& outWeights) override { module.GetWeights(outWeights); }
					void SetTrainingContext(Context* context) override { module.SetTrainingContext(context); }

				private:
					ModuleType& module;
			};

			GraphT<Backend>& GetGraph()
			{
				if (!graph)
				{
					graph.emplace();

					const ValueT<Backend, OutChannels> output = Build(ValueT<Backend, InChannels>(&*graph, graph->template AddInput<InChannels>()));

					graph->SetOutput(output.GetNode());
				}

				return *graph;
			}

			std::vector<std::unique_ptr<ModuleRef>> modules;
			std::optional<GraphT<Backend>> graph;
			std::optional<GraphPlanT<Backend>> plan;
			bool fuse = true;
	};
}
