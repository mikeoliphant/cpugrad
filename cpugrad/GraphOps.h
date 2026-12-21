// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// What models are written with: values, the operators on them, and a backend's modules as functions of values. Include
// GraphCpu.h or gpugrad's GpuGraph.h for a backend's modules.

#include <functional>
#include <tuple>
#include <type_traits>

#include "Activation.h"
#include "Graph.h"

namespace cpugrad
{
	// A value in a graph, with its number of channels checked at compile time. Cheap to copy: it's only a reference.
	template <typename Backend, int Channels>
	class ValueT
	{
		public:
			ValueT(GraphT<Backend>* graph, GraphNodeT<Backend>* node) :
				graph(graph),
				node(node)
			{
			}

			GraphT<Backend>* GetGraph() const { return graph; }
			GraphNodeT<Backend>* GetNode() const { return node; }

		private:
			GraphT<Backend>* graph;
			GraphNodeT<Backend>* node;
	};

	// Adds an operation and returns its output
	template <int OutChannels, typename Backend, int... InChannels>
	ValueT<Backend, OutChannels> AddGraphOp(std::unique_ptr<GraphOpT<Backend>> op, const ValueT<Backend, InChannels>&... inputs)
	{
		GraphT<Backend>* graph = std::get<0>(std::tie(inputs...)).GetGraph();

		return ValueT<Backend, OutChannels>(graph, graph->template AddOp<OutChannels>(std::move(op), { inputs.GetNode()... }));
	}

	// ---- Sums

	template <typename Backend, int Channels>
	ValueT<Backend, Channels> operator+(const ValueT<Backend, Channels>& a, const ValueT<Backend, Channels>& b)
	{
		return AddGraphOp<Channels, Backend>(std::make_unique<GraphSumOpT<Backend>>(), a, b);
	}

	// A sum that's built up one value at a time. Use it as a value when it's complete.
	template <typename Backend, int Channels>
	class SumT
	{
		public:
			void operator+=(const ValueT<Backend, Channels>& value)
			{
				graph = value.GetGraph();

				nodes.push_back(value.GetNode());
			}

			operator ValueT<Backend, Channels>() const
			{
				if (nodes.empty())
					throw std::logic_error("Nothing was added to a sum");

				return ValueT<Backend, Channels>(graph, graph->template AddOp<Channels>(std::make_unique<GraphSumOpT<Backend>>(), nodes));
			}

		private:
			GraphT<Backend>* graph = nullptr;
			std::vector<GraphNodeT<Backend>*> nodes;
	};

	// ---- Modules

	// How to run a kind of module that has weights, such as a Dense. Specialized for each backend's modules.
	template <typename ModuleType>
	class GraphKernelsT;

	// Says that a module is an activation, and its number of channels. Specialized for each backend's.
	template <typename ModuleType>
	struct GraphActivationModuleT
	{
		static constexpr bool IsActivation = false;
	};

	template <typename ModuleType>
	class GraphModuleT;

	// A module that multiplies by weights (Dense and Conv1D)
	template <typename ModuleType>
	class GraphLinearOpT : public GraphOpT<typename GraphKernelsT<ModuleType>::Backend>
	{
		using Kernels = GraphKernelsT<ModuleType>;
		using Backend = typename Kernels::Backend;

		public:
			using typename GraphOpT<Backend>::Ref;
			using typename GraphOpT<Backend>::Fusion;

			explicit GraphLinearOpT(GraphModuleT<ModuleType>& module) :
				module(module)
			{
			}

			std::string GetName() const override { return Kernels::Name; }

			size_t GetReceptiveField() const override { return module.GetReceptiveField(); }

			bool HasWeights() const override { return true; }

			GraphWrite GetForwardWrite() const override { return Kernels::Write; }

			GraphWrite GetBackwardWrite() const override { return Kernels::Write; }

			bool CanSkipInputGradient() const override { return Kernels::CanSkipInputGradient; }

			// The forward kernel can do everything at once, for the activations it knows
			bool CanFuseForward(const Fusion& fusion) const override
			{
				return (fusion.Activation == nullptr) || (fusion.Activation->GetActivation() != GraphActivation::None);
			}

			// The input gradient's kernel can add something and apply an activation's slope, if it sets the gradient
			bool CanFuseBackward(const Fusion& fusion) const override
			{
				if ((fusion.MixIn != nullptr) || fusion.AddTailTo)
					return false;

				const bool sets = (Kernels::Write == GraphWrite::Set) || fusion.SetsOutput;

				return (fusion.Activation == nullptr) || (sets && (fusion.Activation->GetActivation() != GraphActivation::None));
			}

			bool CanMixIn() const override { return Kernels::CanMixIn; }

			typename GraphTraits<Backend>::MixIn GetMixIn() const override
			{
				return Kernels::GetMixIn(module, this->GetInput());
			}

			void Forward(const Fusion& fusion) override
			{
				Kernels::Forward(module, this->GetInput(), this->Output->GetData(), fusion);
			}

			void Backward(const Ref* dInputs, const Fusion& fusion) override
			{
				Kernels::Backward(module, this->GetInput(), this->Output->GetGradient(), dInputs[0], fusion);
			}

		private:
			GraphModuleT<ModuleType>& module;
	};

	template <typename ModuleType>
	class GraphActivationOpT : public GraphOpT<typename GraphActivationModuleT<ModuleType>::Backend>
	{
		using Backend = typename GraphActivationModuleT<ModuleType>::Backend;

		static constexpr int Channels = GraphActivationModuleT<ModuleType>::NumChannels;

		public:
			using typename GraphOpT<Backend>::Ref;
			using typename GraphOpT<Backend>::Fusion;

			explicit GraphActivationOpT(ModuleType& module) :
				module(module)
			{
			}

			std::string GetName() const override { return "activation"; }

			bool BackwardReadsInput() const override { return !module.CanBackwardFromOutput(); }

			bool BackwardReadsOutput() const override { return module.CanBackwardFromOutput(); }

			bool CanRunInPlace() const override { return true; }

			// Its own kernel can add its output's last columns to something
			bool CanFuseForward(const Fusion& fusion) const override { return (fusion.Activation == nullptr) && !fusion.Addend; }

			GraphActivation GetActivation() const override
			{
				return (module.GetType() == ActivationType::LeakyReLU) ? GraphActivation::LeakyReLU : GraphActivation::None;
			}

			void Forward(const Fusion& fusion) override
			{
				auto input = this->GetInput().template Get<Channels>();
				auto output = this->Output->GetData().template Get<Channels>();

				if (fusion.AddTailTo)
				{
					auto tailTo = fusion.AddTailTo.template Get<Channels>();

					Backend::template ActivationForwardAddTail<Channels>(module, input, output, tailTo);
				}
				else
				{
					module.Forward(input, output);
				}
			}

			void Backward(const Ref* dInputs, const Fusion& fusion) override
			{
				(void)fusion;

				if (!dInputs[0])
					return;

				auto dOutput = this->Output->GetGradient().template Get<Channels>();
				auto dInput = dInputs[0].template Get<Channels>();

				if (module.CanBackwardFromOutput())
				{
					auto output = this->Output->GetData().template Get<Channels>();

					module.BackwardFromOutput(output, dOutput, dInput);
				}
				else
				{
					auto input = this->GetInput().template Get<Channels>();

					module.Backward(input, dOutput, dInput);
				}
			}

		private:
			ModuleType& module;
	};

	// A backend's module that can be called with a value
	template <typename ModuleType>
	class GraphModuleT : public ModuleType
	{
		static constexpr bool IsActivation = GraphActivationModuleT<ModuleType>::IsActivation;

		public:
			using ModuleType::ModuleType;

			template <typename Backend, int InChannels>
			auto operator()(const ValueT<Backend, InChannels>& input)
			{
				if constexpr (IsActivation)
				{
					static_assert(InChannels == GraphActivationModuleT<ModuleType>::NumChannels, "The value has a different number of channels");

					return AddGraphOp<InChannels, Backend>(std::make_unique<GraphActivationOpT<ModuleType>>(*this), input);
				}
				else
				{
					static_assert(InChannels == GraphKernelsT<ModuleType>::InChannels, "The value has a different number of channels");

					return AddGraphOp<GraphKernelsT<ModuleType>::OutChannels, Backend>(std::make_unique<GraphLinearOpT<ModuleType>>(*this), input);
				}
			}

			template <typename Backend, int InChannels>
			auto operator()(const SumT<Backend, InChannels>& input)
			{
				return (*this)(static_cast<ValueT<Backend, InChannels>>(input));
			}
	};

	// ---- Other operations

	template <typename Backend, int Channels>
	class ScaleOpT : public GraphOpT<Backend>
	{
		using Scalar = typename GraphTraits<Backend>::Scalar;

		public:
			using typename GraphOpT<Backend>::Ref;
			using typename GraphOpT<Backend>::Fusion;

			explicit ScaleOpT(Scalar scale) :
				constant(scale),
				scale(constant)
			{
			}

			explicit ScaleOpT(std::reference_wrapper<const Scalar> scale) :
				scale(scale)
			{
			}

			ScaleOpT(const ScaleOpT&) = delete;
			ScaleOpT& operator=(const ScaleOpT&) = delete;

			std::string GetName() const override { return "scale"; }

			bool BackwardReadsInput() const override { return false; }

			bool CanRunInPlace() const override { return true; }

			void Forward(const Fusion& fusion) override
			{
				(void)fusion;

				Scale(this->GetInput(), this->Output->GetData());
			}

			void Backward(const Ref* dInputs, const Fusion& fusion) override
			{
				(void)fusion;

				if (dInputs[0])
					Scale(this->Output->GetGradient(), dInputs[0]);
			}

		private:
			void Scale(const Ref& from, const Ref& to) const
			{
				if (from.Storage != to.Storage)
					this->Output->Copy(from, to);

				auto buffer = to.template Get<Channels>();

				Backend::template Scale<Channels>(buffer, scale);
			}

			const Scalar constant = 0;
			const Scalar& scale;	// constant, or the model's variable
	};

	template <typename Backend, int Channels>
	ValueT<Backend, Channels> operator*(const ValueT<Backend, Channels>& value, typename GraphTraits<Backend>::Scalar scale)
	{
		return AddGraphOp<Channels, Backend>(std::make_unique<ScaleOpT<Backend, Channels>>(scale), value);
	}

	// By a variable that can change later: value * std::cref(scale). It has to live as long as the graph. (On the GPU, its
	// value is the one when the kernels are recorded.)
	template <typename Backend, int Channels>
	ValueT<Backend, Channels> operator*(const ValueT<Backend, Channels>& value, std::reference_wrapper<const typename GraphTraits<Backend>::Scalar> scale)
	{
		return AddGraphOp<Channels, Backend>(std::make_unique<ScaleOpT<Backend, Channels>>(scale), value);
	}
}
