// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Models for the graph tests

#include <tuple>

#include "GraphCpu.h"
#include "GraphModel.h"

using namespace cpugrad;

template <typename Backend, int Channels, int KernelSize, int Dilation>
struct WaveNetLayerT
{
	explicit WaveNetLayerT(ActivationType activationType) :
		activation(activationType)
	{
	}

	GraphModuleT<typename Backend::template Conv1D<Channels, Channels, KernelSize, true, Dilation>> conv;
	GraphModuleT<typename Backend::template Dense<1, Channels, false>> mixIn;
	GraphModuleT<typename Backend::template Activation<Channels>> activation;
	GraphModuleT<typename Backend::template Dense<Channels, Channels, true>> oneByOne;
};

// A WaveNet, as in neural amp modeling. On the CPU, a long head convolution uses FFTs.
template <typename Backend, int Channels, int KernelSize, int HeadKernelSize, int... Dilations>
class WaveNetT : public GraphModelT<Backend, 1, 1>
{
public:
	static constexpr size_t NumLayers = sizeof...(Dilations);

	explicit WaveNetT(ActivationType activationType = ActivationType::LeakyReLU) :
		layers(((void)Dilations, activationType)...)
	{
		this->AddModules(rechannel);

		ForEachLayer([&](auto& layer) { this->AddModules(layer.conv, layer.mixIn, layer.oneByOne); });

		this->AddModules(headConv);
	}

	// Can change at any time
	void SetHeadScale(float scale)
	{
		headScale = scale;
	}

protected:
	ValueT<Backend, 1> Build(const ValueT<Backend, 1>& input) override
	{
		ValueT<Backend, Channels> x = rechannel(input);
		SumT<Backend, Channels> head;

		ForEachLayer([&](auto& layer)
			{
				auto activationOut = layer.activation(layer.conv(x) + layer.mixIn(input));

				head += activationOut;
				x = x + layer.oneByOne(activationOut);
			});

		return headConv(head) * std::cref(headScale);
	}

private:
	template <typename F>
	void ForEachLayer(F&& f)
	{
		std::apply([&](auto&... layer) { (f(layer), ...); }, layers);
	}

	GraphModuleT<typename Backend::template Dense<1, Channels, false>> rechannel;
	std::tuple<WaveNetLayerT<Backend, Channels, KernelSize, Dilations>...> layers;
	GraphModuleT<typename Backend::template AutoConv1D<Channels, 1, HeadKernelSize, true>> headConv;
	typename GraphTraits<Backend>::Scalar headScale = 0.1f;
};

// ---- An operation of its own: the product of two values

// CPU only: gpugrad has no kernel that multiplies two values, so using this in a GPU model is a compile error
template <typename Backend, int Channels>
class MultiplyOpT : public GraphOpT<Backend>
{
public:
	using typename GraphOpT<Backend>::Ref;
	using typename GraphOpT<Backend>::Fusion;

	static_assert(!GraphTraits<Backend>::HasFusedKernels, "There is no GPU kernel for multiplying two values yet");

	std::string GetName() const override { return "multiply"; }

	void Forward(const Fusion& fusion) override
	{
		(void)fusion;

		Multiply(this->GetInput(0), this->GetInput(1), this->Output->GetData());
	}

	void Backward(const Ref* dInputs, const Fusion& fusion) override
	{
		(void)fusion;

		for (int i = 0; i < 2; i++)
		{
			if (dInputs[i])
				Multiply(this->Output->GetGradient(), this->GetInput(1 - i), dInputs[i]);
		}
	}

private:
	static void Multiply(const Ref& a, const Ref& b, const Ref& to)
	{
		auto aBuffer = a.template Get<Channels>();
		auto bBuffer = b.template Get<Channels>();
		auto toBuffer = to.template Get<Channels>();

		auto toMap = toBuffer.GetEigenMap();

		toMap = aBuffer.GetEigenMapConst().cwiseProduct(bBuffer.GetEigenMapConst());
	}
};

template <typename Backend, int Channels>
ValueT<Backend, Channels> operator*(const ValueT<Backend, Channels>& a, const ValueT<Backend, Channels>& b)
{
	return AddGraphOp<Channels, Backend>(std::make_unique<MultiplyOpT<Backend, Channels>>(), a, b);
}

// ---- A gated WaveNet, with separate skip and residual 1x1s

template <typename Backend, int Channels, int SkipChannels, int KernelSize, int Dilation>
struct GatedLayerT
{
	GraphModuleT<typename Backend::template Conv1D<Channels, Channels, KernelSize, true, Dilation>> filterConv;
	GraphModuleT<typename Backend::template Conv1D<Channels, Channels, KernelSize, true, Dilation>> gateConv;
	GraphModuleT<typename Backend::template Dense<1, Channels, false>> filterMixIn;
	GraphModuleT<typename Backend::template Dense<1, Channels, false>> gateMixIn;
	GraphModuleT<typename Backend::template Activation<Channels>> filterActivation{ ActivationType::FastTanh };
	GraphModuleT<typename Backend::template Activation<Channels>> gateActivation{ ActivationType::FastTanh };	// cpugrad has no sigmoid
	GraphModuleT<typename Backend::template Dense<Channels, Channels, true>> residual;
	GraphModuleT<typename Backend::template Dense<Channels, SkipChannels, true>> skip;
};

template <typename Backend, int Channels, int SkipChannels, int KernelSize, int... Dilations>
class GatedGraphT : public GraphModelT<Backend, 1, 1>
{
public:
	GatedGraphT()
	{
		this->AddModules(rechannel);

		ForEachLayer([&](auto& layer)
			{
				this->AddModules(layer.filterConv, layer.gateConv, layer.filterMixIn, layer.gateMixIn, layer.residual, layer.skip);
			});

		this->AddModules(head);
	}

protected:
	ValueT<Backend, 1> Build(const ValueT<Backend, 1>& input) override
	{
		ValueT<Backend, Channels> x = rechannel(input);
		SumT<Backend, SkipChannels> skips;

		ForEachLayer([&](auto& layer)
			{
				auto filter = layer.filterActivation(layer.filterConv(x) + layer.filterMixIn(input));
				auto gate = layer.gateActivation(layer.gateConv(x) + layer.gateMixIn(input));
				auto gated = filter * gate;

				skips += layer.skip(gated);
				x = x + layer.residual(gated);
			});

		return head(headActivation(skips));
	}

private:
	template <typename F>
	void ForEachLayer(F&& f)
	{
		std::apply([&](auto&... layer) { (f(layer), ...); }, layers);
	}

	GraphModuleT<typename Backend::template Dense<1, Channels, false>> rechannel;
	std::tuple<GatedLayerT<Backend, Channels, SkipChannels, KernelSize, Dilations>...> layers;
	GraphModuleT<typename Backend::template Activation<SkipChannels>> headActivation{ ActivationType::LeakyReLU };
	GraphModuleT<typename Backend::template Dense<SkipChannels, 1, true>> head;
};

// ---- Odd shapes that real models don't have: a value used by operations before and after a sum that also uses it, a
// value multiplied by itself, a value in two sums and twice in one, sums of sums, a convolution of the model's input,
// branches that lose different numbers of columns, weights that aren't used, and a scale in the middle

// WithProducts: also multiply values, which only the CPU can do
template <typename Backend, bool WithProducts>
class OddGraphT : public GraphModelT<Backend, 1, 1>
{
	template <int In, int Out, int KernelSize, bool DoBias, int Dilation>
	using Conv = GraphModuleT<typename Backend::template Conv1D<In, Out, KernelSize, DoBias, Dilation>>;

	template <int In, int Out>
	using Dense = GraphModuleT<typename Backend::template Dense<In, Out, true>>;

	using Activation = GraphModuleT<typename Backend::template Activation<3>>;

public:
	OddGraphT()
	{
		this->AddModules(inputConv, inputDense, first, second, third, unused, dense, last);
	}

protected:
	ValueT<Backend, 1> Build(const ValueT<Backend, 1>& input) override
	{
		auto a = inputConv(input);
		auto b = inputDense(input);
		auto early = first(a);
		auto sum = a + early + b;
		auto late = second(a);	// uses a, after the sum
		auto shaped = tanh(late);
		auto self = shaped;

		if constexpr (WithProducts)
		{
			shaped = shaped * tanh2(late);
			self = shaped * shaped;
		}

		auto scaled = third(sum) * 0.7f;

		(void)unused(scaled);

		SumT<Backend, 3> mixed;

		mixed += a;
		mixed += self;
		mixed += dense(shaped);
		mixed += a;
		mixed += scaled;
		mixed += late * -1.3f;

		return last(leaky(mixed)) + input;
	}

private:
	Conv<1, 3, 4, true, 2> inputConv;
	Dense<1, 3> inputDense;
	Conv<3, 3, 3, true, 5> first;
	Conv<3, 3, 2, false, 3> second;
	Conv<3, 3, 2, true, 1> third;
	Dense<3, 3> unused;
	Dense<3, 3> dense;
	Dense<3, 1> last;
	Activation tanh{ ActivationType::FastTanh };
	Activation tanh2{ ActivationType::FastTanh };
	Activation leaky{ ActivationType::LeakyReLU };
};
