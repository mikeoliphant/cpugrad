// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <cassert>
#include <cmath>

#include "BackpropModel.h"

namespace cpugrad
{
	// Activations take the pre-activation values as "input" in Backward, and support dOutput and dInput
	// being the same buffer (in-place backward). Forward also supports input and output being the same buffer.
	//
	// An activation with CanBackwardFromOutput = true also has BackwardFromOutput(), which computes the same
	// gradient from the activation's *output*. Layers use it to avoid storing the pre-activation values.

	template <typename T, int Channels>
	class LeakyReLUT : public BackpropModelT<T, Channels, Channels>
	{
		public:
			// The slope is positive, so output < 0 exactly when input < 0 (barring a tiny negative input whose
			// 0.01x result flushes to -0 under FTZ, where the slope choice makes no practical difference)
			static constexpr bool CanBackwardFromOutput = true;

			void Forward(const ChannelRowSpan<T, Channels>& input, const ChannelRowSpan<T, Channels>& output) override
			{
				assert(input.GetNumCols() == output.GetNumCols());

				auto outputMap = output.GetEigenMap();
				auto inputMap = input.GetEigenMapConst();

				outputMap = inputMap.cwiseMax(inputMap * NegativeSlope);	// x is the larger one if it is positive
			}

			void Backward(const ChannelRowSpan<T, Channels>& input, const ChannelRowSpan<T, Channels>& dOutput, const ChannelRowSpan<T, Channels>& dInput) override
			{
				assert(input.GetNumCols() == dOutput.GetNumCols());
				assert(input.GetNumCols() == dInput.GetNumCols());

				auto inputMap = input.GetEigenMapConst();
				auto dOutputMap = dOutput.GetEigenMapConst();
				auto dInputMap = dInput.GetEigenMap();

				// Eigen only vectorizes select() if the comparison is typed (an array "<" gives bools)
				dInputMap = inputMap.cwiseTypedLess(T(0.0)).select(dOutputMap * NegativeSlope, dOutputMap);
			}

			void BackwardFromOutput(const ChannelRowSpan<T, Channels>& output, const ChannelRowSpan<T, Channels>& dOutput, const ChannelRowSpan<T, Channels>& dInput)
			{
				Backward(output, dOutput, dInput);	// same mask, since sign(output) == sign(input)
			}

		private:
			static constexpr T NegativeSlope = T(0.01);
	};

	// Rational tanh approximation, identical to NAM Core's fast_tanh ("Fasttanh" in .nam configs), so a model
	// trained with it matches inference exactly. Unlike LeakyReLU it has no kink, so it avoids the level-dependent
	// stepping ("zippering") a piecewise-linear network produces as distortion fades out.
	template <typename T, int Channels>
	class FastTanhT : public BackpropModelT<T, Channels, Channels>
	{
		public:
			// The derivative needs the input, so layers must keep it
			static constexpr bool CanBackwardFromOutput = false;

			// f(x) = N(x) / D(x)
			//   N = x * (A + A|x| + (B + C|x|) x^2)
			//   D = E + (E + x^2) * |x + F x |x||
			static inline T Value(const T x)
			{
				const T ax = std::abs(x);
				const T x2 = x * x;

				return (x * (A + A * ax + (B + C * ax) * x2))
					/ (E + (E + x2) * std::abs(x + F * x * ax));
			}

			void Forward(const ChannelRowSpan<T, Channels>& input, const ChannelRowSpan<T, Channels>& output) override
			{
				assert(input.GetNumCols() == output.GetNumCols());

				auto outputMap = output.GetEigenMap();
				auto inputMap = input.GetEigenMapConst();

				outputMap = inputMap.unaryExpr([](T x) { return Value(x); });
			}

			void Backward(const ChannelRowSpan<T, Channels>& input, const ChannelRowSpan<T, Channels>& dOutput, const ChannelRowSpan<T, Channels>& dInput) override
			{
				assert(input.GetNumCols() == dOutput.GetNumCols());
				assert(input.GetNumCols() == dInput.GetNumCols());

				// Since x + F x|x| = x (1 + F|x|) has the sign of x, |x + F x|x|| = |x| + F x^2, giving
				//   N' = A + 2A|x| + 3B x^2 + 4C x^2 |x|
				//   D  = E + (E + x^2) G, with G = |x| + F x^2
				//   D' = 2x G + (E + x^2)(sign(x) + 2F x)
				// N = x P, so N D' = P (x D'), and x D' doesn't need the sign: x sign(x) = |x|.
				// The sign(x) jump in D' at 0 is multiplied by N(0) = 0, so f' is continuous (f'(0) = A / E).
				//
				// These are Eigen expressions because Eigen vectorizes them itself. The compilers don't vectorize a scalar
				// function here (a loop, or binaryExpr) when dOutput and dInput are the same buffer, which is about 8x slower.
				auto x = input.GetEigenMapConst().array();
				auto dOutputArray = dOutput.GetEigenMapConst().array();
				auto dInputArray = dInput.GetEigenMap().array();

				auto ax = x.abs();
				auto x2 = x * x;

				auto p = A + A * ax + (B + C * ax) * x2;
				auto dn = A + T(2) * A * ax + T(3) * B * x2 + T(4) * C * x2 * ax;

				auto g = ax + F * x2;
				auto d = E + (E + x2) * g;
				auto xdd = T(2) * x2 * g + (E + x2) * (ax + T(2) * F * x2);

				// Coefficient-wise, so safe when dOutput and dInput alias
				dInputArray = dOutputArray * (dn * d - p * xdd) / (d * d);
			}

		private:
			static constexpr T A = T(2.45550750702956);
			static constexpr T B = T(0.893229853513558);
			static constexpr T C = T(0.821226666969744);
			static constexpr T E = T(2.44506634652299);
			static constexpr T F = T(0.814642734961073);
	};

	enum class ActivationType
	{
		LeakyReLU,
		FastTanh
	};

	// An activation chosen at run time. The choice is made once per call, not per sample: each activation has its own
	// compiled loops, called directly (not through a virtual function).
	template <typename T, int Channels>
	class ActivationT : public BackpropModelT<T, Channels, Channels>
	{
		public:
			explicit ActivationT(ActivationType type) :
				type(type)
			{
			}

			ActivationType GetType() const
			{
				return type;
			}

			// Whether BackwardFromOutput() can be used, so the pre-activation values don't have to be kept
			bool CanBackwardFromOutput() const
			{
				switch (type)
				{
					case ActivationType::FastTanh:
						return FastTanhT<T, Channels>::CanBackwardFromOutput;
					case ActivationType::LeakyReLU:
						break;
				}

				return LeakyReLUT<T, Channels>::CanBackwardFromOutput;
			}

			void Forward(const ChannelRowSpan<T, Channels>& input, const ChannelRowSpan<T, Channels>& output) override
			{
				switch (type)
				{
					case ActivationType::LeakyReLU:
						leakyReLU.Forward(input, output);
						break;
					case ActivationType::FastTanh:
						fastTanh.Forward(input, output);
						break;
				}
			}

			void Backward(const ChannelRowSpan<T, Channels>& input, const ChannelRowSpan<T, Channels>& dOutput, const ChannelRowSpan<T, Channels>& dInput) override
			{
				switch (type)
				{
					case ActivationType::LeakyReLU:
						leakyReLU.Backward(input, dOutput, dInput);
						break;
					case ActivationType::FastTanh:
						fastTanh.Backward(input, dOutput, dInput);
						break;
				}
			}

			// Only if CanBackwardFromOutput()
			void BackwardFromOutput(const ChannelRowSpan<T, Channels>& output, const ChannelRowSpan<T, Channels>& dOutput, const ChannelRowSpan<T, Channels>& dInput)
			{
				assert(CanBackwardFromOutput());

				leakyReLU.BackwardFromOutput(output, dOutput, dInput);	// the only one that can
			}

		private:
			ActivationType type;
			LeakyReLUT<T, Channels> leakyReLU;
			FastTanhT<T, Channels> fastTanh;
	};

} // namespace cpugrad
