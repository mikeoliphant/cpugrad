// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// The kernels' SPIR-V, built into the program. The .spv.inc files are made from shaders/*.comp by the build (glslc's
// "-mfmt=num" output: the words as a list of numbers).

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>

namespace gpugrad
{
	struct ShaderCode
	{
		const uint32_t* words;
		size_t numWords;
	};

	namespace spirv
	{
		inline constexpr uint32_t activation[] = {
#include "activation.spv.inc"
		};

		inline constexpr uint32_t conv_forward[] = {
#include "conv_forward.spv.inc"
		};

		inline constexpr uint32_t conv_input_grad[] = {
#include "conv_input_grad.spv.inc"
		};

		inline constexpr uint32_t conv_weight_grad[] = {
#include "conv_weight_grad.spv.inc"
		};

		inline constexpr uint32_t fft_forward[] = {
#include "fft_forward.spv.inc"
		};

		inline constexpr uint32_t fft_inverse[] = {
#include "fft_inverse.spv.inc"
		};

		inline constexpr uint32_t gather_windows[] = {
#include "gather_windows.spv.inc"
		};

		inline constexpr uint32_t mse_loss[] = {
#include "mse_loss.spv.inc"
		};

		inline constexpr uint32_t elementwise[] = {
#include "elementwise.spv.inc"
		};

		inline constexpr uint32_t mrstft_frame[] = {
#include "mrstft_frame.spv.inc"
		};

		inline constexpr uint32_t mrstft_overlap_add[] = {
#include "mrstft_overlap_add.spv.inc"
		};

		inline constexpr uint32_t reduce_partials[] = {
#include "reduce_partials.spv.inc"
		};
	}

	inline ShaderCode GetShaderCode(const std::string& name)
	{
#define GPUGRAD_SHADER(shader) if (name == #shader) return { spirv::shader, std::size(spirv::shader) };

		GPUGRAD_SHADER(activation)
		GPUGRAD_SHADER(conv_forward)
		GPUGRAD_SHADER(conv_input_grad)
		GPUGRAD_SHADER(conv_weight_grad)
		GPUGRAD_SHADER(elementwise)
		GPUGRAD_SHADER(fft_forward)
		GPUGRAD_SHADER(fft_inverse)
		GPUGRAD_SHADER(gather_windows)
		GPUGRAD_SHADER(mse_loss)
		GPUGRAD_SHADER(mrstft_frame)
		GPUGRAD_SHADER(mrstft_overlap_add)
		GPUGRAD_SHADER(reduce_partials)

#undef GPUGRAD_SHADER

		throw std::runtime_error("No GPU kernel named " + name);
	}
}
