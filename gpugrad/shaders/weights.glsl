// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// The convolution kernels' weights, read from the arena or (with UNIFORM_WEIGHTS) from uniform buffers bound to the same
// memory, starting at the kernel's weights (GpuTrainingContext::BindUniformWeights()). Include after common.glsl, and
// after declaring the UNIFORM_WEIGHTS specialization constant. Offsets are from the start of the weights, whose place
// in the arena is only used without UNIFORM_WEIGHTS: with it, offsets known when the kernel is compiled stay constants.

#define UNIFORM_WEIGHT_VECS 1024	// MaxUniformWeights / 4 in GpuPipelines.h

layout(std140, set = 1, binding = 0) uniform UniformWeights
{
	vec4 uniformWeights[UNIFORM_WEIGHT_VECS];
};

layout(std140, set = 1, binding = 1) uniform UniformMixWeights
{
	vec4 uniformMixWeights[UNIFORM_WEIGHT_VECS];
};

float LoadWeight(uint arenaOffset, uint offset)
{
	return UNIFORM_WEIGHTS ? uniformWeights[offset >> 2][offset & 3] : LoadReadOnly(arenaOffset + offset);
}

// 4 weights at once, from an offset that is a multiple of 4
vec4 LoadWeight4(uint arenaOffset, uint offset)
{
	return UNIFORM_WEIGHTS ? uniformWeights[offset >> 2] : LoadReadOnly4(arenaOffset + offset);
}

float LoadMixWeight(uint arenaOffset, uint offset)
{
	return UNIFORM_WEIGHTS ? uniformMixWeights[offset >> 2][offset & 3] : LoadReadOnly(arenaOffset + offset);
}

vec4 LoadMixWeight4(uint arenaOffset, uint offset)
{
	return UNIFORM_WEIGHTS ? uniformMixWeights[offset >> 2] : LoadReadOnly4(arenaOffset + offset);
}
