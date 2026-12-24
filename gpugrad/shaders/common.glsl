// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// Shared by the gpugrad kernels. All memory is one storage buffer ("arena"), addressed by float offsets in push
// constants. A span's element (window, col, channel) is at offset + window * windowStride + col * channels + channel.
// Kernels that work per sample run one thread per column, with gl_WorkGroupID.y = window.

#define GROUP_SIZE 64
#define MAX_SUBGROUPS 8			// GROUP_SIZE / the smallest supported subgroup size (8)

// A kernel can define LOCAL_SIZE before including this, for a workgroup size other than GROUP_SIZE
#ifndef LOCAL_SIZE
#define LOCAL_SIZE GROUP_SIZE
#endif

layout(local_size_x = LOCAL_SIZE) in;

layout(std430, binding = 0) buffer Arena
{
	float arena[];
};

// Same as writing to arena[]. A kernel that uses the read-only views below, but not Load4() or Store4(), has to write with
// this: on Macs, MoltenVK casts all the views from the first one the kernel mentions (functions here come before main()),
// and Metal won't compile a cast from a restrict view to one that isn't.
void Store(uint offset, float value)
{
	arena[offset] = value;
}

// The arena's memory as vec4s: Load4() and Store4() read and write 4 floats at once, from an offset that is a multiple
// of 4 (kernels have VEC specialization constants for this, which the host sets only when every offset involved is)
layout(std430, binding = 0) buffer Arena4
{
	vec4 arena4[];
};

vec4 Load4(uint offset)
{
	return arena4[offset >> 2];
}

void Store4(uint offset, vec4 value)
{
	arena4[offset >> 2] = value;
}

// The arena's memory read-only and not aliased: for memory a kernel reads but doesn't write (such as weights and
// tables), so the compiler can treat those reads as constant for the kernel and needn't keep them in order with its
// stores (on AMD, weights every thread reads at the same address then load through the scalar unit; on NVIDIA, the
// read-only cache path). Only for memory no thread of the kernel writes.
layout(std430, binding = 0) readonly restrict buffer ArenaReadOnly
{
	float readOnlyArena[];
};

layout(std430, binding = 0) readonly restrict buffer ArenaReadOnly4
{
	vec4 readOnlyArena4[];
};

float LoadReadOnly(uint offset)
{
	return readOnlyArena[offset];
}

vec4 LoadReadOnly4(uint offset)
{
	return readOnlyArena4[offset >> 2];
}

// The arena's memory as uints, for tables of offsets
layout(std430, binding = 0) readonly buffer ArenaWords
{
	uint arenaWords[];
};

// Read-only data, such as the training data (GpuTrainingContext::SetData())
layout(std430, binding = 1) readonly buffer Data
{
	float data[];
};
