// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

// A complex FFT of size M (a power of 2, at most MAX_FFT_M) in shared memory, by one workgroup: radix-2 Stockham, so
// the result is in natural order. The twiddle factors come from a table in the arena: TABLE_N complex values
// exp(-2 pi i j / TABLE_N), computed in double on the CPU and rounded once, which keeps float FFT error low.
//
// Include after common.glsl, with M, TABLE_N and "uint twiddleTable" (the table's arena offset) defined. The arrays
// have room for M + 1 values, so a kernel can keep a real FFT's N / 2 + 1 bins in one.

#define MAX_FFT_M 1024

shared vec2 fftA[MAX_FFT_M + 1];
shared vec2 fftB[MAX_FFT_M + 1];

vec2 ComplexMul(vec2 a, vec2 b)
{
	return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// exp(-2 pi i index / TABLE_N)
vec2 Twiddle(uint index)
{
	return vec2(arena[twiddleTable + 2 * index], arena[twiddleTable + 2 * index + 1]);
}

// Transforms fftA in place (the passes alternate between fftA and fftB; an odd number ends with a copy back). Starts
// and ends with a barrier, so fftA can be written before and read after.
void ComplexFft()
{
	const uint lane = gl_LocalInvocationIndex;
	const uint half_ = M / 2;

	barrier();

	bool inA = true;

	for (uint ns = 1; ns < M; ns *= 2)
	{
		for (uint j = lane; j < half_; j += LOCAL_SIZE)
		{
			vec2 v0 = inA ? fftA[j] : fftB[j];
			vec2 v1 = inA ? fftA[j + half_] : fftB[j + half_];

			const uint k = j & (ns - 1);

			v1 = ComplexMul(v1, Twiddle(k * (TABLE_N / (2 * ns))));

			const uint d = ((j - k) * 2) + k;	// (j / ns) * 2 ns + k

			if (inA)
			{
				fftB[d] = v0 + v1;
				fftB[d + ns] = v0 - v1;
			}
			else
			{
				fftA[d] = v0 + v1;
				fftA[d + ns] = v0 - v1;
			}
		}

		inA = !inA;

		barrier();
	}

	if (!inA)
	{
		for (uint n = lane; n < M; n += LOCAL_SIZE)
			fftA[n] = fftB[n];

		barrier();
	}
}
