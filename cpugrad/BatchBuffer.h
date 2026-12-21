// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <memory_resource>
#include <stdexcept>
#include <vector>

#include "ChannelBuffer.h"

using namespace NeuralAudio;

namespace cpugrad
{
    template <typename T>
    class BatchBufferArenaT
    {
	    public:
		    // BufferT is usually T, but doesn't have to be (FftConv1DBackpropT's spectra are complex)
		    template <int Channels, typename BufferT>
            void GetBuffer(ChannelBufferDynamic<BufferT, Channels>& buf, size_t numCols)
		    {
                if (buf.GetNumCols() == 0)
                    buf = ChannelBufferDynamic<BufferT, Channels>(static_cast<BufferT*>(stepArena.allocate(Channels * numCols * sizeof(BufferT), CHANNEL_BUFFER_ALIGN)), numCols);
		    }

            // Scratch buffers are a stack: they have to be freed in the reverse order. Each place in the stack keeps its
            // memory, and gets a bigger piece if a buffer doesn't fit. The arena can't free the old piece, but training uses
            // the same buffers for every batch, so that only happens during the first one.
            template <int Channels>
            ChannelBufferDynamic<T, Channels> GetScratchBuffer(size_t numCols)
            {
                //ChannelBufferDynamic<T, Channels> buf(static_cast<T*>(scratchPool.allocate(Channels * numCols * sizeof(T), CHANNEL_BUFFER_ALIGN)), numCols);

                const size_t size = Channels * numCols;

                if (scratchIndex == scratchPool.size())
                    scratchPool.emplace_back();

                ScratchSlot& slot = scratchPool[scratchIndex];

                if ((slot.Data == nullptr) || (slot.Size < size))
                {
                    slot.Data = static_cast<T*>(stepArena.allocate(size * sizeof(T), CHANNEL_BUFFER_ALIGN));
                    slot.Size = size;
                }

                scratchIndex++;

                ChannelBufferDynamic<T, Channels> buf(slot.Data, numCols);

                return buf;
            }

            template <int Channels>
            void FreeScratchBuffer(ChannelBufferDynamic<T, Channels>& buf)
            {
                //scratchPool.deallocate(buf.GetData(), buf.GetSize() * sizeof(T), CHANNEL_BUFFER_ALIGN);
                
                if (scratchIndex == 0)
                    throw std::runtime_error("Tried to free too many scratch buffers");

                if (buf.GetDataConst() != scratchPool[scratchIndex - 1].Data)
                    throw std::runtime_error("Freed a scratch buffer that was not top of the stack");

                scratchIndex--;
            }

	    private:
            struct ScratchSlot
            {
                T* Data = nullptr;
                size_t Size = 0;
            };

            std::pmr::monotonic_buffer_resource stepArena;
            //std::pmr::unsynchronized_pool_resource scratchPool;
            std::vector<ScratchSlot> scratchPool;
            size_t scratchIndex = 0;
    };
}