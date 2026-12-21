# cpugrad

cpugrad is a c++ machine learning library focused on high performance training on both CPU and GPU.

It is currently very much a work in progress. Currently it is mostly targeting time series data (ie: audio samples).

Features so far:

- Self-contained with minimal dependencies
- Dense layers
- Causal 1D convolution layers
- Threaded mini-batching
- MSE, ESR, an MR-STFT loss
- "Adam" optimizer
- Arena-based memory buffer allocation

Models can be written in two ways:

- **As a graph** (new and experimental): only the forward pass is written, by connecting modules. The backward pass and the memory buffers are worked out automatically, and on the GPU, so is which steps to fuse into one kernel. The same code runs on the CPU and the GPU. For example, the forward pass of a WaveNet:

  ```cpp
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

      return headConv(head) * 0.1f;
  }
  ```

  [GraphTestModels.h](https://github.com/mikeoliphant/cpugrad/blob/main/cpugrad-test/GraphTestModels.h) has complete models, including one that adds its own operation.

- **By hand**, with an explicit backward pass.

The goal is for this library to be general purpose. At this early stage, though, there are likely many things that are hard-coded to fit my specific needs when they should be configurable.

Some simple test networks are provided in the [cpugrad-test](https://github.com/mikeoliphant/cpugrad/tree/main/cpugrad-test) folder. For a more complex example, see [nam-cpu-trainer, my CPU/GPU trainer for neural amp modeler](https://github.com/mikeoliphant/nam-cpu-trainer).
