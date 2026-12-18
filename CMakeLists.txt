cmake_minimum_required(VERSION 3.19)

set(CMAKE_CXX_STANDARD 20)

project(cpugrad VERSION 0.0.1)

set(BUILD_NAMCORE OFF CACHE BOOL "") 
set(BUILD_RTNEURAL OFF CACHE BOOL "") 

add_subdirectory(deps/NeuralAudio NeuralAudio)

set(SOURCES
	cpugrad/ModelTrainer.h
	cpugrad/BackpropModel.h
	cpugrad/Activation.h
	cpugrad/Dense.h
	cpugrad/Conv1D.h
	cpugrad/CpuBackend.h
	cpugrad/FftConv1D.h
	cpugrad/ImpulseResponse.h
	cpugrad/PaddedWeights.h
	cpugrad/OuterProduct.h
	cpugrad/Loss.h
	cpugrad/MrStft.h
	cpugrad/Dataset.h
	cpugrad/Optimizer.h
	cpugrad/BatchBuffer.h
	cpugrad/Platform.h
	cpugrad/WorkerPool.h)

# Header-only
add_library(cpugrad INTERFACE ${SOURCES})
target_include_directories(cpugrad INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/deps/NeuralAudio/NeuralAudio)

# AudioDsp, for FFTs, comes with NeuralAudio
target_link_libraries(cpugrad INTERFACE NeuralAudio)

source_group(cpugrad FILES ${SOURCES})

# gpugrad: the GPU (Vulkan) backend. Needs the Vulkan SDK (glslc, to compile the kernels, which are built into the program).
option(CPUGRAD_GPU "Build gpugrad, the Vulkan GPU backend" OFF)

if (CPUGRAD_GPU)
	find_package(Vulkan REQUIRED COMPONENTS glslc)

	set(GPUGRAD_SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/gpugrad/shaders)
	set(GPUGRAD_SPIRV_DIR ${CMAKE_CURRENT_BINARY_DIR}/gpugrad-spirv)
	set(GPUGRAD_SHADERS activation conv_forward conv_input_grad conv_weight_grad elementwise fft_forward fft_inverse gather_windows mse_loss mrstft_frame mrstft_overlap_add reduce_partials)

	file(MAKE_DIRECTORY ${GPUGRAD_SPIRV_DIR})

	set(GPUGRAD_SPIRV)

	foreach(shader IN LISTS GPUGRAD_SHADERS)
		set(source ${GPUGRAD_SHADER_DIR}/${shader}.comp)
		set(output ${GPUGRAD_SPIRV_DIR}/${shader}.spv.inc)

		add_custom_command(
			OUTPUT ${output}
			COMMAND ${Vulkan_GLSLC_EXECUTABLE} --target-env=vulkan1.2 -O -mfmt=num -I ${GPUGRAD_SHADER_DIR} -o ${output} ${source}
			DEPENDS ${source} ${GPUGRAD_SHADER_DIR}/common.glsl ${GPUGRAD_SHADER_DIR}/fft.glsl
			COMMENT "Compiling ${shader}.comp")

		list(APPEND GPUGRAD_SPIRV ${output})
	endforeach()

	add_custom_target(gpugrad-shaders DEPENDS ${GPUGRAD_SPIRV})

	set(GPUGRAD_SOURCES
		gpugrad/GpuDevice.h
		gpugrad/GpuShaders.h
		gpugrad/GpuPipelines.h
		gpugrad/GpuSpan.h
		gpugrad/GpuArena.h
		gpugrad/GpuContext.h
		gpugrad/GpuOps.h
		gpugrad/GpuModel.h
		gpugrad/GpuConvKernels.h
		gpugrad/GpuConv1D.h
		gpugrad/GpuDense.h
		gpugrad/GpuActivation.h
		gpugrad/GpuBackend.h
		gpugrad/GpuMrStft.h
		gpugrad/GpuMiniBatchTrainer.h)

	# Header-only, like cpugrad
	add_library(gpugrad INTERFACE ${GPUGRAD_SOURCES})
	add_dependencies(gpugrad gpugrad-shaders)
	target_include_directories(gpugrad INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/gpugrad ${CMAKE_CURRENT_SOURCE_DIR}/cpugrad ${GPUGRAD_SPIRV_DIR})
	target_link_libraries(gpugrad INTERFACE cpugrad Vulkan::Vulkan)

	source_group(gpugrad FILES ${GPUGRAD_SOURCES})
endif()

add_subdirectory(cpugrad-test cpugrad-test)