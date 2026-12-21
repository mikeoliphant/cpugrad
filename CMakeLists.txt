# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.19)

set(CMAKE_CXX_STANDARD 20)

project(cpugrad VERSION 0.0.1)

# Only by default when cpugrad is built on its own, not as part of another project
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
	set(CPUGRAD_TOP_LEVEL ON)
else()
	set(CPUGRAD_TOP_LEVEL OFF)
endif()

option(CPUGRAD_BUILD_TESTS "Build the cpugrad test programs" ${CPUGRAD_TOP_LEVEL})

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
	cpugrad/Graph.h
	cpugrad/GraphStep.h
	cpugrad/GraphFusion.h
	cpugrad/GraphPlan.h
	cpugrad/GraphOps.h
	cpugrad/GraphModel.h
	cpugrad/GraphCpu.h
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
target_compile_features(cpugrad INTERFACE cxx_std_20)

# cpugrad's own folder has to come first: NeuralAudio has headers with the same names (Dense.h, Conv1D.h, Activation.h)
target_include_directories(cpugrad INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/cpugrad ${CMAKE_CURRENT_SOURCE_DIR}/deps/NeuralAudio/NeuralAudio)

# AudioDsp, for FFTs, comes with NeuralAudio
target_link_libraries(cpugrad INTERFACE NeuralAudio)

source_group(cpugrad FILES ${SOURCES})

# gpugrad: the GPU (Vulkan) backend. Needs the Vulkan SDK (glslc, to compile the kernels, which are built into the
# program). AUTO builds it when the SDK is found (on Windows, with the VULKAN_SDK environment variable set); ON makes a
# missing SDK an error. Whether it was built: if (TARGET gpugrad).
#
# macOS: Vulkan runs on MoltenVK, from LunarG's macOS Vulkan SDK. Before configuring, run the SDK's setup-env.sh (it
# sets VULKAN_SDK and puts glslc on the path). At run time the program uses libMoltenVK.dylib from its own folder if it's
# there (copy it from the SDK's lib folder to ship it), otherwise an installed Vulkan loader or MoltenVK (see
# gpugrad/GpuVulkan.h).
set(CPUGRAD_GPU AUTO CACHE STRING "Build gpugrad, the Vulkan GPU backend: AUTO (when the Vulkan SDK is found), ON or OFF")
set_property(CACHE CPUGRAD_GPU PROPERTY STRINGS AUTO ON OFF)

set(GPUGRAD_BUILD OFF)

if (CPUGRAD_GPU STREQUAL "AUTO")
	find_package(Vulkan QUIET COMPONENTS glslc)

	if (Vulkan_FOUND)
		set(GPUGRAD_BUILD ON)

		message(STATUS "cpugrad: Vulkan SDK found, building the GPU backend")
	else()
		message(STATUS "cpugrad: no Vulkan SDK (with glslc) found, building without the GPU backend")
	endif()
elseif (CPUGRAD_GPU)
	find_package(Vulkan REQUIRED COMPONENTS glslc)

	set(GPUGRAD_BUILD ON)
endif()

if (GPUGRAD_BUILD)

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
			DEPENDS ${source} ${GPUGRAD_SHADER_DIR}/common.glsl ${GPUGRAD_SHADER_DIR}/weights.glsl ${GPUGRAD_SHADER_DIR}/fft.glsl
			COMMENT "Compiling ${shader}.comp")

		list(APPEND GPUGRAD_SPIRV ${output})
	endforeach()

	add_custom_target(gpugrad-shaders DEPENDS ${GPUGRAD_SPIRV})

	set(GPUGRAD_SOURCES
		gpugrad/GpuVulkan.h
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
		gpugrad/GpuGraph.h
		gpugrad/GpuMrStft.h
		gpugrad/GpuMiniBatchTrainer.h)

	# Header-only, like cpugrad
	add_library(gpugrad INTERFACE ${GPUGRAD_SOURCES})
	add_dependencies(gpugrad gpugrad-shaders)
	target_include_directories(gpugrad INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/gpugrad ${CMAKE_CURRENT_SOURCE_DIR}/cpugrad ${GPUGRAD_SPIRV_DIR})
	target_link_libraries(gpugrad INTERFACE cpugrad)

	# The Vulkan loader is only needed when the GPU is first used, so a program built with gpugrad still starts (and
	# trains on the CPU) on a machine without one: GpuDevice loads it first (LoadVulkan, in GpuVulkan.h), and throws if
	# it's missing. Windows delay-loads it; Linux and macOS open it at run time (dlopen), so it isn't linked at all.
	if ((CMAKE_SYSTEM_NAME STREQUAL "Linux") OR APPLE)
		target_include_directories(gpugrad INTERFACE ${Vulkan_INCLUDE_DIRS})
		target_link_libraries(gpugrad INTERFACE ${CMAKE_DL_LIBS})
	else()
		target_link_libraries(gpugrad INTERFACE Vulkan::Vulkan)
	endif()

	if (MSVC)
		target_link_options(gpugrad INTERFACE /DELAYLOAD:vulkan-1.dll)
		target_link_libraries(gpugrad INTERFACE delayimp)
	endif()

	source_group(gpugrad FILES ${GPUGRAD_SOURCES})
endif()

if (CPUGRAD_BUILD_TESTS)
	add_subdirectory(cpugrad-test cpugrad-test)
endif()