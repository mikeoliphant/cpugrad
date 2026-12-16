cmake_minimum_required(VERSION 3.19)

set(CMAKE_CXX_STANDARD 20)

project(cpugrad VERSION 0.0.1)

set(BUILD_NAMCORE OFF CACHE BOOL "") 
set(BUILD_RTNEURAL OFF CACHE BOOL "") 

add_subdirectory(deps/NeuralAudio NeuralAudio)

# FFTs (MR-STFT). Skipped if the including project has already added AudioDsp.
if (NOT TARGET AudioDsp)
	add_subdirectory(deps/AudioDsp AudioDsp)
endif()

set(SOURCES
	cpugrad/ModelTrainer.h
	cpugrad/BackpropModel.h
	cpugrad/Activation.h
	cpugrad/Dense.h
	cpugrad/Conv1D.h
	cpugrad/FftConv1D.h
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

target_link_libraries(cpugrad INTERFACE NeuralAudio AudioDsp)

source_group(cpugrad FILES ${SOURCES})

add_subdirectory(cpugrad-test cpugrad-test)