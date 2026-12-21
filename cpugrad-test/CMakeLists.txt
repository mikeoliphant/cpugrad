# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: MIT

add_executable(cpugrad-test Test.cpp Torch.h Tests.h)

find_package(Torch QUIET)

if(Torch_FOUND)
	message(STATUS "Found Torch")
	add_definitions(-DHAVE_TORCH)
	target_link_libraries(cpugrad-test PUBLIC "${TORCH_LIBRARIES}")

	if(MSVC)
	  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
	  add_custom_command(TARGET cpugrad-test POST_BUILD
		COMMAND ${CMAKE_COMMAND} -E copy_if_different
		${TORCH_DLLS}
		$<TARGET_FILE_DIR:cpugrad-test>
	  )
endif()

else()
	message(STATUS "Torch not found")
endif()

target_link_libraries(cpugrad-test PUBLIC cpugrad)
target_include_directories(cpugrad-test PUBLIC ../cpugrad)
target_include_directories(cpugrad-test PUBLIC ../deps/NeuralAudio/NeuralAudio)

# Checks FftConv1D against Conv1D, and times both
add_executable(fft-conv-test FftConvTest.cpp)
target_link_libraries(fft-conv-test PRIVATE cpugrad)
target_include_directories(fft-conv-test PRIVATE ../cpugrad)

# Checks graph models: gradients against numerical ones, and which steps are fused
add_executable(graph-test GraphTest.cpp GraphTestModels.h)
target_link_libraries(graph-test PRIVATE cpugrad)
target_include_directories(graph-test PRIVATE ../cpugrad)

# The same models on the GPU, against the CPU
if (TARGET gpugrad)
	add_executable(gpu-graph-test GpuGraphTest.cpp GraphTestModels.h)
	target_link_libraries(gpu-graph-test PRIVATE gpugrad)
endif()
