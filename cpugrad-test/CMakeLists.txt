# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: MIT

# Trains small models from start to finish
add_executable(train-test TrainTest.cpp GraphTestModels.h)
target_link_libraries(train-test PRIVATE cpugrad)

# Checks FftConv1D against Conv1D, and times both
add_executable(fft-conv-test FftConvTest.cpp)
target_link_libraries(fft-conv-test PRIVATE cpugrad)

# Checks graph models: gradients against numerical ones, and which steps are fused
add_executable(graph-test GraphTest.cpp GraphTestModels.h)
target_link_libraries(graph-test PRIVATE cpugrad)

# The same models on the GPU, against the CPU
if (TARGET gpugrad)
	add_executable(gpu-graph-test GpuGraphTest.cpp GraphTestModels.h)
	target_link_libraries(gpu-graph-test PRIVATE gpugrad)
endif()

# Checks the STFT and the MR-STFT loss against Torch. With PyTorch installed, the folder to add to CMAKE_PREFIX_PATH is
# given by: python -c "import torch; print(torch.utils.cmake_prefix_path)"
find_package(Torch QUIET)

if (Torch_FOUND)
	message(STATUS "cpugrad: Torch found, building stft-torch-test")

	add_executable(stft-torch-test StftTorchTest.cpp Torch.h)
	target_link_libraries(stft-torch-test PRIVATE cpugrad ${TORCH_LIBRARIES})

	if (MSVC)
		file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")

		add_custom_command(TARGET stft-torch-test POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:stft-torch-test>)
	endif()
else()
	message(STATUS "cpugrad: Torch not found, not building stft-torch-test")
endif()
