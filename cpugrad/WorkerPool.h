// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <barrier>
#include <cstddef>
#include <functional>
#include <memory>
#include <stop_token>
#include <thread>
#include <vector>

namespace cpugrad
{
	// A thread for each worker, pinned to the worker's core (Worker::PinThread()), that runs one task per round. Run()
	// sets the task and runs a round on all the workers, returning when they have all finished. The threads stop when
	// the pool is destroyed. The workers must outlive the pool.
	template <typename Worker>
	class WorkerPoolT
	{
		public:
			using Task = std::function<void(Worker& worker, size_t workerIndex)>;

			explicit WorkerPoolT(std::vector<std::unique_ptr<Worker>>& workers) :
				startBarrier((std::ptrdiff_t)workers.size() + 1),
				finishBarrier((std::ptrdiff_t)workers.size() + 1)
			{
				threads.reserve(workers.size());

				for (size_t w = 0; w < workers.size(); w++)
				{
					threads.emplace_back([this, &worker = *workers[w], w](std::stop_token stop)
					{
						worker.PinThread();

						while (true)
						{
							startBarrier.arrive_and_wait();

							if (stop.stop_requested())
								break;

							task(worker, w);

							finishBarrier.arrive_and_wait();
						}
					});
				}
			}

			WorkerPoolT(const WorkerPoolT&) = delete;
			WorkerPoolT& operator=(const WorkerPoolT&) = delete;

			~WorkerPoolT()
			{
				// Release the threads from their start barrier with the stop flag set, so they exit. The jthreads then
				// join as they're destroyed, before the barriers and the task (declared before them).
				for (auto& t : threads)
				{
					t.request_stop();
				}

				startBarrier.arrive_and_wait();
			}

			size_t GetNumWorkers() const
			{
				return threads.size();
			}

			// Runs the task on every worker (each on its own thread), returning when they have all finished
			void Run(Task newTask)
			{
				task = std::move(newTask);

				startBarrier.arrive_and_wait();
				finishBarrier.arrive_and_wait();
			}

		private:
			Task task;
			std::barrier<> startBarrier;
			std::barrier<> finishBarrier;
			std::vector<std::jthread> threads;
	};
}
