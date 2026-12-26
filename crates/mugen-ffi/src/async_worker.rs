#![forbid(unsafe_code)]

//! Double-buffered asynchronous background eviction & prefetch worker.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use mugen_core::manifest::crc32c;
use mugen_core::quant::quantize_tensor;
use mugen_core::types::{PageId, QuantType, TokenId};

#[derive(Debug, Clone)]
pub enum AsyncJob {
    FlushEvictedPage {
        page_id: PageId,
        quant: QuantType,
        raw_k_pre: Vec<f32>,
        raw_v: Vec<f32>,
        tokens: Vec<TokenId>,
    },
    PrefetchPages {
        page_ids: Vec<PageId>,
    },
}

#[derive(Debug, Clone)]
pub struct FlushedPageArtifact {
    pub page_id: PageId,
    pub quantized_bytes: Vec<u8>,
    pub payload_crc32c: u32,
    pub tokens: Vec<TokenId>,
}

struct WorkerShared {
    queue: VecDeque<AsyncJob>,
    in_flight: usize,
    shutdown: bool,
    max_queue: usize,
    flushed: HashMap<PageId, FlushedPageArtifact>,
    prefetched_ready: Vec<PageId>,
    failed_jobs: usize,
    last_error: Option<(PageId, String)>,
}

pub struct AsyncPagingWorker {
    state: Arc<(Mutex<WorkerShared>, Condvar, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncPagingWorker {
    #[must_use]
    pub fn new(max_queue: usize) -> Self {
        let cap = max_queue.max(1);
        let state = Arc::new((
            Mutex::new(WorkerShared {
                queue: VecDeque::with_capacity(cap),
                in_flight: 0,
                shutdown: false,
                max_queue: cap,
                flushed: HashMap::new(),
                prefetched_ready: Vec::new(),
                failed_jobs: 0,
                last_error: None,
            }),
            Condvar::new(),
            Condvar::new(),
        ));

        let worker_state = Arc::clone(&state);
        let handle = thread::spawn(move || {
            let (lock, cv_work, cv_space_or_idle) = &*worker_state;
            loop {
                let job = {
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while guard.queue.is_empty() && !guard.shutdown {
                        guard = cv_work.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    if guard.queue.is_empty() && guard.shutdown {
                        break;
                    }
                    let popped = guard.queue.pop_front();
                    if popped.is_some() {
                        guard.in_flight += 1;
                        cv_space_or_idle.notify_all();
                    }
                    popped
                };

                if let Some(job) = job {
                    match job {
                        AsyncJob::FlushEvictedPage {
                            page_id,
                            quant,
                            raw_k_pre,
                            raw_v,
                            tokens,
                        } => {
                            let mut combined = Vec::with_capacity(raw_k_pre.len() + raw_v.len());
                            combined.extend_from_slice(&raw_k_pre);
                            combined.extend_from_slice(&raw_v);
                            match quantize_tensor(&combined, quant) {
                                Ok(q_bytes) => {
                                    let crc = crc32c(&q_bytes);
                                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                                    guard.flushed.insert(
                                        page_id,
                                        FlushedPageArtifact {
                                            page_id,
                                            quantized_bytes: q_bytes,
                                            payload_crc32c: crc,
                                            tokens,
                                        },
                                    );
                                    guard.in_flight -= 1;
                                    cv_space_or_idle.notify_all();
                                }
                                Err(err) => {
                                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                                    guard.failed_jobs += 1;
                                    guard.last_error = Some((page_id, err.to_string()));
                                    guard.in_flight -= 1;
                                    cv_space_or_idle.notify_all();
                                }
                            }
                        }
                        AsyncJob::PrefetchPages { page_ids } => {
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            let ready: Vec<PageId> = page_ids
                                .into_iter()
                                .filter(|id| guard.flushed.contains_key(id))
                                .collect();
                            for pid in ready {
                                if !guard.prefetched_ready.contains(&pid) {
                                    guard.prefetched_ready.push(pid);
                                }
                            }
                            guard.in_flight -= 1;
                            cv_space_or_idle.notify_all();
                        }
                    }
                }
            }
        });

        Self {
            state,
            handle: Some(handle),
        }
    }

    pub fn submit(&self, job: AsyncJob) {
        let (lock, cv_work, cv_space) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.queue.len() >= guard.max_queue && !guard.shutdown {
            guard = cv_space.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        if !guard.shutdown {
            guard.queue.push_back(job);
            cv_work.notify_one();
        }
    }

    pub fn flush_barrier(&self) {
        let (lock, _, cv_idle) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.queue.is_empty() || guard.in_flight > 0 {
            guard = cv_idle.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[must_use]
    pub fn flushed_count(&self) -> usize {
        let (lock, _, _) = &*self.state;
        lock.lock().unwrap_or_else(|e| e.into_inner()).flushed.len()
    }

    #[must_use]
    pub fn failed_count(&self) -> usize {
        let (lock, _, _) = &*self.state;
        lock.lock().unwrap_or_else(|e| e.into_inner()).failed_jobs
    }

    #[must_use]
    pub fn take_last_error(&self) -> Option<(PageId, String)> {
        let (lock, _, _) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.last_error.take()
    }

    #[must_use]
    pub fn take_prefetched_ready(&self) -> Vec<PageId> {
        let (lock, _, _) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut guard.prefetched_ready)
    }
}

impl Drop for AsyncPagingWorker {
    fn drop(&mut self) {
        let (lock, cv_work, _) = &*self.state;
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            cv_work.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_producer_stress_and_error_accounting() {
        let worker = Arc::new(AsyncPagingWorker::new(8));
        let mut producers = Vec::new();

        for t in 0..4u64 {
            let w = Arc::clone(&worker);
            producers.push(thread::spawn(move || {
                for i in 0..25u64 {
                    let page_id = t * 100 + i;
                    w.submit(AsyncJob::FlushEvictedPage {
                        page_id,
                        quant: QuantType::Q4_0,
                        raw_k_pre: vec![0.25f32; 64],
                        raw_v: vec![-0.5f32; 64],
                        tokens: vec![page_id as u32; 4],
                    });
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }

        // Falsification F07: outlier / non-finite quantization failure is tracked instead of silently swallowed
        worker.submit(AsyncJob::FlushEvictedPage {
            page_id: 7777,
            quant: QuantType::Q4_0,
            raw_k_pre: vec![500_000.0_f32; 32],
            raw_v: vec![0.0_f32; 32],
            tokens: vec![1, 2],
        });

        worker.flush_barrier();
        assert_eq!(worker.flushed_count(), 100);
        assert_eq!(worker.failed_count(), 1);
        let (failed_pid, _) = worker.take_last_error().expect("error recorded");
        assert_eq!(failed_pid, 7777);

        worker.submit(AsyncJob::PrefetchPages {
            page_ids: vec![0, 105, 7777, 9999],
        });
        worker.flush_barrier();
        assert_eq!(worker.take_prefetched_ready(), vec![0, 105]);
    }
}
