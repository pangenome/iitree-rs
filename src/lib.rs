//! # iitree-rs: Implicit Augmented Interval Tree
//!
//! A Rust implementation of the IAITree algorithm (cgranges) with memory-mapped disk storage.
//!
//! ## Algorithm
//!
//! Intervals are stored in a sorted flat array **on disk** via memory mapping, interpreted as
//! an implicit complete binary tree. Each node stores the maximum end position in its subtree
//! for efficient pruning during queries.
//!
//! ## Storage Model (matches C++ mmmulti::iitree exactly)
//!
//! 1. **Writer phase**: Intervals written to disk file via concurrent queue
//! 2. **Index phase**: File memory-mapped as writable, sorted and augmented in-place
//! 3. **Query phase**: File memory-mapped as read-only for zero-copy queries
//!
//! This matches the C++ implementation's behavior of storing ALL data on disk.
//!
//! ## Complexity
//!
//! - **Space:** O(n) on disk - exactly 32 bytes per interval (for u64/u64 types)
//! - **Query:** O(log n + k) where k = number of results
//! - **Build:** O(n log n) - parallel sort + O(n) augmentation
//!
//! ## References
//!
//! Based on cgranges by Heng Li: https://github.com/lh3/cgranges
//! C++ implementation: https://github.com/ekg/mmmulti

use std::fs::{File, OpenOptions};
use std::io::{self, Write as IoWrite};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use crossbeam::queue::ArrayQueue;
use memmap2::{Mmap, MmapMut};

/// An interval with start, end, and associated data.
///
/// The `max` field is computed during indexing and stores the maximum
/// end position in the subtree rooted at this interval (when viewed as
/// a node in the implicit binary tree).
///
/// **IMPORTANT**: This struct must have #[repr(C)] to ensure consistent
/// layout when memory-mapping from disk.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval<S, T> {
    /// Start position (inclusive)
    pub st: S,
    /// End position (exclusive)
    pub en: S,
    /// Maximum end position in subtree (computed during indexing)
    pub max: S,
    /// Associated data
    pub data: T,
}

impl<S: Copy, T: Copy> Interval<S, T> {
    /// Create a new interval. The `max` field is initially set to `en`.
    pub fn new(st: S, en: S, data: T) -> Self {
        Interval {
            st,
            en,
            max: en,
            data,
        }
    }
}

/// Implicit Augmented Interval Tree with disk-backed storage
///
/// Stores intervals in a memory-mapped file on disk. All operations
/// (sorting, indexing, querying) work directly on the disk-backed data.
///
/// This matches the C++ mmmulti::iitree storage model exactly.
pub struct IITree<S, T> {
    filename: PathBuf,
    writer_file: Option<File>,
    writer_queue: Option<Arc<ArrayQueue<Interval<S, T>>>>,
    writer_thread: Option<thread::JoinHandle<io::Result<()>>>,
    work_todo: Arc<AtomicBool>,
    reader_mmap: Option<Mmap>,
    n_records: usize,
    max_level: usize,
    indexed: bool,
    _phantom: PhantomData<(S, T)>,
}

impl<S, T> IITree<S, T>
where
    S: Ord + Copy + Default + Send + Sync + 'static,
    T: Copy + Default + Send + Sync + 'static,
{
    /// Create a new interval tree backed by the given file
    ///
    /// The file will be created if it doesn't exist, or truncated if it does.
    pub fn new<P: AsRef<Path>>(filename: P) -> io::Result<Self> {
        let filename = filename.as_ref().to_path_buf();

        // Remove existing file if present
        if filename.exists() {
            std::fs::remove_file(&filename)?;
        }

        Ok(IITree {
            filename,
            writer_file: None,
            writer_queue: None,
            writer_thread: None,
            work_todo: Arc::new(AtomicBool::new(false)),
            reader_mmap: None,
            n_records: 0,
            max_level: 0,
            indexed: false,
            _phantom: PhantomData,
        })
    }

    /// Open writer for concurrent interval additions
    ///
    /// After calling this, use `add()` to queue intervals for writing.
    /// Intervals are written to disk by a background thread.
    pub fn open_writer(&mut self) -> io::Result<()> {
        if self.work_todo.load(Ordering::Relaxed) {
            return Ok(()); // Already open
        }

        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.filename)?;

        self.writer_file = Some(file);

        // Create queue (size matches C++: 2 << 16 = 131072)
        let queue = Arc::new(ArrayQueue::new(131072));
        self.writer_queue = Some(queue.clone());

        let filename = self.filename.clone();
        let work_todo = self.work_todo.clone();
        work_todo.store(true, Ordering::Relaxed);

        // Spawn writer thread
        let handle = thread::spawn(move || -> io::Result<()> {
            let mut file = OpenOptions::new()
                .create(false)
                .append(true)
                .open(&filename)?;

            while work_todo.load(Ordering::Relaxed) || !queue.is_empty() {
                if let Some(interval) = queue.pop() {
                    // Write interval as raw bytes
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &interval as *const Interval<S, T> as *const u8,
                            std::mem::size_of::<Interval<S, T>>(),
                        )
                    };
                    file.write_all(bytes)?;

                    // Drain more if available
                    while let Some(interval) = queue.pop() {
                        let bytes = unsafe {
                            std::slice::from_raw_parts(
                                &interval as *const Interval<S, T> as *const u8,
                                std::mem::size_of::<Interval<S, T>>(),
                            )
                        };
                        file.write_all(bytes)?;
                    }
                    file.flush()?;
                } else {
                    thread::sleep(Duration::from_nanos(1));
                }
            }

            file.flush()?;
            Ok(())
        });

        self.writer_thread = Some(handle);
        Ok(())
    }

    /// Add an interval to the tree (writer must be open)
    ///
    /// Intervals are queued and written to disk by the background writer thread.
    pub fn add(&mut self, start: S, end: S, data: T) -> io::Result<()> {
        let queue = self.writer_queue.as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::Other, "Writer not open"))?;

        let interval = Interval::new(start, end, data);

        // Try to push, spin if full
        while queue.push(interval).is_err() {
            thread::sleep(Duration::from_micros(1));
        }

        self.indexed = false;
        Ok(())
    }

    /// Close the writer and wait for all intervals to be written to disk
    pub fn close_writer(&mut self) -> io::Result<()> {
        if !self.work_todo.load(Ordering::Relaxed) {
            return Ok(()); // Already closed
        }

        self.work_todo.store(false, Ordering::Relaxed);

        // Wait for queue to drain
        while let Some(queue) = &self.writer_queue {
            if queue.is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }

        // Join writer thread
        if let Some(handle) = self.writer_thread.take() {
            handle.join().map_err(|_| {
                io::Error::new(io::ErrorKind::Other, "Writer thread panicked")
            })??;
        }

        self.writer_file = None;
        self.writer_queue = None;

        Ok(())
    }

    /// Sort intervals and build the augmented tree structure
    ///
    /// This must be called after adding intervals and before performing queries.
    /// Sorts in-place on the memory-mapped file.
    pub fn index(&mut self) -> io::Result<()> {
        self.close_writer()?;
        self.sort()?;
        self.open_reader()?;
        self.n_records = self.record_count();
        self.close_reader();
        self.max_level = self.index_core()?;
        self.open_reader()?;
        self.indexed = true;
        Ok(())
    }

    /// Open the file for reading via memory mapping
    fn open_reader(&mut self) -> io::Result<()> {
        if self.reader_mmap.is_some() {
            return Ok(()); // Already open
        }

        let file = File::open(&self.filename)?;
        let mmap = unsafe { Mmap::map(&file)? };

        // Set memory advice for sequential access
        #[cfg(unix)]
        unsafe {
            libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_WILLNEED | libc::MADV_SEQUENTIAL,
            );
        }

        self.reader_mmap = Some(mmap);
        Ok(())
    }

    /// Close the reader memory map
    fn close_reader(&mut self) {
        self.reader_mmap = None;
    }

    /// Get number of records from file size
    fn record_count(&self) -> usize {
        self.reader_mmap.as_ref()
            .map(|mmap| mmap.len() / std::mem::size_of::<Interval<S, T>>())
            .unwrap_or(0)
    }

    /// Sort intervals by start position, then by end position
    ///
    /// Sorts in-place on the memory-mapped file using parallel sorting.
    fn sort(&mut self) -> io::Result<()> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.filename)?;

        let mut mmap = unsafe { MmapMut::map_mut(&file)? };

        // Cast to slice of intervals
        let intervals = unsafe {
            std::slice::from_raw_parts_mut(
                mmap.as_mut_ptr() as *mut Interval<S, T>,
                mmap.len() / std::mem::size_of::<Interval<S, T>>(),
            )
        };

        // Parallel sort (matches C++ ips4o)
        use rayon::slice::ParallelSliceMut;
        intervals.par_sort_unstable_by(|a, b| {
            a.st.cmp(&b.st).then_with(|| a.en.cmp(&b.en))
        });

        mmap.flush()?;
        Ok(())
    }

    /// Core indexing algorithm: build augmented tree by computing max values
    ///
    /// This is a direct port of the C++ index_core() function from mmiitree.hpp lines 92-118.
    /// Operates in-place on the memory-mapped file.
    ///
    /// Returns the maximum level of the tree, or 0 if empty.
    fn index_core(&mut self) -> io::Result<usize> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.filename)?;

        let mut mmap = unsafe { MmapMut::map_mut(&file)? };

        let n = mmap.len() / std::mem::size_of::<Interval<S, T>>();
        if n == 0 {
            return Ok(0);
        }

        // Cast to slice of intervals
        let a = unsafe {
            std::slice::from_raw_parts_mut(
                mmap.as_mut_ptr() as *mut Interval<S, T>,
                n,
            )
        };

        // Initialize leaves (level 0) - every other node starting from 0
        let mut last_i = 0;
        let mut last = a[0].en;
        for i in (0..n).step_by(2) {
            last_i = i;
            a[i].max = a[i].en;
            last = a[i].max;
        }

        // Process internal nodes bottom-up
        let mut k = 1;
        while (1usize << k) <= n {
            let x = 1usize << (k - 1);
            let i0 = (x << 1) - 1; // First node at this level
            let step = x << 2;

            // Traverse all nodes at level k
            let mut i = i0;
            while i < n {
                // max value of left child
                let el = a[i - x].max;

                // max value of right child (may not exist)
                let er = if i + x < n { a[i + x].max } else { last };

                // Compute max for this node
                let mut e = a[i].en;
                e = if e > el { e } else { el };
                e = if e > er { e } else { er };
                a[i].max = e;

                i += step;
            }

            // Update last_i to point to parent of original last_i
            last_i = if (last_i >> k) & 1 != 0 {
                last_i - x
            } else {
                last_i + x
            };

            // Update last if needed
            if last_i < n && a[last_i].max > last {
                last = a[last_i].max;
            }

            k += 1;
        }

        mmap.flush()?;
        Ok(k - 1) // Return max level
    }

    /// Find all intervals overlapping [st, en)
    ///
    /// Calls the provided function for each overlapping interval.
    /// The callback receives: (index, start, end, data)
    ///
    /// This is a direct port of the C++ overlap() function from mmiitree.hpp lines 400-423.
    pub fn overlap<F>(&self, st: S, en: S, mut func: F) -> io::Result<()>
    where
        F: FnMut(usize, S, S, T),
    {
        if !self.indexed {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "Must call index() before querying",
            ));
        }

        let mmap = self.reader_mmap.as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::Other, "Reader not open"))?;

        let n = self.n_records;
        if n == 0 {
            return Ok(());
        }

        // Cast to slice of intervals
        let a = unsafe {
            std::slice::from_raw_parts(
                mmap.as_ptr() as *const Interval<S, T>,
                n,
            )
        };

        #[derive(Clone, Copy)]
        struct StackCell {
            k: usize,  // level
            x: usize,  // node index
            w: u8,     // 0 if left child not processed, 1 if processed
        }

        let mut stack = [StackCell { k: 0, x: 0, w: 0 }; 64];
        let mut t = 0; // stack pointer

        // Push root
        stack[t] = StackCell {
            k: self.max_level,
            x: (1 << self.max_level) - 1,
            w: 0,
        };
        t += 1;

        // Top-down traversal
        while t > 0 {
            t -= 1;
            let z = stack[t];

            if z.k <= 3 {
                // Small subtree: linear scan
                let i0 = (z.x >> z.k) << z.k;
                let i1 = std::cmp::min(i0 + (1 << (z.k + 1)) - 1, n);

                for i in i0..i1 {
                    if a[i].st >= en {
                        break;
                    }
                    if st < a[i].en {
                        func(i, a[i].st, a[i].en, a[i].data);
                    }
                }
            } else if z.w == 0 {
                // Left child not processed
                let y = z.x - (1 << (z.k - 1));

                // Re-add this node with left child marked as processed
                stack[t] = StackCell {
                    k: z.k,
                    x: z.x,
                    w: 1,
                };
                t += 1;

                // Push left child if it might overlap
                if y >= n || a[y].max > st {
                    stack[t] = StackCell {
                        k: z.k - 1,
                        x: y,
                        w: 0,
                    };
                    t += 1;
                }
            } else if z.x < n && a[z.x].st < en {
                // Process current node and push right child
                if st < a[z.x].en {
                    func(z.x, a[z.x].st, a[z.x].en, a[z.x].data);
                }

                // Push right child
                stack[t] = StackCell {
                    k: z.k - 1,
                    x: z.x + (1 << (z.k - 1)),
                    w: 0,
                };
                t += 1;
            }
        }

        Ok(())
    }

    /// Get the number of intervals in the tree
    pub fn len(&self) -> usize {
        self.n_records
    }

    /// Check if the tree is empty
    pub fn is_empty(&self) -> bool {
        self.n_records == 0
    }
}

// Additional methods without trait bounds for Drop
impl<S, T> IITree<S, T> {
    fn close_writer_unchecked(&mut self) -> io::Result<()> {
        if !self.work_todo.load(Ordering::Relaxed) {
            return Ok(()); // Already closed
        }

        self.work_todo.store(false, Ordering::Relaxed);

        // Wait for queue to drain
        while let Some(queue) = &self.writer_queue {
            if queue.is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }

        // Join writer thread
        if let Some(handle) = self.writer_thread.take() {
            handle.join().map_err(|_| {
                io::Error::new(io::ErrorKind::Other, "Writer thread panicked")
            })??;
        }

        self.writer_file = None;
        self.writer_queue = None;

        Ok(())
    }

    fn close_reader_unchecked(&mut self) {
        self.reader_mmap = None;
    }
}

impl<S, T> Drop for IITree<S, T> {
    fn drop(&mut self) {
        let _ = self.close_writer_unchecked();
        self.close_reader_unchecked();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn temp_filename() -> String {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("/tmp/iitree_test_{}.bin", id)
    }

    #[test]
    fn test_interval_creation() {
        let interval = Interval::new(10u64, 20u64, 42u64);
        assert_eq!(interval.st, 10);
        assert_eq!(interval.en, 20);
        assert_eq!(interval.max, 20); // Initially set to en
        assert_eq!(interval.data, 42);
    }

    #[test]
    fn test_basic_add_and_index() {
        let filename = temp_filename();
        let mut tree = IITree::new(&filename).unwrap();
        tree.open_writer().unwrap();
        tree.add(10, 20, 1).unwrap();
        tree.add(15, 25, 2).unwrap();
        tree.add(5, 12, 3).unwrap();
        tree.index().unwrap();

        assert_eq!(tree.len(), 3);
        assert!(!tree.is_empty());

        std::fs::remove_file(&filename).ok();
    }

    #[test]
    fn test_simple_overlap() {
        let filename = temp_filename();
        let mut tree = IITree::new(&filename).unwrap();
        tree.open_writer().unwrap();
        tree.add(10, 20, 1).unwrap();
        tree.add(30, 40, 2).unwrap();
        tree.add(50, 60, 3).unwrap();
        tree.index().unwrap();

        let mut results = Vec::new();
        tree.overlap(15, 25, |_idx, start, end, data| {
            results.push((start, end, data));
        }).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0], (10, 20, 1));

        std::fs::remove_file(&filename).ok();
    }

    #[test]
    fn test_multiple_overlaps() {
        let filename = temp_filename();
        let mut tree = IITree::new(&filename).unwrap();
        tree.open_writer().unwrap();
        tree.add(10, 30, 1).unwrap();
        tree.add(20, 40, 2).unwrap();
        tree.add(25, 35, 3).unwrap();
        tree.add(50, 60, 4).unwrap();
        tree.index().unwrap();

        let mut results = Vec::new();
        tree.overlap(22, 28, |_idx, _start, _end, data| {
            results.push(data);
        }).unwrap();

        results.sort();
        assert_eq!(results, vec![1, 2, 3]);

        std::fs::remove_file(&filename).ok();
    }

    #[test]
    fn test_no_overlap() {
        let filename = temp_filename();
        let mut tree = IITree::new(&filename).unwrap();
        tree.open_writer().unwrap();
        tree.add(10, 20, 1).unwrap();
        tree.add(30, 40, 2).unwrap();
        tree.index().unwrap();

        let mut results = Vec::new();
        tree.overlap(22, 28, |_idx, _start, _end, data| {
            results.push(data);
        }).unwrap();

        assert_eq!(results.len(), 0);

        std::fs::remove_file(&filename).ok();
    }

    /// Comprehensive cgranges test ported from mmmulti/src/main.cpp lines 224-256
    #[test]
    fn test_cgranges_comprehensive() {
        use rand::{Rng, SeedableRng};
        use rand::rngs::StdRng;

        let filename = temp_filename();
        let mut rng = StdRng::seed_from_u64(42);
        let max_value = 10000u64;
        let test_size = 10000u64;

        let mut tree = IITree::new(&filename).unwrap();
        tree.open_writer().unwrap();

        for _ in 0..test_size {
            let q = rng.gen_range(0..max_value);
            let r = std::cmp::min(q + 100, max_value);
            let data = rng.gen_range(0..max_value);
            tree.add(q, r, data).unwrap();
        }

        tree.index().unwrap();

        // Query every position and validate results
        for n in 0..max_value {
            tree.overlap(n, n + 1, |_idx, start, end, _data| {
                assert!(
                    start <= n && n < end,
                    "Tree broken at {}: interval [{}, {}) doesn't contain {}",
                    n, start, end, n
                );
            }).unwrap();
        }

        std::fs::remove_file(&filename).ok();
    }

    /// Smaller version of cgranges test for quick validation
    #[test]
    fn test_cgranges_small() {
        use rand::{Rng, SeedableRng};
        use rand::rngs::StdRng;

        let filename = temp_filename();
        let mut rng = StdRng::seed_from_u64(123);
        let max_value = 1000u64;
        let test_size = 1000u64;

        let mut tree = IITree::new(&filename).unwrap();
        tree.open_writer().unwrap();

        for _ in 0..test_size {
            let q = rng.gen_range(0..max_value);
            let r = std::cmp::min(q + 50, max_value);
            let data = rng.gen_range(0..max_value);
            tree.add(q, r, data).unwrap();
        }

        tree.index().unwrap();

        for n in 0..max_value {
            tree.overlap(n, n + 1, |_idx, start, end, _data| {
                assert!(
                    start <= n && n < end,
                    "Tree broken at {}: interval [{}, {}) doesn't contain {}",
                    n, start, end, n
                );
            }).unwrap();
        }

        std::fs::remove_file(&filename).ok();
    }
}
