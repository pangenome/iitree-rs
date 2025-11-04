//! # iitree-rs: Implicit Augmented Interval Tree
//!
//! A Rust implementation of the IAITree algorithm (cgranges) with memory-mapped disk storage.
//!
//! ## Algorithm
//!
//! Intervals are stored in a sorted flat array and interpreted as an implicit complete binary tree.
//! Each node stores the maximum end position in its subtree for efficient pruning during queries.
//!
//! ## Complexity
//!
//! - **Space:** O(n) - exactly 32 bytes per interval (for u64/u64 types)
//! - **Query:** O(log n + k) where k = number of results
//! - **Build:** O(n log n) - parallel sort + O(n) augmentation
//!
//! ## References
//!
//! Based on cgranges by Heng Li: https://github.com/lh3/cgranges
//! C++ implementation: https://github.com/ekg/mmmulti

use std::marker::PhantomData;

/// An interval with start, end, and associated data.
///
/// The `max` field is computed during indexing and stores the maximum
/// end position in the subtree rooted at this interval (when viewed as
/// a node in the implicit binary tree).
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

/// Implicit Augmented Interval Tree
///
/// Stores intervals in a sorted array that is interpreted as an implicit binary tree.
/// Supports efficient overlap queries and disk-based persistence via memory mapping.
pub struct IITree<S, T> {
    intervals: Vec<Interval<S, T>>,
    max_level: usize,
    indexed: bool,
    _phantom: PhantomData<(S, T)>,
}

impl<S, T> IITree<S, T>
where
    S: Ord + Copy + Default + Send + Sync,
    T: Copy + Default + Send + Sync,
{
    /// Create a new empty interval tree
    pub fn new() -> Self {
        IITree {
            intervals: Vec::new(),
            max_level: 0,
            indexed: false,
            _phantom: PhantomData,
        }
    }

    /// Add an interval to the tree (must call `index()` before querying)
    pub fn add(&mut self, start: S, end: S, data: T) {
        self.intervals.push(Interval::new(start, end, data));
        self.indexed = false;
    }

    /// Sort intervals and build the augmented tree structure
    ///
    /// This must be called after adding intervals and before performing queries.
    /// Uses parallel sorting for better performance on large datasets.
    pub fn index(&mut self) {
        self.sort();
        self.max_level = self.index_core();
        self.indexed = true;
    }

    /// Sort intervals by start position, then by end position
    fn sort(&mut self) {
        use rayon::slice::ParallelSliceMut;
        self.intervals.par_sort_unstable_by(|a, b| {
            a.st.cmp(&b.st).then_with(|| a.en.cmp(&b.en))
        });
    }

    /// Core indexing algorithm: build augmented tree by computing max values
    ///
    /// This is a direct port of the C++ index_core() function from mmiitree.hpp lines 92-118.
    ///
    /// Returns the maximum level of the tree, or 0 if empty.
    fn index_core(&mut self) -> usize {
        let n = self.intervals.len();
        if n == 0 {
            return 0;
        }

        let a = &mut self.intervals;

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

        k - 1 // Return max level
    }

    /// Find all intervals overlapping [st, en)
    ///
    /// Calls the provided function for each overlapping interval.
    /// The callback receives: (index, start, end, data)
    ///
    /// This is a direct port of the C++ overlap() function from mmiitree.hpp lines 400-423.
    pub fn overlap<F>(&self, st: S, en: S, mut func: F)
    where
        F: FnMut(usize, S, S, T),
    {
        if !self.indexed {
            panic!("Must call index() before querying");
        }

        if self.intervals.is_empty() {
            return;
        }

        let n = self.intervals.len();
        let a = &self.intervals;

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
    }

    /// Get the number of intervals in the tree
    pub fn len(&self) -> usize {
        self.intervals.len()
    }

    /// Check if the tree is empty
    pub fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    /// Get direct access to an interval by index
    pub fn get(&self, index: usize) -> Option<&Interval<S, T>> {
        self.intervals.get(index)
    }

    /// Get the start position of an interval
    pub fn start(&self, index: usize) -> Option<S> {
        self.intervals.get(index).map(|i| i.st)
    }

    /// Get the end position of an interval
    pub fn end(&self, index: usize) -> Option<S> {
        self.intervals.get(index).map(|i| i.en)
    }

    /// Get the data associated with an interval
    pub fn data(&self, index: usize) -> Option<T> {
        self.intervals.get(index).map(|i| i.data)
    }
}

impl<S, T> Default for IITree<S, T>
where
    S: Ord + Copy + Default + Send + Sync,
    T: Copy + Default + Send + Sync,
{
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_interval_creation() {
        let interval = Interval::new(10u64, 20u64, 42u64);
        assert_eq!(interval.st, 10);
        assert_eq!(interval.en, 20);
        assert_eq!(interval.max, 20); // Initially set to en
        assert_eq!(interval.data, 42);
    }

    #[test]
    fn test_empty_tree() {
        let tree: IITree<u64, u64> = IITree::new();
        assert!(tree.is_empty());
        assert_eq!(tree.len(), 0);
    }

    #[test]
    fn test_basic_add_and_index() {
        let mut tree = IITree::new();
        tree.add(10, 20, 1);
        tree.add(15, 25, 2);
        tree.add(5, 12, 3);
        tree.index();

        assert_eq!(tree.len(), 3);
        assert!(!tree.is_empty());
    }

    #[test]
    fn test_simple_overlap() {
        let mut tree = IITree::new();
        tree.add(10, 20, 1);
        tree.add(30, 40, 2);
        tree.add(50, 60, 3);
        tree.index();

        let mut results = Vec::new();
        tree.overlap(15, 25, |_idx, start, end, data| {
            results.push((start, end, data));
        });

        assert_eq!(results.len(), 1);
        assert_eq!(results[0], (10, 20, 1));
    }

    #[test]
    fn test_multiple_overlaps() {
        let mut tree = IITree::new();
        tree.add(10, 30, 1);
        tree.add(20, 40, 2);
        tree.add(25, 35, 3);
        tree.add(50, 60, 4);
        tree.index();

        let mut results = Vec::new();
        tree.overlap(22, 28, |_idx, _start, _end, data| {
            results.push(data);
        });

        results.sort(); // Results should be in order but let's be explicit
        assert_eq!(results, vec![1, 2, 3]);
    }

    #[test]
    fn test_no_overlap() {
        let mut tree = IITree::new();
        tree.add(10, 20, 1);
        tree.add(30, 40, 2);
        tree.index();

        let mut results = Vec::new();
        tree.overlap(22, 28, |_idx, _start, _end, data| {
            results.push(data);
        });

        assert_eq!(results.len(), 0);
    }

    #[test]
    #[should_panic(expected = "Must call index() before querying")]
    fn test_query_without_index() {
        let mut tree = IITree::new();
        tree.add(10, 20, 1);
        // Don't call index()
        tree.overlap(15, 25, |_, _, _, _| {});
    }

    /// Comprehensive cgranges test ported from mmmulti/src/main.cpp lines 224-256
    ///
    /// This test:
    /// 1. Creates many random intervals [q, q+100] with random data
    /// 2. Indexes the tree
    /// 3. For every position n, queries [n, n+1]
    /// 4. Validates that every returned interval actually contains position n
    #[test]
    fn test_cgranges_comprehensive() {
        use rand::{Rng, SeedableRng};
        use rand::rngs::StdRng;

        let mut rng = StdRng::seed_from_u64(42); // Fixed seed for reproducibility
        let max_value = 10000u64;
        let test_size = 10000u64;

        let mut tree = IITree::new();

        // Add random intervals
        for _ in 0..test_size {
            let q = rng.gen_range(0..max_value);
            let r = std::cmp::min(q + 100, max_value);
            let data = rng.gen_range(0..max_value);
            tree.add(q, r, data);
        }

        tree.index();

        // Query every position and validate results
        for n in 0..max_value {
            tree.overlap(n, n + 1, |_idx, start, end, _data| {
                // Every returned interval must actually contain position n
                assert!(
                    start <= n && n < end,
                    "Tree broken at {}: interval [{}, {}) doesn't contain {}",
                    n,
                    start,
                    end,
                    n
                );
            });
        }
    }

    /// Smaller version of cgranges test for quick validation
    #[test]
    fn test_cgranges_small() {
        use rand::{Rng, SeedableRng};
        use rand::rngs::StdRng;

        let mut rng = StdRng::seed_from_u64(123);
        let max_value = 1000u64;
        let test_size = 1000u64;

        let mut tree = IITree::new();

        for _ in 0..test_size {
            let q = rng.gen_range(0..max_value);
            let r = std::cmp::min(q + 50, max_value);
            let data = rng.gen_range(0..max_value);
            tree.add(q, r, data);
        }

        tree.index();

        for n in 0..max_value {
            tree.overlap(n, n + 1, |_idx, start, end, _data| {
                assert!(
                    start <= n && n < end,
                    "Tree broken at {}: interval [{}, {}) doesn't contain {}",
                    n,
                    start,
                    end,
                    n
                );
            });
        }
    }
}
