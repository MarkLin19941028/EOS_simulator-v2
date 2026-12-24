/// Precomputed circular-wafer grid topology: row spans, branchless core spans, and rim cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridTopology {
    pub n: usize,
    /// Flat row-major mask of length `n * n`: 1 if wafer cell, 0 otherwise.
    pub mask: Vec<u8>,
    /// For each row `i`, `[j_start, j_end)` covering all wafer cells in that row (`(0, 0)` if empty).
    pub row_spans: Vec<(usize, usize)>,
    /// For each row `i`, `[j_c_start, j_c_end)` where every cell `(i, j)` has all 5x5 neighbors
    /// `(i±2, j±2)` inside `[0, n)` and inside `wafer_mask`.
    pub core_spans: Vec<(usize, usize)>,
    /// All wafer cells `(i, j)` that are NOT in `core_spans`.
    pub rim_cells: Vec<(usize, usize)>,
}

impl GridTopology {
    pub fn try_from_mask(n: usize, wafer_mask: &[bool]) -> Result<Self, String> {
        let expected_len = n
            .checked_mul(n)
            .ok_or_else(|| format!("grid size n={n} overflows usize"))?;
        if wafer_mask.len() != expected_len {
            return Err(format!(
                "wafer_mask length ({}) must equal n*n ({expected_len})",
                wafer_mask.len()
            ));
        }

        let mask: Vec<u8> = wafer_mask.iter().map(|&b| u8::from(b)).collect();
        let mut row_spans = vec![(0usize, 0usize); n];
        let mut core_spans = vec![(0usize, 0usize); n];
        let mut rim_cells = Vec::new();

        for i in 0..n {
            let row_off = i * n;
            let mut r_start = n;
            let mut r_end = 0usize;
            for j in 0..n {
                if mask[row_off + j] != 0 {
                    if j < r_start {
                        r_start = j;
                    }
                    r_end = j + 1;
                }
            }
            if r_start < r_end {
                row_spans[i] = (r_start, r_end);
            }

            let mut c_start = n;
            let mut c_end = 0usize;
            if i >= 2 && i + 2 < n && r_start < r_end {
                for j in r_start.max(2)..r_end.min(n - 2) {
                    if is_core_cell(n, &mask, i, j) {
                        if j < c_start {
                            c_start = j;
                        }
                        c_end = j + 1;
                    }
                }
            }

            if c_start < c_end && !(c_start..c_end).all(|j| is_core_cell(n, &mask, i, j)) {
                c_start = n;
                c_end = 0;
            }

            if c_start < c_end {
                core_spans[i] = (c_start, c_end);
            }

            if r_start < r_end {
                for j in r_start..r_end {
                    let in_core = c_start < c_end && j >= c_start && j < c_end;
                    if mask[row_off + j] != 0 && !in_core {
                        rim_cells.push((i, j));
                    }
                }
            }
        }

        Ok(Self {
            n,
            mask,
            row_spans,
            core_spans,
            rim_cells,
        })
    }

    pub fn from_mask(n: usize, wafer_mask: &[bool]) -> Self {
        Self::try_from_mask(n, wafer_mask).expect("invalid wafer_mask")
    }

    #[inline(always)]
    pub fn in_wafer(&self, i: isize, j: isize) -> bool {
        let ni = self.n as isize;
        if i < 0 || i >= ni || j < 0 || j >= ni {
            return false;
        }
        self.mask[(i as usize) * self.n + (j as usize)] != 0
    }
}

#[inline(always)]
fn is_core_cell(n: usize, mask: &[u8], i: usize, j: usize) -> bool {
    if i < 2 || i + 2 >= n || j < 2 || j + 2 >= n {
        return false;
    }
    for di in -2isize..=2 {
        let rr = (i as isize + di) as usize * n;
        for dj in -2isize..=2 {
            let cc = (j as isize + dj) as usize;
            if mask[rr + cc] == 0 {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::GridTopology;
    use std::collections::BTreeSet;

    fn assert_partition_invariant(topo: &GridTopology, mask: &[bool]) {
        let n = topo.n;
        assert_eq!(topo.row_spans.len(), n);
        assert_eq!(topo.core_spans.len(), n);

        let mut core_set = BTreeSet::new();
        for (i, &(c0, c1)) in topo.core_spans.iter().enumerate() {
            if c0 == 0 && c1 == 0 {
                continue;
            }
            assert!(c0 < c1 && c1 <= n, "invalid core_span at row {i}: ({c0}, {c1})");
            for j in c0..c1 {
                assert!(i >= 2 && i + 2 < n && j >= 2 && j + 2 < n);
                for di in -2isize..=2 {
                    for dj in -2isize..=2 {
                        let rr = (i as isize + di) as usize;
                        let cc = (j as isize + dj) as usize;
                        assert!(
                            mask[rr * n + cc],
                            "core cell ({i}, {j}) missing 5x5 neighbor ({rr}, {cc})"
                        );
                    }
                }
                assert!(core_set.insert((i, j)), "duplicate core cell ({i}, {j})");
            }
        }

        let mut rim_set = BTreeSet::new();
        for &(i, j) in &topo.rim_cells {
            assert!(mask[i * n + j], "rim cell ({i}, {j}) is outside wafer_mask");
            assert!(
                !core_set.contains(&(i, j)),
                "cell ({i}, {j}) appears in both core_spans and rim_cells"
            );
            assert!(rim_set.insert((i, j)), "duplicate rim cell ({i}, {j})");
        }

        let mut expected_set = BTreeSet::new();
        for i in 0..n {
            for j in 0..n {
                if mask[i * n + j] {
                    expected_set.insert((i, j));
                }
            }
        }
        let union: BTreeSet<_> = core_set.union(&rim_set).copied().collect();
        assert_eq!(union, expected_set, "core_spans ∪ rim_cells must equal wafer_mask");
    }

    #[test]
    fn empty_mask_has_empty_spans_and_no_rim_cells() {
        let n = 8;
        let mask = vec![false; n * n];
        let topo = GridTopology::try_from_mask(n, &mask).expect("valid empty mask");

        assert_eq!(topo.row_spans, vec![(0, 0); n]);
        assert_eq!(topo.core_spans, vec![(0, 0); n]);
        assert!(topo.rim_cells.is_empty());
        assert_partition_invariant(&topo, &mask);
    }

    #[test]
    fn tiny_grids_under_5_put_all_true_cells_in_rim_without_underflow() {
        for (n, mask) in [
            (1usize, vec![true]),
            (4usize, vec![true; 16]),
            (0usize, vec![]),
        ] {
            let topo = GridTopology::try_from_mask(n, &mask).expect("valid tiny mask");
            assert_eq!(topo.core_spans, vec![(0, 0); n]);
            assert_eq!(topo.rim_cells.len(), n * n);
            assert_partition_invariant(&topo, &mask);
        }
    }

    #[test]
    fn full_7x7_mask_has_expected_core_and_rim_counts() {
        let n = 7;
        let mask = vec![true; n * n];
        let topo = GridTopology::try_from_mask(n, &mask).expect("valid 7x7 mask");

        assert_eq!(topo.row_spans, vec![(0, 7); n]);
        assert_eq!(
            topo.core_spans,
            vec![(0, 0), (0, 0), (2, 5), (2, 5), (2, 5), (0, 0), (0, 0)]
        );
        assert_eq!(topo.rim_cells.len(), 49 - 9);
        assert!(topo.in_wafer(0, 0));
        assert!(topo.in_wafer(6, 6));
        assert!(!topo.in_wafer(-1, 0));
        assert!(!topo.in_wafer(7, 0));
        assert_partition_invariant(&topo, &mask);
    }

    #[test]
    fn concave_mask_downgrades_non_contiguous_core_row_to_rim() {
        let n = 11;
        let mut mask = vec![true; n * n];
        // Punch a single hole at the center (5, 5) so row 5 has disconnected core candidates
        // on the left and right edges of the hole, and the 5x5 neighborhood around it is invalid.
        mask[5 * n + 5] = false;

        let topo = GridTopology::try_from_mask(n, &mask).expect("valid concave mask");
        assert_eq!(topo.core_spans[5], (0, 0));
        assert_partition_invariant(&topo, &mask);
    }

    #[test]
    fn mismatched_mask_length_returns_err() {
        let err = GridTopology::try_from_mask(5, &[true; 24]).unwrap_err();
        assert!(
            err.contains("wafer_mask"),
            "unexpected error message: {err}"
        );
    }
}
