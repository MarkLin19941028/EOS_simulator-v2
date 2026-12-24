/// Precomputed circular-wafer grid topology: row spans, branchless core spans, and rim cells.
pub struct GridTopology {
    pub n: usize,
    /// Flat row-major mask of length `n * n`: 1 if wafer cell, 0 otherwise.
    pub mask: Vec<u8>,
    /// For each row `i`, `[j_start, j_end)` covering all wafer cells in that row (`(0, 0)` if empty).
    pub row_spans: Vec<(usize, usize)>,
    /// For each row `i`, `[j_c_start, j_c_end)` where every cell `(i, j)` has all 5x5 neighbors
    /// `(i±2, j±2)` inside `[0, n)` and inside `wafer_mask`.
    /// This guarantees branchless 4-point MUSCL stencils for E, N, NE, NW and zero rim outflow.
    pub core_spans: Vec<(usize, usize)>,
    /// All wafer cells `(i, j)` that are NOT in `core_spans`.
    pub rim_cells: Vec<(usize, usize)>,
}

impl GridTopology {
    pub fn from_mask(n: usize, wafer_mask: &[bool]) -> Self {
        assert_eq!(wafer_mask.len(), n * n, "wafer_mask length must equal n*n");
        let mask: Vec<u8> = wafer_mask.iter().map(|&b| if b { 1 } else { 0 }).collect();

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

            // Determine contiguous core span for row i: requires i in [2, n-3] and all 5x5
            // neighbors inside wafer_mask.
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

            // Verify every cell inside [c_start, c_end) is truly core (circular mask is convex,
            // but guard against any concave mask just in case).
            let mut all_core = true;
            if c_start < c_end {
                for j in c_start..c_end {
                    if !is_core_cell(n, &mask, i, j) {
                        all_core = false;
                        break;
                    }
                }
            }
            if !all_core {
                c_start = n;
                c_end = 0;
            }

            if c_start < c_end {
                core_spans[i] = (c_start, c_end);
            }

            if r_start < r_end {
                for j in r_start..r_end {
                    if mask[row_off + j] != 0 && !(c_start < c_end && j >= c_start && j < c_end) {
                        rim_cells.push((i, j));
                    }
                }
            }
        }

        Self {
            n,
            mask,
            row_spans,
            core_spans,
            rim_cells,
        }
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
