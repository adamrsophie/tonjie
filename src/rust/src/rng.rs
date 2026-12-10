//! Counter based random numbers (spec section 10): Philox4x32-10, the stream
//! layout, uniforms and Box Muller normals.
//!
//! Every value is a pure function of `(seed, chain, candidate, purpose)` and
//! its index, so any thread can produce any draw and results never depend on
//! the thread count.

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// `2^-52`, the spacing of the uniform grid.
const TWO_POW_M52: f64 = 1.0 / 4_503_599_627_370_496.0;
/// `TAU` is the double nearest `2 pi`, the literal 6.283185307179586 of spec
/// section 10.4.
const TWO_PI: f64 = std::f64::consts::TAU;

/// Philox4x32-10 (spec section 10.1): ten rounds of the bijection applied to
/// `counter` under `key`, with the key bumped before rounds 2 to 10.
pub fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let [mut c0, mut c1, mut c2, mut c3] = counter;
    let [mut k0, mut k1] = key;
    for round in 0..10 {
        if round > 0 {
            k0 = k0.wrapping_add(W0);
            k1 = k1.wrapping_add(W1);
        }
        let prod0 = u64::from(M0) * u64::from(c0);
        let prod1 = u64::from(M1) * u64::from(c2);
        let (hi0, lo0) = ((prod0 >> 32) as u32, prod0 as u32);
        let (hi1, lo1) = ((prod1 >> 32) as u32, prod1 as u32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
    }
    [c0, c1, c2, c3]
}

/// Uniform from the 64 bit word `(hi << 32) | lo` (spec section 10.3). The
/// top 52 bits plus one half, scaled by `2^-52`, is exact, so the result lies
/// in `[2^-53, 1 - 2^-53]` and is bit identical on every platform.
pub fn word_to_uniform(lo: u32, hi: u32) -> f64 {
    let k = (u64::from(hi) << 32) | u64::from(lo);
    ((k >> 12) as f64 + 0.5) * TWO_POW_M52
}

/// One random stream `(seed, chain, candidate, purpose)` (spec section 10.2).
#[derive(Debug, Clone, Copy)]
pub struct Stream {
    key: [u32; 2],
    chain: u32,
    candidate: u32,
    purpose: u32,
}

impl Stream {
    /// The stream with the given identity.
    pub fn new(seed: u64, chain: u32, candidate: u32, purpose: u32) -> Self {
        Stream {
            key: [seed as u32, (seed >> 32) as u32],
            chain,
            candidate,
            purpose,
        }
    }

    /// The two uniforms of block `b`: indices `2b` and `2b + 1`.
    pub fn uniform_pair(&self, block: u32) -> (f64, f64) {
        let x = philox4x32_10([block, self.candidate, self.chain, self.purpose], self.key);
        (word_to_uniform(x[0], x[1]), word_to_uniform(x[2], x[3]))
    }

    /// Uniform index 0, the only one `fit` uses from purposes 0 and 2.
    pub fn first_uniform(&self) -> f64 {
        self.uniform_pair(0).0
    }

    /// The normals of the stream in index order (spec section 10.4), one Box
    /// Muller pair per block. The iterator ends after `2^33` values.
    pub fn normals(&self) -> Normals {
        Normals {
            stream: *self,
            block: 0,
            pending: None,
        }
    }

    /// Writes uniform indices `0..out.len()`. The caller keeps `out.len()` at
    /// most `2^33` so every block index fits 32 bits.
    pub fn fill_uniforms(&self, out: &mut [f64]) {
        for (block, pair) in out.chunks_mut(2).enumerate() {
            let (u0, u1) = self.uniform_pair(block as u32);
            pair[0] = u0;
            if let Some(slot) = pair.get_mut(1) {
                *slot = u1;
            }
        }
    }

    /// Writes normal indices `0..out.len()`, with the same length bound.
    pub fn fill_normals(&self, out: &mut [f64]) {
        for (slot, z) in out.iter_mut().zip(self.normals()) {
            *slot = z;
        }
    }
}

/// Iterator over the normals of one stream, see [`Stream::normals`].
#[derive(Debug, Clone)]
pub struct Normals {
    stream: Stream,
    block: u64,
    pending: Option<f64>,
}

impl Iterator for Normals {
    type Item = f64;

    fn next(&mut self) -> Option<f64> {
        if let Some(z) = self.pending.take() {
            return Some(z);
        }
        if self.block > u64::from(u32::MAX) {
            return None;
        }
        let (u0, u1) = self.stream.uniform_pair(self.block as u32);
        self.block += 1;
        let r = (-2.0 * u0.ln()).sqrt();
        let theta = TWO_PI * u1;
        self.pending = Some(r * theta.sin());
        Some(r * theta.cos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_known_answers_from_spec() {
        let cases: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
            (
                [0; 4],
                [0; 2],
                [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
            ),
            (
                [u32::MAX; 4],
                [u32::MAX; 2],
                [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
            ),
            (
                [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                [0xa4093822, 0x299f31d0],
                [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
            ),
        ];
        for (ctr, key, out) in cases {
            assert_eq!(philox4x32_10(ctr, key), out);
        }
    }

    #[test]
    fn uniform_edges_are_open_and_exact() {
        let lowest = word_to_uniform(0, 0);
        let highest = word_to_uniform(u32::MAX, u32::MAX);
        assert_eq!(lowest, 2f64.powi(-53));
        assert_eq!(highest, 1.0 - 2f64.powi(-53));
        assert!(lowest > 0.0 && highest < 1.0);
        // The low 12 bits are dropped: they never change the value.
        assert_eq!(word_to_uniform(0xfff, 0), lowest);
        assert_eq!(word_to_uniform(0x1000, 0), 1.5 * 2f64.powi(-52));
        // The closed form of the spec: (x1 * 2^20 + floor(x0 / 2^12) + 0.5) * 2^-52.
        let (x0, x1) = (0x89ab_cdefu32, 0x0123_4567u32);
        let closed = (f64::from(x1) * 1_048_576.0 + f64::from(x0 >> 12) + 0.5) * 2f64.powi(-52);
        assert_eq!(word_to_uniform(x0, x1), closed);
    }

    #[test]
    fn stream_layout_matches_counter_and_key_split() {
        let seed = 0x0123_4567_89ab_cdefu64;
        let stream = Stream::new(seed, 2, 7, 1);
        let x = philox4x32_10([3, 7, 2, 1], [0x89ab_cdef, 0x0123_4567]);
        let mut u = [0.0; 8];
        stream.fill_uniforms(&mut u);
        assert_eq!(u[6], word_to_uniform(x[0], x[1]));
        assert_eq!(u[7], word_to_uniform(x[2], x[3]));
        // Odd counts write the first value of the last block only.
        let mut odd = [0.0; 3];
        stream.fill_uniforms(&mut odd);
        assert_eq!(odd, [u[0], u[1], u[2]]);
    }

    #[test]
    fn normals_follow_box_muller_on_pairs() {
        let stream = Stream::new(42, 1, 9, 1);
        let mut z = [0.0; 5];
        stream.fill_normals(&mut z);
        let (u0, u1) = stream.uniform_pair(2);
        let r = (-2.0 * u0.ln()).sqrt();
        assert_eq!(z[4], r * (TWO_PI * u1).cos());
        let mut z6 = [0.0; 6];
        stream.fill_normals(&mut z6);
        assert_eq!(&z6[..5], &z[..]);
        assert_eq!(z6[5], r * (TWO_PI * u1).sin());
    }
}
