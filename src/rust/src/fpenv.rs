//! Floating point control state carried from the calling thread into worker
//! threads (spec section 11).
//!
//! A new thread need not start with its creator's control state: with R on
//! Windows the main thread runs the x87 unit at 64 bit precision while new
//! threads start at 53 bit, and the MinGW libm computes `exp` and `log1p` with
//! x87 instructions. [`FpEnv::capture`] records the state on the calling
//! thread and [`FpEnv::load`] installs it in a worker before any floating
//! point work.
//!
//! On x86 and x86_64 the state is the x87 control word and, when SSE is
//! available, MXCSR. Other architectures carry nothing for now; an aarch64
//! version would carry FPCR.

/// The control state of one thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpEnv {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(crate) x87: u16,
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "x86", target_feature = "sse")
    ))]
    pub(crate) mxcsr: u32,
}

impl FpEnv {
    /// Reads the control state of the current thread.
    pub fn capture() -> FpEnv {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let x87 = {
            let mut cw: u16 = 0;
            // SAFETY: `fnstcw` stores the 16 bit x87 control word to the
            // valid, writable `u16` behind the pointer and changes nothing else.
            unsafe {
                core::arch::asm!("fnstcw [{}]", in(reg) &mut cw, options(nostack, preserves_flags));
            }
            cw
        };
        #[cfg(any(
            target_arch = "x86_64",
            all(target_arch = "x86", target_feature = "sse")
        ))]
        let mxcsr = {
            let mut csr: u32 = 0;
            // SAFETY: `stmxcsr` stores the 32 bit MXCSR to the valid, writable
            // `u32` behind the pointer and changes nothing else; the cfg
            // guarantees SSE.
            unsafe {
                core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
            }
            csr
        };
        FpEnv {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            x87,
            #[cfg(any(
                target_arch = "x86_64",
                all(target_arch = "x86", target_feature = "sse")
            ))]
            mxcsr,
        }
    }

    /// Makes `self` the control state of the current thread.
    pub fn load(self) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: `fldcw` reads the 16 bit control word from a valid `u16`.
        // The value was read by `fnstcw` on a thread already running Rust
        // code under it, so it is a state the program already computes in.
        unsafe {
            core::arch::asm!("fldcw [{}]", in(reg) &self.x87, options(nostack, readonly, preserves_flags));
        }
        #[cfg(any(
            target_arch = "x86_64",
            all(target_arch = "x86", target_feature = "sse")
        ))]
        // SAFETY: `ldmxcsr` reads MXCSR from a valid `u32` written by
        // `stmxcsr`, so no reserved bit is set and no fault is raised; as
        // above, it is a state the calling thread already runs with.
        unsafe {
            core::arch::asm!("ldmxcsr [{}]", in(reg) &self.mxcsr, options(nostack, readonly, preserves_flags));
        }
    }
}
