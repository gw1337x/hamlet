//! Milestone 6 phase 2D tests: the optional BCPack decoder hook (`HAMLET_BCPACK_DLL`) and its
//! fallback, and the split-read chunk lookup.

use super::*;
use crate::services::{BcPackDecoder, DsSource, bcpack_chunk_start, bcpack_produce, chunk_cache_insert, page_runs_text};

#[test]
fn bcpack_without_a_decoder_keeps_the_neutral_fill() {
    // A missing DLL, and a DLL without the export, both give no decoder.
    assert!(BcPackDecoder::load(std::ffi::OsStr::new(r"Z:\hamlet-no-such-dir\no-such-codec.dll")).is_none());
    assert!(BcPackDecoder::load(std::ffi::OsStr::new("kernel32.dll")).is_none());
    // Without a decoder nothing is decoded and the destination is left for the neutral fill.
    let rt = D3D12XRuntime::new(false, None).unwrap();
    let packed = [0x5Au8; 64];
    let mut out = [0xEEu8; 32];
    let done = unsafe { bcpack_produce(&rt, None, DsSource::Memory(packed.as_ptr() as usize), packed.len(), 7, &mut out) };
    assert!(!done);
    assert_eq!(out, [0xEEu8; 32]);
}

#[test]
fn bcpack_split_reads_find_their_chunk_start() {
    let (file, size, cfo) = (0x7D2Dusize, 0x3c571u32, 0xe6_3c00u64);
    assert_eq!(bcpack_chunk_start(file, size, cfo + 0x10000, 0x10000), None, "no head seen yet");
    chunk_cache_insert(file, size, cfo, vec![0u8; 0x10000]);
    for piece in 1..4u64 {
        assert_eq!(bcpack_chunk_start(file, size, cfo + piece * 0x10000, 0x10000), Some(cfo), "piece {piece}");
    }
    assert_eq!(bcpack_chunk_start(file, size, cfo, 0x10000), None, "the head itself is not a split piece");
    assert_eq!(bcpack_chunk_start(file, size, cfo + 0x18000, 0x10000), None, "not a whole number of pieces");
    assert_eq!(bcpack_chunk_start(file, size + 1, cfo + 0x10000, 0x10000), None, "other compressed size");
    assert_eq!(bcpack_chunk_start(file + 1, size, cfo + 0x10000, 0x10000), None, "other file");
    assert_eq!(bcpack_chunk_start(file, size, cfo + (8 << 20), 0x10000), None, "too far past the chunk start");
}

#[test]
fn page_lists_fold_runs_of_neighbouring_pages() {
    assert_eq!(page_runs_text(&[0x1000, 0x1010, 0x1020, 0x2000, 0, 0x3000, 0x3010]), "0x1000+3,0x2000,0x0,0x3000+2");
}

/// Opt-in: runs only with `HAMLET_BCPACK_DLL` set to a codec DLL that exports `BCPackCompress`
/// and `BCPackDecompress`. Round-trips BC1 blocks through the real decoder: a whole stream, and
/// the prefix decode the split reads rely on.
#[test]
fn bcpack_real_decoder_round_trip_when_a_dll_is_given() {
    let Some(path) = std::env::var_os("HAMLET_BCPACK_DLL").filter(|p| !p.is_empty()) else {
        eprintln!("bcpack_real_decoder_round_trip_when_a_dll_is_given: HAMLET_BCPACK_DLL not set, skipped");
        return;
    };
    let dec = BcPackDecoder::load(&path).expect("HAMLET_BCPACK_DLL exports BCPackDecompress");
    type CompressFn = unsafe extern "C" fn(usize, *mut usize, *mut u8, usize, *const u8, usize) -> i32;
    let addr = crate::sys::load_library_symbol(&path, b"BCPackCompress\0").expect("HAMLET_BCPACK_DLL exports BCPackCompress");
    let compress = unsafe { std::mem::transmute::<usize, CompressFn>(addr) };
    // 256 KiB of BC1 blocks drawn from a few patterns (any 8 bytes are a valid BC1 block).
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let bases: Vec<[u8; 8]> = (0..8).map(|_| next().to_le_bytes()).collect();
    let mut plain = Vec::with_capacity(0x40000);
    while plain.len() < 0x40000 {
        let mut b = bases[(next() % 8) as usize];
        b[(next() % 8) as usize] ^= (next() & 7) as u8;
        plain.extend_from_slice(&b);
    }
    let mut packed = vec![0u8; plain.len() * 2];
    let mut packed_len = 0usize;
    let hr = unsafe { compress(1, &mut packed_len, packed.as_mut_ptr(), packed.len(), plain.as_ptr(), plain.len()) };
    assert!(hr >= 0 && packed_len > 0 && packed_len < plain.len(), "BCPackCompress hr={hr:#x} packed={packed_len:#x}");
    packed.truncate(packed_len);

    let rt = D3D12XRuntime::new(false, None).unwrap();
    let src = DsSource::Memory(packed.as_ptr() as usize);
    let mut all = vec![0u8; plain.len()];
    assert!(unsafe { bcpack_produce(&rt, Some(&dec), src, packed.len(), 1, &mut all) });
    assert_eq!(all, plain, "whole stream");
    let mut head = vec![0u8; 0x10000];
    assert!(unsafe { bcpack_produce(&rt, Some(&dec), src, packed.len(), 1, &mut head) });
    assert_eq!(head[..], plain[..0x10000], "a shorter output is the head of the stream");
    let mut three = vec![0u8; 0x30000];
    assert!(unsafe { bcpack_produce(&rt, Some(&dec), src, packed.len(), 1, &mut three) });
    assert_eq!(three[..], plain[..0x30000], "three of the four slices");
    // A mode outside 1..=7 is refused before the decoder is called.
    assert!(!unsafe { bcpack_produce(&rt, Some(&dec), src, packed.len(), 9, &mut head) });
}
