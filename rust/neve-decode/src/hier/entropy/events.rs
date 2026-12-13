//! Scratch storage only. rANS reads the same events in reverse after counting.
use super::Event;

pub(super) trait Events {
    fn allocate(n: usize) -> Self;
    fn record(&mut self, pair: Event);
    fn pairs(&self) -> impl DoubleEndedIterator<Item = Event> + ExactSizeIterator;
    fn bytes(&self) -> usize;
}

// Retain the previous representation for paired write measurements.
impl Events for Vec<Event> {
    fn allocate(n: usize) -> Self {
        Self::with_capacity(n)
    }
    fn record(&mut self, pair: Event) {
        self.push(pair)
    }
    fn pairs(&self) -> impl DoubleEndedIterator<Item = Event> + ExactSizeIterator {
        self.iter().copied()
    }
    fn bytes(&self) -> usize {
        self.capacity() * std::mem::size_of::<Event>()
    }
}

// Context in one byte and a signed residual in the other. The reserved
// code -128 consumes one full-width residual from the overflow vector.
pub(super) struct Compact {
    words: Vec<u16>,
    overflow: Vec<i64>,
}

impl Compact {
    pub(super) fn clear(&mut self) {
        self.words.clear();
        self.overflow.clear();
    }
}

const ESC: i8 = i8::MIN;

impl Events for Compact {
    fn allocate(n: usize) -> Self {
        Self {
            words: Vec::with_capacity(n),
            overflow: Vec::new(),
        }
    }
    #[inline(always)]
    fn record(&mut self, (c, v): Event) {
        assert!(c <= u8::MAX as usize);
        let byte = if (-127..=127).contains(&v) {
            v as i8
        } else {
            if self.overflow.len() == self.overflow.capacity() {
                let n = self.overflow.len();
                let extra = (self.words.capacity() - n).min(n.max(4));
                self.overflow.reserve_exact(extra);
            }
            self.overflow.push(v);
            ESC
        };
        self.words.push((c as u16) << 8 | byte as u8 as u16);
    }
    fn pairs(&self) -> impl DoubleEndedIterator<Item = Event> + ExactSizeIterator {
        Pairs {
            words: self.words.iter(),
            overflow: self.overflow.iter(),
        }
    }
    fn bytes(&self) -> usize {
        self.words.capacity() * 2 + self.overflow.capacity() * 8
    }
}

struct Pairs<'a> {
    words: std::slice::Iter<'a, u16>,
    overflow: std::slice::Iter<'a, i64>,
}

#[inline(always)]
fn pair(w: u16, wide: impl FnOnce() -> i64) -> Event {
    let v = w as i8;
    (
        (w >> 8) as usize,
        if v == ESC { wide() } else { i64::from(v) },
    )
}

impl Iterator for Pairs<'_> {
    type Item = Event;
    #[inline(always)]
    fn next(&mut self) -> Option<Event> {
        let w = *self.words.next()?;
        Some(pair(w, || *self.overflow.next().unwrap()))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.words.size_hint()
    }
}
impl DoubleEndedIterator for Pairs<'_> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<Event> {
        let w = *self.words.next_back()?;
        Some(pair(w, || *self.overflow.next_back().unwrap()))
    }
}
impl ExactSizeIterator for Pairs<'_> {}

#[test]
fn compact_boundaries() {
    for values in [
        vec![],
        vec![0; 1000],
        vec![i64::MIN; 1025],
        vec![
            i64::MIN,
            -129,
            -128,
            -127,
            -1,
            0,
            1,
            127,
            128,
            129,
            i64::MAX,
        ],
    ] {
        let mut small = Compact::allocate(values.len());
        let mut wide = Vec::new();
        for (i, v) in values.into_iter().enumerate() {
            let p = (if i % 2 == 0 { 210 } else { i % 120 }, v);
            small.record(p);
            wide.push(p);
        }
        assert!(small.bytes() <= 10 * wide.len());
        assert!(small.pairs().eq(wide.pairs()));
        assert!(small.pairs().rev().eq(wide.pairs().rev()));
        assert_eq!(super::rans(&small), super::rans(&wide));
        let (mut a, mut b) = (small.pairs(), wide.pairs());
        while b.len() > 0 {
            assert_eq!(a.next(), b.next());
            assert_eq!(a.next_back(), b.next_back());
        }
    }
}
