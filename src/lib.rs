/*!
llm-token-split: split long text into overlapping chunks for LLM context windows.

Useful for RAG pipelines and any workflow that needs to feed a long document
to a model in pieces while preserving context at chunk boundaries.

```rust
use llm_token_split::{TextSplitter, SplitOptions};

let splitter = TextSplitter::new(SplitOptions { chunk_size: 100, overlap: 20 });
let chunks = splitter.split("hello world");
assert!(!chunks.is_empty());
```
*/

/// Options controlling how text is split.
#[derive(Debug, Clone)]
pub struct SplitOptions {
    /// Maximum chars per chunk.
    pub chunk_size: usize,
    /// Number of chars shared between adjacent chunks.
    pub overlap: usize,
}

impl Default for SplitOptions {
    fn default() -> Self {
        Self {
            chunk_size: 512,
            overlap: 64,
        }
    }
}

/// A chunk produced by the splitter.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub index: usize,
    pub text: String,
    pub start_char: usize,
    pub end_char: usize,
}

/// Splits text into overlapping character-based chunks.
#[derive(Debug, Clone)]
pub struct TextSplitter {
    opts: SplitOptions,
}

impl TextSplitter {
    pub fn new(opts: SplitOptions) -> Self {
        Self { opts }
    }

    pub fn with_defaults() -> Self {
        Self::new(SplitOptions::default())
    }

    /// Split `text` into chunks.
    ///
    /// Returns an empty vec if `text` is empty or if `chunk_size` is `0`
    /// (a `chunk_size` of `0` cannot describe any non-empty chunk, so there is
    /// nothing meaningful to produce).
    pub fn split(&self, text: &str) -> Vec<Chunk> {
        if text.is_empty() || self.opts.chunk_size == 0 {
            return vec![];
        }
        let step = self.step();
        let chars: Vec<char> = text.chars().collect();
        let total = chars.len();
        let mut chunks = Vec::new();
        let mut start = 0;
        let mut index = 0;
        while start < total {
            let end = (start + self.opts.chunk_size).min(total);
            let chunk_text: String = chars[start..end].iter().collect();
            chunks.push(Chunk {
                index,
                text: chunk_text,
                start_char: start,
                end_char: end,
            });
            index += 1;
            if end == total {
                break;
            }
            start += step;
        }
        chunks
    }

    /// Split and return only the text strings.
    pub fn split_texts(&self, text: &str) -> Vec<String> {
        self.split(text).into_iter().map(|c| c.text).collect()
    }

    /// Number of chunks that would be produced for a text of `text_len`
    /// *characters*.
    ///
    /// Note that `text_len` must be the number of [`char`]s, not bytes. For
    /// ASCII text these are identical, but for multi-byte UTF-8 text they
    /// differ. Prefer [`TextSplitter::chunk_count_for`] when you have the text
    /// itself, since it counts characters for you and cannot be misused.
    pub fn chunk_count(&self, text_len: usize) -> usize {
        if text_len == 0 || self.opts.chunk_size == 0 {
            return 0;
        }
        let step = self.step();
        if text_len <= self.opts.chunk_size {
            return 1;
        }
        let remaining = text_len - self.opts.chunk_size;
        1 + remaining.div_ceil(step)
    }

    /// Number of chunks that would be produced for `text`.
    ///
    /// This is the unambiguous counterpart to [`TextSplitter::chunk_count`]: it
    /// counts characters from `text` directly, so it is always consistent with
    /// [`TextSplitter::split`] even for multi-byte UTF-8 input.
    pub fn chunk_count_for(&self, text: &str) -> usize {
        self.chunk_count(text.chars().count())
    }

    /// The distance the window advances between consecutive chunks.
    ///
    /// Equal to `chunk_size - overlap`, clamped to at least `1` so that a
    /// degenerate configuration where `overlap >= chunk_size` still makes
    /// forward progress instead of looping forever.
    fn step(&self) -> usize {
        if self.opts.chunk_size > self.opts.overlap {
            self.opts.chunk_size - self.opts.overlap
        } else {
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitter(size: usize, overlap: usize) -> TextSplitter {
        TextSplitter::new(SplitOptions {
            chunk_size: size,
            overlap,
        })
    }

    #[test]
    fn empty_text_returns_no_chunks() {
        let chunks = splitter(10, 2).split("");
        assert!(chunks.is_empty());
    }

    #[test]
    fn short_text_single_chunk() {
        let chunks = splitter(100, 10).split("hello");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "hello");
        assert_eq!(chunks[0].start_char, 0);
        assert_eq!(chunks[0].end_char, 5);
    }

    #[test]
    fn exact_size_single_chunk() {
        let chunks = splitter(5, 1).split("hello");
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn two_chunks_with_overlap() {
        let chunks = splitter(5, 2).split("abcdefgh");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "abcde");
        assert_eq!(chunks[1].text, "defgh");
    }

    #[test]
    fn three_chunks() {
        let text = "abcdefghij"; // 10 chars
        let chunks = splitter(6, 2).split(text);
        // step=4; starts: 0,4,8; [0..6],[4..10]...[8..10]
        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].start_char, 0);
    }

    #[test]
    fn chunk_indices_are_sequential() {
        let chunks = splitter(4, 1).split("abcdefghij");
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c.index, i);
        }
    }

    #[test]
    fn last_chunk_ends_at_text_end() {
        let text = "hello world";
        let chunks = splitter(5, 1).split(text);
        assert_eq!(chunks.last().unwrap().end_char, text.chars().count());
    }

    #[test]
    fn split_texts_matches_split() {
        let splitter = splitter(6, 2);
        let text = "hello world foo";
        let texts = splitter.split_texts(text);
        let chunks = splitter.split(text);
        assert_eq!(
            texts,
            chunks.iter().map(|c| c.text.clone()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn unicode_safe_split() {
        // 5 chars, each 3-bytes in UTF-8
        let text = "日本語テス";
        let chunks = splitter(3, 1).split(text);
        assert_eq!(chunks[0].text, "日本語");
    }

    #[test]
    fn chunk_count_empty() {
        assert_eq!(splitter(10, 2).chunk_count(0), 0);
    }

    #[test]
    fn chunk_count_short() {
        assert_eq!(splitter(10, 2).chunk_count(5), 1);
    }

    #[test]
    fn chunk_count_matches_actual() {
        let s = splitter(6, 2);
        let text = "abcdefghijklmnop";
        let count = s.chunk_count(text.len());
        let actual = s.split(text).len();
        assert_eq!(count, actual);
    }

    #[test]
    fn default_options() {
        let s = TextSplitter::with_defaults();
        let opts = s.opts;
        assert_eq!(opts.chunk_size, 512);
        assert_eq!(opts.overlap, 64);
    }

    #[test]
    fn no_overlap() {
        let chunks = splitter(3, 0).split("abcdef");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, "abc");
        assert_eq!(chunks[1].text, "def");
    }

    #[test]
    fn zero_chunk_size_returns_no_chunks() {
        // A chunk_size of 0 is degenerate and must not loop forever or emit
        // a flood of empty chunks.
        let chunks = splitter(0, 0).split("abcdef");
        assert!(chunks.is_empty());
        assert_eq!(splitter(0, 5).chunk_count(6), 0);
    }

    #[test]
    fn overlap_larger_than_chunk_size_still_terminates() {
        // Degenerate config: overlap >= chunk_size. step is clamped to 1 so
        // the splitter still makes forward progress and covers the text.
        let chunks = splitter(3, 10).split("abcde");
        assert!(!chunks.is_empty());
        assert_eq!(chunks.last().unwrap().end_char, 5);
    }

    #[test]
    fn chunk_count_for_counts_characters_not_bytes() {
        let s = splitter(3, 1);
        // Each character is 3 bytes in UTF-8; chunk_count_for must use chars.
        let text = "日本語テスト"; // 6 chars, 18 bytes
        assert_eq!(s.chunk_count_for(text), s.split(text).len());
        // chunk_count fed the byte length would disagree.
        assert_ne!(s.chunk_count(text.len()), s.chunk_count_for(text));
    }

    #[test]
    fn chunk_count_for_matches_actual_ascii() {
        let s = splitter(7, 3);
        let text = "the quick brown fox jumps";
        assert_eq!(s.chunk_count_for(text), s.split(text).len());
    }
}
