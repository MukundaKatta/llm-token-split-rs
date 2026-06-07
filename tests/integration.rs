//! Integration tests that exercise the public API exactly as a downstream
//! crate would, i.e. only through `llm_token_split::*` items.

use llm_token_split::{Chunk, SplitOptions, TextSplitter};

/// A realistic RAG-style use: chunk a paragraph and confirm the chunks
/// reassemble (minus overlap) to the original and stay within the size budget.
#[test]
fn chunks_cover_the_whole_text_in_order() {
    let text = "The quick brown fox jumps over the lazy dog. \
                Pack my box with five dozen liquor jugs.";
    let opts = SplitOptions {
        chunk_size: 20,
        overlap: 5,
    };
    let splitter = TextSplitter::new(opts);
    let chunks = splitter.split(text);

    assert!(!chunks.is_empty());

    // Every chunk respects the size budget.
    for chunk in &chunks {
        assert!(chunk.text.chars().count() <= 20);
        assert_eq!(
            chunk.text.chars().count(),
            chunk.end_char - chunk.start_char
        );
    }

    // Chunks are contiguous: each chunk starts no later than where the previous
    // one ended, and the last chunk reaches the end of the text.
    for pair in chunks.windows(2) {
        assert!(pair[1].start_char <= pair[0].end_char);
        assert!(pair[1].start_char > pair[0].start_char);
    }
    assert_eq!(chunks.first().unwrap().start_char, 0);
    assert_eq!(
        chunks.last().unwrap().end_char,
        text.chars().count(),
        "the final chunk must end at the end of the text"
    );
}

#[test]
fn predicted_count_matches_produced_count() {
    let text = "abcdefghijklmnopqrstuvwxyz0123456789";
    let splitter = TextSplitter::new(SplitOptions {
        chunk_size: 8,
        overlap: 3,
    });
    assert_eq!(splitter.chunk_count_for(text), splitter.split(text).len());
}

#[test]
fn overlap_text_is_shared_between_adjacent_chunks() {
    let splitter = TextSplitter::new(SplitOptions {
        chunk_size: 6,
        overlap: 2,
    });
    let chunks = splitter.split("abcdefghij");
    assert!(chunks.len() >= 2);
    // The last `overlap` chars of chunk[0] are the first `overlap` chars of
    // chunk[1].
    let a = &chunks[0].text;
    let b = &chunks[1].text;
    let a_tail: String = a
        .chars()
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let b_head: String = b.chars().take(2).collect();
    assert_eq!(a_tail, b_head);
}

#[test]
fn split_texts_is_the_text_field_of_split() {
    let splitter = TextSplitter::with_defaults();
    let text = "Lorem ipsum dolor sit amet, consectetur adipiscing elit.";
    let only_texts = splitter.split_texts(text);
    let full: Vec<String> = splitter.split(text).into_iter().map(|c| c.text).collect();
    assert_eq!(only_texts, full);
}

#[test]
fn chunk_is_clonable_and_comparable() {
    // Exercises the derived traits on the public `Chunk` type.
    let splitter = TextSplitter::with_defaults();
    let chunk: Chunk = splitter.split("hello world").into_iter().next().unwrap();
    let cloned = chunk.clone();
    assert_eq!(chunk, cloned);
}

#[test]
fn empty_and_degenerate_inputs_are_safe() {
    let splitter = TextSplitter::new(SplitOptions {
        chunk_size: 0,
        overlap: 0,
    });
    assert!(splitter.split("anything").is_empty());

    let normal = TextSplitter::with_defaults();
    assert!(normal.split("").is_empty());
}
