//! Minimal end-to-end example.
//!
//! Run with:
//!
//! ```sh
//! cargo run --example chunk_document
//! ```

use llm_token_split::{SplitOptions, TextSplitter};

fn main() {
    let document = "Retrieval-augmented generation feeds relevant context to a \
        language model at query time. Because context windows are finite, long \
        documents must be broken into smaller, overlapping pieces so that no \
        idea is split awkwardly across a boundary.";

    let splitter = TextSplitter::new(SplitOptions {
        chunk_size: 80,
        overlap: 16,
    });

    println!(
        "Document is {} characters; expecting {} chunks.\n",
        document.chars().count(),
        splitter.chunk_count_for(document)
    );

    for chunk in splitter.split(document) {
        println!(
            "chunk #{} [{}..{}]: {}",
            chunk.index, chunk.start_char, chunk.end_char, chunk.text
        );
    }
}
