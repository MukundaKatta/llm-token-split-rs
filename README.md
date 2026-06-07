# llm-token-split

[![CI](https://github.com/MukundaKatta/llm-token-split-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-token-split-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Split long text into **overlapping, character-based chunks** that fit inside an
LLM context window.

It is useful for RAG pipelines, agents, and any workflow that needs to feed a
long document to a model in pieces while preserving a bit of context at each
chunk boundary (the *overlap*).

The crate has **zero dependencies**, is UTF-8 safe (it splits on character
boundaries, never in the middle of a multi-byte codepoint), and exposes a tiny,
predictable API.

## How chunking works

Given a `chunk_size` and an `overlap`, the splitter slides a window over the
text. Each step advances by `chunk_size - overlap` characters, so adjacent
chunks share `overlap` characters:

```text
text:   a b c d e f g h i j        (chunk_size = 6, overlap = 2, step = 4)
chunk0: [a b c d e f]
chunk1:         [e f g h i j]
                 ^^^ shared overlap
```

The final chunk is truncated to the end of the text, so it may be shorter than
`chunk_size`.

## Installation

Add it to your `Cargo.toml`:

```toml
[dependencies]
llm-token-split = "0.1"
```

Or with cargo:

```sh
cargo add llm-token-split
```

## Usage

```rust
use llm_token_split::{SplitOptions, TextSplitter};

let splitter = TextSplitter::new(SplitOptions {
    chunk_size: 80,
    overlap: 16,
});

let document = "Retrieval-augmented generation feeds relevant context to a \
                language model at query time.";

// How many chunks will this produce?
let n = splitter.chunk_count_for(document);

// Produce the chunks, each carrying its index and character span.
for chunk in splitter.split(document) {
    println!(
        "chunk #{} [{}..{}]: {}",
        chunk.index, chunk.start_char, chunk.end_char, chunk.text
    );
}
assert_eq!(n, splitter.split(document).len());
```

Sensible defaults (`chunk_size = 512`, `overlap = 64`) are available via
`with_defaults`:

```rust
use llm_token_split::TextSplitter;

let splitter = TextSplitter::with_defaults();
let texts: Vec<String> = splitter.split_texts("some long text…");
```

A runnable version of this lives in [`examples/chunk_document.rs`](examples/chunk_document.rs):

```sh
cargo run --example chunk_document
```

## API

### `SplitOptions`

| Field        | Type    | Meaning                                            |
| ------------ | ------- | -------------------------------------------------- |
| `chunk_size` | `usize` | Maximum number of **characters** per chunk.        |
| `overlap`    | `usize` | Characters shared between adjacent chunks.          |

`SplitOptions::default()` returns `{ chunk_size: 512, overlap: 64 }`.

### `Chunk`

A single chunk produced by the splitter.

| Field        | Type     | Meaning                                            |
| ------------ | -------- | -------------------------------------------------- |
| `index`      | `usize`  | Zero-based position of the chunk in the sequence.  |
| `text`       | `String` | The chunk's text.                                  |
| `start_char` | `usize`  | Character offset (inclusive) into the source text. |
| `end_char`   | `usize`  | Character offset (exclusive) into the source text. |

### `TextSplitter`

| Method                          | Returns       | Description                                                                 |
| ------------------------------- | ------------- | --------------------------------------------------------------------------- |
| `new(opts: SplitOptions)`       | `TextSplitter`| Create a splitter with the given options.                                   |
| `with_defaults()`               | `TextSplitter`| Create a splitter with the default options.                                 |
| `split(text: &str)`             | `Vec<Chunk>`  | Split `text` into chunks.                                                    |
| `split_texts(text: &str)`       | `Vec<String>` | Like `split`, but returns only the chunk texts.                             |
| `chunk_count(text_len: usize)`  | `usize`       | Number of chunks for a text of `text_len` **characters**.                   |
| `chunk_count_for(text: &str)`   | `usize`       | Number of chunks for `text` (counts characters for you — prefer this one).  |

## Edge cases

- An empty input returns an empty `Vec`.
- A `chunk_size` of `0` returns an empty `Vec` (there is no meaningful chunk to
  produce).
- If `overlap >= chunk_size`, the step is clamped to `1` so the splitter always
  makes forward progress and never loops forever.
- `chunk_count` and `chunk_count_for` always agree with the length of the vector
  returned by `split`. Pass character counts, not byte lengths, to
  `chunk_count`; `chunk_count_for` does this for you.

## Development

```sh
cargo build
cargo test          # unit + integration + doc tests
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

## License

Licensed under the [MIT License](LICENSE).
