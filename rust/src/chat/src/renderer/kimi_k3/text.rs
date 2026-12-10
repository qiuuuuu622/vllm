// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Checkpoint tokenization boundaries, measured in Unicode characters.

const MAX_ENCODE_CHARS: usize = 400_000;
const MAX_CONSECUTIVE_CHARS: usize = 25_000;

/// Preserve `tokenization_kimi.py::_encode_text_piece` chunk boundaries.
pub(super) fn chunks(text: &str) -> impl Iterator<Item = &str> {
    let mut chars = text.char_indices().peekable();
    let mut start = 0;
    let mut block_chars = 0;
    std::iter::from_fn(move || {
        if start == text.len() {
            return None;
        }
        let mut run_length = 0;
        let mut was_space = None;
        let mut end = text.len();
        while let Some(&(offset, ch)) = chars.peek() {
            if block_chars == MAX_ENCODE_CHARS {
                block_chars = 0;
                end = offset;
                break;
            }
            // Python's str.isspace also includes these four C0 separators.
            let is_space = ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch);
            run_length = if was_space == Some(is_space) {
                run_length + 1
            } else {
                1
            };
            if run_length > MAX_CONSECUTIVE_CHARS {
                end = offset;
                break;
            }
            was_space = Some(is_space);
            block_chars += 1;
            chars.next();
        }
        let chunk = &text[start..end];
        start = end;
        Some(chunk)
    })
}

#[cfg(test)]
mod tests {
    use super::chunks;

    #[test]
    fn kimi_chunks_count_characters_and_reset_runs_at_block_boundaries() {
        let text = "中".repeat(400_001);
        let lengths: Vec<_> = chunks(&text).map(|part| part.chars().count()).collect();
        assert_eq!(lengths, [vec![25_000; 16], vec![1]].concat());
        assert_eq!(chunks(&text).collect::<String>(), text);

        let text = format!("{}{}", "a ".repeat(199_999), "中".repeat(25_002));
        assert_eq!(
            chunks(&text).map(|part| part.chars().count()).collect::<Vec<_>>(),
            [400_000, 25_000]
        );
    }

    #[test]
    fn kimi_chunks_use_python_whitespace_and_keep_empty_input_empty() {
        for separator in ['\u{1c}', '\u{1d}', '\u{1e}', '\u{1f}', '\u{85}', '\u{3000}'] {
            let text = format!("{}{separator}a", "a".repeat(25_000));
            assert_eq!(chunks(&text).collect::<Vec<_>>(), [&text]);
        }
        assert_eq!(chunks("").count(), 0);
    }
}
