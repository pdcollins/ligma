//! In-app searchable Knowledge Base wiki drawer with Markdown rendering.

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, ScrollSpec, Span, TextEdit, col, el, hairline, rich, row, text};

use crate::State;
use crate::docs_kb;
use crate::ui::widgets::{field_input, tip};

#[derive(Clone, Debug, PartialEq, Eq)]
enum MdBlock {
    Heading { level: u8, text: String },
    Paragraph(String),
    Bullet { indent: usize, text: String },
    Ordered { marker: String, text: String },
    CodeBlock(String),
}

fn parse_ordered_prefix(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0 && i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1] == b' ' {
        Some((&s[..=i], &s[i + 2..]))
    } else {
        None
    }
}

fn parse_bullet_prefix(line: &str) -> Option<(usize, &str)> {
    let leading_spaces = line.len() - line.trim_start_matches(' ').len();
    let trimmed = &line[leading_spaces..];
    let rest = trimmed
        .strip_prefix("• ")
        .or_else(|| trimmed.strip_prefix("- "))
        .or_else(|| trimmed.strip_prefix("* "))?;
    Some((leading_spaces / 2, rest))
}

fn parse_markdown_blocks(input: &str) -> Vec<MdBlock> {
    let mut blocks = Vec::new();
    let mut in_code = false;
    let mut code_lines: Vec<&str> = Vec::new();
    let mut para_lines: Vec<&str> = Vec::new();

    let flush_para = |para_lines: &mut Vec<&str>, blocks: &mut Vec<MdBlock>| {
        if !para_lines.is_empty() {
            blocks.push(MdBlock::Paragraph(para_lines.join(" ")));
            para_lines.clear();
        }
    };

    for raw_line in input.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            flush_para(&mut para_lines, &mut blocks);
            if in_code {
                blocks.push(MdBlock::CodeBlock(code_lines.join("\n")));
                code_lines.clear();
                in_code = false;
            } else {
                in_code = true;
            }
            continue;
        }
        if in_code {
            code_lines.push(raw_line);
            continue;
        }
        if trimmed.is_empty() {
            flush_para(&mut para_lines, &mut blocks);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("### ") {
            flush_para(&mut para_lines, &mut blocks);
            blocks.push(MdBlock::Heading {
                level: 3,
                text: rest.to_owned(),
            });
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("## ") {
            flush_para(&mut para_lines, &mut blocks);
            blocks.push(MdBlock::Heading {
                level: 2,
                text: rest.to_owned(),
            });
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# ") {
            flush_para(&mut para_lines, &mut blocks);
            blocks.push(MdBlock::Heading {
                level: 1,
                text: rest.to_owned(),
            });
            continue;
        }
        if let Some((indent, rest)) = parse_bullet_prefix(raw_line) {
            flush_para(&mut para_lines, &mut blocks);
            blocks.push(MdBlock::Bullet {
                indent,
                text: rest.to_owned(),
            });
            continue;
        }
        if let Some((marker, rest)) = parse_ordered_prefix(trimmed) {
            flush_para(&mut para_lines, &mut blocks);
            blocks.push(MdBlock::Ordered {
                marker: marker.to_owned(),
                text: rest.to_owned(),
            });
            continue;
        }
        para_lines.push(trimmed);
    }

    if in_code && !code_lines.is_empty() {
        blocks.push(MdBlock::CodeBlock(code_lines.join("\n")));
    }
    flush_para(&mut para_lines, &mut blocks);
    blocks
}

/// Parses inline Markdown (`code`, **bold**, *italic*) into plain text and Rune [`Span`]s.
fn parse_inline_markdown(input: &str, t: Theme) -> (String, Vec<Span>) {
    let mut out = String::with_capacity(input.len());
    let mut spans = Vec::new();
    let mut i = 0;

    while i < input.len() {
        let rest = &input[i..];

        // Inline code: `...`
        if let Some(after_tick) = rest.strip_prefix('`')
            && let Some(end_rel) = after_tick.find('`')
            && end_rel > 0
        {
            let code = &after_tick[..end_rel];
            let start = out.len();
            out.push_str(code);
            let end = out.len();
            spans.push(
                Span::new(start, end)
                    .mono()
                    .size(12.0)
                    .color(t.text)
                    .bg(t.control_track, 2.0),
            );
            i += 1 + end_rel + 1;
            continue;
        }

        // Bold: **...**
        if let Some(after_stars) = rest.strip_prefix("**")
            && let Some(end_rel) = after_stars.find("**")
            && end_rel > 0
        {
            let inner = &after_stars[..end_rel];
            let start = out.len();
            out.push_str(inner);
            let end = out.len();
            spans.push(Span::new(start, end).bold().color(t.text));
            i += 2 + end_rel + 2;
            continue;
        }

        // Italic: *...* (must not start with space or '*')
        if let Some(after_star) = rest.strip_prefix('*')
            && !after_star.starts_with('*')
            && !after_star.starts_with(' ')
            && let Some(end_rel) = after_star.find('*')
            && end_rel > 0
            && !after_star[..end_rel].ends_with(' ')
        {
            let inner = &after_star[..end_rel];
            let start = out.len();
            out.push_str(inner);
            let end = out.len();
            spans.push(Span::new(start, end).italic());
            i += 1 + end_rel + 1;
            continue;
        }

        let Some(ch) = rest.chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, spans)
}

fn render_inline_md(input: &str, t: Theme) -> El {
    let (plain, spans) = parse_inline_markdown(input, t);
    rich(plain, spans)
        .font(type_::BODY)
        .color(t.text_secondary)
        .selectable(true)
}

fn render_markdown_body(body: &str, t: Theme, accent: Color) -> El {
    let mut container = col().w_full().gap(6.0);
    for block in parse_markdown_blocks(body) {
        let node = match block {
            MdBlock::Heading { level, text: h } => {
                let style = if level <= 1 {
                    type_::TITLE
                } else {
                    type_::LABEL
                };
                text(h).font(style).color(t.text).wrap()
            }
            MdBlock::Paragraph(p) => render_inline_md(&p, t).w_full(),
            MdBlock::Bullet { indent, text: item } => {
                let is_nested = indent > 0;
                let glyph = if is_nested { "◦" } else { "•" };
                let glyph_color = if is_nested { t.text_secondary } else { accent };
                row()
                    .w_full()
                    .pl(if is_nested { 14.0 } else { 2.0 })
                    .gap(6.0)
                    .child(text(glyph).font(type_::BODY).color(glyph_color))
                    .child(render_inline_md(&item, t).grow(1.0).min_w(0.0))
            }
            MdBlock::Ordered { marker, text: item } => row()
                .w_full()
                .pl(2.0)
                .gap(6.0)
                .child(text(marker).font(type_::MONO_CAPTION).color(accent))
                .child(render_inline_md(&item, t).grow(1.0).min_w(0.0)),
            MdBlock::CodeBlock(code) => col()
                .w_full()
                .padding(8.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, t.card_border)
                .child(
                    text(code)
                        .font(type_::MONO_CAPTION)
                        .color(t.text)
                        .wrap()
                        .selectable(true),
                ),
        };
        container = container.child(node);
    }
    container
}

pub(crate) fn help_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let matching = docs_kb::search_articles(&s.kb_search.text);
    let active_article = if matching.iter().any(|a| a.id == s.kb_article_id) {
        docs_kb::find_article(&s.kb_article_id)
    } else if let Some(first) = matching.first() {
        first
    } else {
        docs_kb::find_article(&s.kb_article_id)
    };

    let mut search_row = row().w_full().items_center().gap(4.0).child(
        tip(
            field_input(
                "kb-search-input",
                &s.kb_search,
                "Search wiki (models, bf16, torch, wan, offload)...",
                t,
            )
            .grow(1.0)
            .min_w(0.0)
            .on_edit(|s: &mut State| &mut s.kb_search),
            tips,
            "Filter Knowledge Base articles by keyword, model name, error message, or setting name",
        )
        .grow(1.0)
        .min_w(0.0),
    );
    if !s.kb_search.text.is_empty() {
        search_row = search_row.child(tip(
            el().key("kb-search-clear")
                .role("button")
                .label("Clear Knowledge Base search")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(24.0, 24.0)
                .radius(4.0)
                .center()
                .fill(t.control_track)
                .hover_fill(t.hover)
                .on_press(|s: &mut State| {
                    s.kb_search = TextEdit::new("");
                })
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Clear search filter",
        ));
    }

    let mut toc_list = col()
        .key("kb-toc-list")
        .w_full()
        .max_h(190.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .gap(4.0);

    if matching.is_empty() {
        toc_list = toc_list.child(
            text("No matching articles. Try searching 'flux', 'wan', 'bfloat16', 'torch', or 'llama'.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for article in &matching {
            let is_cur = article.id == active_article.id;
            let art_id = article.id;
            toc_list = toc_list.child(tip(
                el().key(format!("kb-toc-{}", article.id))
                    .role("button")
                    .label(article.title)
                    .a11y_selected(is_cur)
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(8.0)
                    .py(5.0)
                    .radius(4.0)
                    .fill(if is_cur {
                        accent.alpha(0.18)
                    } else {
                        t.control_track.alpha(0.02)
                    })
                    .hover_fill(t.hover)
                    .on_press(move |s: &mut State| {
                        s.kb_article_id = art_id.to_owned();
                    })
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(
                                text(article.title)
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::LABEL)
                                    .color(if is_cur { accent } else { t.text })
                                    .truncate(),
                            )
                            .child(
                                text(article.category)
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
                tips,
                article.summary,
            ));
        }
    }

    let toc = col()
        .key("kb-toc")
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            text(format!(
                "CONTENTS ({}/{})",
                matching.len(),
                docs_kb::KB_ARTICLES.len()
            ))
            .font(type_::SECTION)
            .color(t.text_secondary),
        )
        .child(toc_list);

    let mut page = col()
        .key(format!("kb-article-{}", active_article.id))
        .w_full()
        .padding(12.0)
        .gap(12.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            text(active_article.category.to_ascii_uppercase())
                .font(type_::MONO_CAPTION)
                .color(accent),
        )
        .child(
            text(active_article.title)
                .key("kb-article-title")
                .font(type_::TITLE)
                .color(t.text)
                .wrap(),
        )
        .child(render_inline_md(active_article.summary, t).w_full())
        .child(hairline(t.separator));

    for sec in active_article.sections {
        page = page.child(
            col()
                .w_full()
                .gap(6.0)
                .child(text(sec.heading).font(type_::LABEL).color(t.text).wrap())
                .child(render_markdown_body(sec.body, t, accent)),
        );
    }

    if !active_article.related.is_empty() {
        let mut links = row().w_full().flex_wrap().gap(6.0);
        for &rel_id in active_article.related {
            let rel = docs_kb::find_article(rel_id);
            links = links.child(tip(
                el().key(format!("kb-link-{rel_id}"))
                    .role("button")
                    .label(format!("Read {}", rel.title))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .fill(t.card)
                    .hover_fill(accent.alpha(0.20))
                    .border(1.0, t.card_border)
                    .on_press(move |s: &mut State| {
                        s.kb_article_id = rel_id.to_owned();
                    })
                    .child(
                        text(format!("-> {}", rel.title))
                            .font(type_::MONO_CAPTION)
                            .color(accent),
                    ),
                tips,
                rel.summary,
            ));
        }
        page = page
            .child(hairline(t.separator))
            .child(
                text("RELATED ARTICLES")
                    .font(type_::SECTION)
                    .color(t.text_secondary),
            )
            .child(links);
    }

    col()
        .key("help-drawer")
        .w_full()
        .gap(10.0)
        .child(search_row)
        .child(toc)
        .child(page)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::tok;

    #[test]
    fn parses_inline_code_bold_and_italic_without_raw_delimiters() {
        let t = tok::theme(true);
        let (plain, spans) = parse_inline_markdown(
            "Use `diffusers` with **Expand Now** and *italic* (`*mmproj*.gguf`).",
            t,
        );
        assert_eq!(
            plain,
            "Use diffusers with Expand Now and italic (*mmproj*.gguf)."
        );
        assert_eq!(spans.len(), 4);
        assert!(spans[0].mono);
        assert_eq!(
            &plain[spans[0].start as usize..spans[0].end as usize],
            "diffusers"
        );
        assert_eq!(spans[1].weight, Some(600.0));
        assert_eq!(
            &plain[spans[1].start as usize..spans[1].end as usize],
            "Expand Now"
        );
        assert!(spans[2].italic);
        assert_eq!(
            &plain[spans[2].start as usize..spans[2].end as usize],
            "italic"
        );
        assert!(spans[3].mono);
        assert_eq!(
            &plain[spans[3].start as usize..spans[3].end as usize],
            "*mmproj*.gguf"
        );
    }

    #[test]
    fn parses_paragraphs_bullets_nested_bullets_ordered_and_code_blocks() {
        let sample = concat!(
            "Intro line.\n",
            "• Top bullet\n",
            "  - Nested item\n",
            "1. First step\n",
            "2. Second step\n",
            "```\n",
            "cargo test\n",
            "```",
        );
        let blocks = parse_markdown_blocks(sample);
        assert_eq!(
            blocks,
            vec![
                MdBlock::Paragraph("Intro line.".to_owned()),
                MdBlock::Bullet {
                    indent: 0,
                    text: "Top bullet".to_owned(),
                },
                MdBlock::Bullet {
                    indent: 1,
                    text: "Nested item".to_owned(),
                },
                MdBlock::Ordered {
                    marker: "1.".to_owned(),
                    text: "First step".to_owned(),
                },
                MdBlock::Ordered {
                    marker: "2.".to_owned(),
                    text: "Second step".to_owned(),
                },
                MdBlock::CodeBlock("cargo test".to_owned()),
            ]
        );
    }
}
