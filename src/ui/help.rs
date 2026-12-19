//! In-app searchable Knowledge Base wiki drawer.

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, col, el, hairline, row, text};

use crate::State;
use crate::docs_kb;
use crate::ui::widgets::{field_input, tip};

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

    let search_box = tip(
        field_input(
            "kb-search-input",
            &s.kb_search,
            "Search wiki (models, bf16, torch, wan, offload)...",
            t,
        )
        .on_edit(|s: &mut State| &mut s.kb_search),
        tips,
        "Filter Knowledge Base articles by keyword, model name, error message, or setting name",
    );

    let mut toc = col()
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
        );

    if matching.is_empty() {
        toc = toc.child(
            text("No matching articles. Try searching 'flux', 'wan', 'bfloat16', 'torch', or 'llama'.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for article in &matching {
            let is_cur = article.id == active_article.id;
            let art_id = article.id;
            toc = toc.child(tip(
                el().key(format!("kb-toc-{}", article.id))
                    .role("button")
                    .label(article.title)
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

    let mut page = col()
        .key(format!("kb-article-{}", active_article.id))
        .w_full()
        .padding(12.0)
        .gap(10.0)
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
        .child(
            text(active_article.summary)
                .font(type_::BODY)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(hairline(t.separator));

    for sec in active_article.sections {
        page = page.child(
            col()
                .w_full()
                .gap(4.0)
                .child(text(sec.heading).font(type_::LABEL).color(t.text).wrap())
                .child(
                    text(sec.body)
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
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
        .child(search_box)
        .child(toc)
        .child(page)
}
