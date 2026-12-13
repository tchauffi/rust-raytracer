// ACM two-column template, styled after acmart's `sigconf` format.
// Self-contained: no packages. Fonts (Libertinus, Inconsolata) come from the Nix dev shell
// via TYPST_FONT_PATHS.

#let serif = ("Libertinus Serif",)
#let sans = ("Libertinus Sans",)
#let mono = ("Inconsolata",)

// Author block: one centered cell per author.
#let author-grid(authors) = {
  let cols = calc.min(authors.len(), 3)
  grid(
    columns: (1fr,) * calc.max(cols, 1),
    row-gutter: 1.2em,
    ..authors.map(a => align(center, {
      text(font: sans, size: 11pt, a.name)
      for key in ("affiliation", "location") {
        if key in a { linebreak(); text(size: 9pt, a.at(key)) }
      }
      if "email" in a { linebreak(); text(size: 9pt, link("mailto:" + a.email, a.email)) }
    }))
  )
}

// Inline metadata paragraphs (CCS concepts, keywords) as in acmart.
#let meta-line(label, value) = par(first-line-indent: 0pt, spacing: 0.9em)[
  #text(font: sans, weight: "bold", label) #value
]

#let acmart(
  title: [Paper Title],
  short-title: none,
  subtitle: none,
  authors: (),
  abstract: none,
  ccs: none, // content, e.g. [*Computing methodologies* → Ray tracing.]
  keywords: (), // array of strings
  conference: none, // e.g. [AGR '26, December 2026, Somewhere]
  page-numbers: true,
  font-size: 9pt,
  body,
) = {
  let short-title = if short-title == none { title } else { short-title }
  let names = authors.map(a => a.name)

  set document(title: title, author: names.map(n => if type(n) == str { n } else { "" }).filter(n => n != ""))

  set page(
    paper: "us-letter",
    margin: (x: 0.75in, top: 1in, bottom: 1in),
    columns: 2,
    header: context {
      if here().page() > 1 {
        set text(font: sans, size: 7pt)
        let left = if conference != none { conference } else { [] }
        let right = short-title
        if calc.even(here().page()) { left; h(1fr); right } else { right; h(1fr); left }
      }
    },
    footer: context {
      if page-numbers {
        set text(font: sans, size: 7pt)
        align(center, counter(page).display())
      }
    },
  )
  set columns(gutter: 24pt)

  set text(font: serif, size: font-size, lang: "en", hyphenate: true)
  set par(
    justify: true,
    leading: 0.42em,
    spacing: 0.42em,
    first-line-indent: (amount: 1em, all: false),
  )

  // Headings
  set heading(numbering: "1.1.1")
  show heading: set text(font: sans, size: font-size, weight: "bold")
  show heading: set block(above: 1.4em, below: 0.8em)
  show heading.where(level: 1): it => block(above: 1.6em, below: 0.9em, {
    if it.numbering != none { counter(heading).display(it.numbering); h(0.8em) }
    upper(it.body)
  })
  show heading.where(level: 2): it => block({
    if it.numbering != none { counter(heading).display(it.numbering); h(0.8em) }
    it.body
  })
  show heading.where(level: 3): it => {
    // Run-in heading, like acmart's \subsubsection.
    v(0.6em, weak: true)
    text(style: "italic", weight: "regular", font: serif, {
      if it.numbering != none { counter(heading).display(it.numbering); h(0.5em) }
      it.body
    })
    h(0.6em)
  }

  // Figures and tables
  show figure.caption: it => {
    set text(size: font-size)
    set par(first-line-indent: 0pt, justify: true)
    [#text(font: sans, weight: "bold")[#it.supplement #context it.counter.display(it.numbering):] #it.body]
  }
  show figure.where(kind: table): set figure.caption(position: top)
  set figure(gap: 0.8em)
  show figure: set block(above: 1.2em, below: 1.2em)
  set table(stroke: none, inset: (x: 5pt, y: 3pt))

  // Equations, code, links
  set math.equation(numbering: "(1)")
  show math.equation: set text(font: "Libertinus Math")
  show raw: set text(font: mono, size: 1.1em)
  show raw.where(block: true): set block(width: 100%, inset: (y: 3pt))
  show link: it => it
  set list(indent: 0.5em)
  set enum(indent: 0.5em)

  // Bibliography
  show bibliography: set text(size: 7pt)
  show bibliography: set par(spacing: 0.5em, first-line-indent: 0pt)
  set bibliography(style: "association-for-computing-machinery", title: [References])

  // Title block, full width across both columns.
  place(top + center, scope: "parent", float: true, clearance: 2.2em, {
    set par(first-line-indent: 0pt, justify: false)
    text(font: sans, size: 17pt, weight: "bold", title)
    if subtitle != none { linebreak(); v(0.2em); text(font: sans, size: 12pt, subtitle) }
    v(1.4em)
    author-grid(authors)
  })

  // Front matter in the first column.
  if abstract != none {
    heading(level: 1, numbering: none, outlined: false)[Abstract]
    abstract
  }
  if ccs != none { v(0.6em); meta-line([CCS Concepts:], ccs) }
  if keywords.len() > 0 { meta-line([Keywords:], keywords.join(", ")) }

  body
}
