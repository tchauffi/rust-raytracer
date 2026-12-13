#import "template.typ": acmart

#show: acmart.with(
  title: [Comparison of Acceleration structures in,
  short-title: [A Physically Based Raytracer in Rust],
  authors: (
    (name: "Author Name", affiliation: [University], location: [City, Country], email: "author@example.com"),
  ),
  conference: [Advanced Graphics, 2026],
  abstract: [
    #lorem(70)
  ],
  ccs: [• *Computing methodologies* → Ray tracing; Rendering.],
  keywords: ("ray tracing", "path tracing", "acceleration structures"),
)

= Introduction
Light transport is governed by the rendering equation @kajiya1986:
$ L_o (x, omega_o) = L_e (x, omega_o) + integral_Omega f_r (x, omega_i, omega_o) L_i (x, omega_i) (omega_i dot n) dif omega_i $ <eq:rendering>
We estimate @eq:rendering with Monte Carlo integration, following @pharr2023pbrt.
#lorem(60)

= Related Work
#lorem(90)

= Method <sec:method>
== Acceleration Structures
#lorem(70)

=== Construction.
#lorem(50)

== Materials
#lorem(60)

```rust
fn reflect(v: Vec3, n: Vec3) -> Vec3 {
    v - 2.0 * v.dot(n) * n
}
```

= Results
#figure(
  rect(width: 100%, height: 9em, fill: luma(230)),
  caption: [Placeholder render. Put images in `report/figures/` and use `image("figures/...")`.],
) <fig:render>

@fig:render shows a render; @tab:timings lists build and render times.

#figure(
  table(
    columns: 3,
    align: (left, right, right),
    table.hline(),
    table.header[*Scene*][*Build (ms)*][*Render (s)*],
    table.hline(stroke: 0.5pt),
    [Cornell box], [1.2], [4.8],
    [Bathroom], [38.0], [61.3],
    table.hline(),
  ),
  caption: [Acceleration structure build and render times.],
) <tab:timings>

#lorem(120)

= Conclusion
#lorem(60)

#bibliography("refs.bib")
