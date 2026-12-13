{
  description = "Development environment for rust-raytracer (native + WASM)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, rust-overlay, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ (import rust-overlay) ];
        };

        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          extensions = [ "rust-src" "rust-analyzer" "clippy" "rustfmt" ];
          targets = [ "wasm32-unknown-unknown" ];
        };

        # Libraries that winit/wgpu dlopen at runtime on Linux.
        runtimeLibs = with pkgs; pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [
          vulkan-loader
          libxkbcommon
          wayland
          libx11
          libxcursor
          libxi
          libxrandr
        ];

        # Fonts for the Typst report template (acmart-style: Libertinus + Inconsolata).
        typstFonts = [ pkgs.libertinus pkgs.inconsolata ];
      in
      {
        # NB: the `//` must be inside the mkShell argument. Applied to mkShell's
        # result it only adds an attribute to the finished derivation, so
        # LD_LIBRARY_PATH never reaches the shell and wgpu can't dlopen libvulkan.
        devShells.default = pkgs.mkShell ({
          nativeBuildInputs = [ pkgs.pkg-config ];

          buildInputs = [
            rustToolchain
            pkgs.trunk
            pkgs.wasm-pack
            pkgs.wasm-bindgen-cli
            pkgs.pre-commit
            pkgs.git-lfs
            pkgs.python3
            pkgs.typst
            pkgs.tinymist
          ] ++ runtimeLibs;

          TYPST_FONT_PATHS = pkgs.lib.concatMapStringsSep ":" (f: "${f}/share/fonts") typstFonts;

          RUST_SRC_PATH = "${rustToolchain}/lib/rustlib/src/rust/library";
        } // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath runtimeLibs;
        });

        formatter = pkgs.nixpkgs-fmt;
      });
}
