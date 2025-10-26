{
  description = "Dev shell with CBMC and Python 3";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.flake-utils.url = "github:numtide/flake-utils";

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };
      in
      {
        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            cbmc # includes cbmc, goto-cc, goto-instrument, etc.
            python3 # current default python (e.g., 3.12 on unstable)
          ];

          # Optional: helpful prompt & quick tip for venv (purely cosmetic)
          shellHook = ''
            echo "CBMC: $(cbmc --version | head -n1)"
            echo "Python: $(python3 --version)"
          '';
        };

        # Optional: expose cbmc as the default package (handy for `nix run`)
        packages.default = pkgs.cbmc;
      }
    );
}
