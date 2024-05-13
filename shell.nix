# Generates a development environment
#
# Usage examples:
#
# To create a dev environment:
#
#   nix-shell
#
# With clang:
#
#   nix-shell --argstr compilerUsed clang
#
{ withEonclient ? false, compilerUsed ? "gcc" }:
let
  sources = import ./nix/sources.nix;
  pkgs = import sources.nixpkgs { };
  compilerEnv = (
    if compilerUsed == "gcc" then pkgs.gcc10Stdenv
    else if compilerUsed == "clang" then pkgs.clang12Stdenv
    else pkgs.stdenv
  );
  mach-nix = import (
    builtins.fetchGit {
      url = "https://github.com/DavHau/mach-nix.git";
      ref = "refs/tags/3.3.0";
    }
  ) {
    pkgs = pkgs;
    python = "python38";
    stdenv = compilerEnv;
  };
  customPython = mach-nix.mkPython {
    requirements = builtins.readFile ./requirements.txt;
  };
  mkShellNewEnv = pkgs.mkShell.override { stdenv = compilerEnv; };
  doxygen191 = pkgs.doxygen.overrideAttrs (_: rec {
  name = "doxygen-1.9.1";
  src = pkgs.fetchurl {
    urls = [
      "mirror://sourceforge/doxygen/${name}.src.tar.gz" # faster, with https, etc.
      "http://doxygen.nl/files/${name}.src.tar.gz"
    ];
    sha256 = "1lcif1qi20gf04qyjrx7x367669g17vz2ilgi4cmamp1whdsxbk7";
  };
  });
  eigen339 = pkgs.eigen.overrideAttrs (old: rec {
    version = "3.3.9";
    src = pkgs.fetchFromGitLab {
      owner = "libeigen";
      repo = "eigen";
      rev    = "${version}";
      sha256 = "0m4h9fd5s1pzpncy17r3w0b5a6ywqjajmnr720ndb7fc4bn0dhi4";
    };
    # From https://github.com/foolnotion/aoc2020/blob/master/eigen_include_dir.patch
    patches = [ ./eigen_include_dir.patch ];
  });
  fmt881 = (pkgs.fmt.override{stdenv = compilerEnv; }).overrideAttrs (
    old: rec {
      version = "8.1.1";
      src = pkgs.fetchFromGitHub {
        owner = "fmtlib";
        repo = "fmt";
        rev = "${version}";
        sha256 = "sha256-leb2800CwdZMJRWF5b1Y9ocK0jXpOX/nwo95icDf308=";
      };
      doCheck = false;
    }
  );
  myGoogleTest = (pkgs.gtest.override{stdenv = compilerEnv;}).overrideAttrs(
    old: rec {
      version = "head_23-02-2022";
      src = pkgs.fetchFromGitHub {
        owner = "google";
        repo = "googletest";
        rev = "c9461a9b55ba954df0489bab6420eb297bed846b"; # 23-02-2022
        sha256 = "sha256-ulNckeHTorPDvnSd22Dqm2iADpveIyKcxlLduYbxxss=";
      };
      patches = [ ]; # Not needed anymore
      doCheck = false;
    }
  );
  myCmop = (
    if compilerUsed == "gcc" then (
      pkgs.wrapCC (
        pkgs.gcc10.cc.override {
          langFortran = true;
          langCC = true;
          langC = true;
          enableShared = true;
          enableMultilib = false;
          staticCompiler = false;
          profiledCompiler = false;
        }
      )
    )
    else if compilerUsed == "clang" then (
      compilerEnv
    ) else pkgs.stdEnv
  );
  mycompiler = (
    if compilerUsed == "gcc" then (
      myCmop.overrideAttrs (
        old: rec {
          hardeningEnable = [ "pic" ];
        }
      )
    ) else myCmop
  );
  # Can't use nix lldb on macos, must use native
  notDarwin = pkgs.lib.optionals (! pkgs.stdenv.isDarwin ) [ pkgs.lldb pkgs.mold ];
  isDarwin = pkgs.lib.optionals (pkgs.stdenv.isDarwin) (with pkgs.darwin; [ cctools ]);
 # CoreFoundation CoreServices Foundation
  compilerpkg = (if compilerUsed == "clang" then pkgs.clang_12 else myCmop);
in mkShellNewEnv {
  nativeBuildInputs = [ pkgs.cmake ];
  buildInputs = with pkgs; [
    notDarwin
    isDarwin
    bashInteractive
    which
    meson ninja pkg-config cmake
    eigen339
    myGoogleTest
    fmt881
    doxygen191
    compilerpkg # myCmop has gfortran, if clang then grab that too
    (if compilerUsed == "clang" then gfortran else null)
    customPython
  ];
}
