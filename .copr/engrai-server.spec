# Disable debuginfo and binary stripping since the bundle is precompiled with PyInstaller
%global debug_package %{nil}
%define _build_id_links none
%global __os_install_post %{nil}
# The bundle's private libraries must not satisfy other packages' dependencies
%global __provides_exclude_from ^%{_libdir}/%{name}/.*$
%global release_url https://github.com/va-desai-dev/ENGRAISERVER/releases/download/v%{version}

Name:           engrai-server
Version:        1.1.0
Release:        1%{?dist}
Summary:        Local AI inference server for text, embeddings, and image generation

License:        AGPL-3.0-only
URL:            https://engrai.app/server

# Exact asset filenames uploaded by your GitHub Actions release job
Source0:        %{release_url}/engrai-server-linux-x86_64-cpu.tar.gz
Source1:        %{release_url}/engrai-server-linux-aarch64-cpu.tar.gz
Source2:        %{release_url}/engrai-server-linux-x86_64-cpu.tar.gz.sha256
Source3:        %{release_url}/engrai-server-linux-aarch64-cpu.tar.gz.sha256

ExclusiveArch:  x86_64 aarch64

%description
ENGRAI Server is a unified local inference gateway supporting GGUF text models,
embeddings, and image generation with stable-diffusion.cpp. This package
contains the CPU engines.

%prep
(cd %{_sourcedir} && sha256sum --check engrai-server-linux-%{_target_cpu}-cpu.tar.gz.sha256)
%ifarch x86_64
%setup -q -c -T -a 0
%endif
%ifarch aarch64
%setup -q -c -T -a 1
%endif

%install
rm -rf %{buildroot}
mkdir -p %{buildroot}%{_libdir}/%{name}
mkdir -p %{buildroot}%{_bindir}

# Locate the extracted engrai-server executable regardless of top-level folder structure
BIN_PATH=$(find . -type f -name "engrai-server" -perm -u+x | head -n 1)
BUNDLE_DIR=$(dirname "$BIN_PATH")

cp -a "$BUNDLE_DIR"/. %{buildroot}%{_libdir}/%{name}/
ln -s %{_libdir}/%{name}/engrai-server %{buildroot}%{_bindir}/engrai-server

%files
%license engrai-server/LICENSE.md
%license engrai-server/ACKNOWLEDGEMENTS.md
%license engrai-server/PYTHON-LICENSE.txt
%{_bindir}/engrai-server
%{_libdir}/%{name}

%changelog
* Sun Dec 13 2026 Vedant Desai <dev@engrai.app> - 1.1.0-1
- Initial RPM package release for Fedora
