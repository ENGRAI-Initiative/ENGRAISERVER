# COPR runs this as root from the configured subdirectory, so locate the spec
# relative to this file rather than the current directory.
COPR_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
outdir ?= $(CURDIR)

.PHONY: srpm

# Archive names carry no version, so always download into a fresh directory;
# reusing one could package an older release.
srpm:
	command -v rpmbuild >/dev/null || dnf -y install rpm-build
	rpmbuild -bs "$(COPR_DIR)engrai-server.spec" \
		--undefine=_disable_source_fetch \
		--define "_sourcedir $$(mktemp -d)" \
		--define "_srcrpmdir $(outdir)"
