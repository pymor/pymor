DOCKER ?= docker
THIS_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

CI_CURRENT_IMAGE_TAG := $(shell cat $(THIS_DIR)/docker/Dockerfile.ci-current $(THIS_DIR)/requirements-ci-current.txt | sha256sum | cut -d " " -f 1)
CI_OLDEST_IMAGE_TAG  := $(shell cat $(THIS_DIR)/docker/Dockerfile.ci-oldest  $(THIS_DIR)/requirements-ci-oldest.txt  | sha256sum | cut -d " " -f 1)
CI_FENICS_IMAGE_TAG  := $(shell cat $(THIS_DIR)/docker/Dockerfile.ci-fenics  $(THIS_DIR)/requirements-ci-fenics.txt  | sha256sum | cut -d " " -f 1)
CI_FENICSX_IMAGE_TAG := $(shell cat $(THIS_DIR)/docker/Dockerfile.ci-fenicsx $(THIS_DIR)/requirements-ci-fenicsx.txt | sha256sum | cut -d " " -f 1)

CI_CURRENT_IMAGE_TARGET_TAG := $(or $(TARGET_TAG),$(CI_CURRENT_IMAGE_TAG))
CI_OLDEST_IMAGE_TARGET_TAG  := $(or $(TARGET_TAG),$(CI_OLDEST_IMAGE_TAG))
CI_FENICS_IMAGE_TARGET_TAG  := $(or $(TARGET_TAG),$(CI_FENICS_IMAGE_TAG))
CI_FENICSX_IMAGE_TARGET_TAG := $(or $(TARGET_TAG),$(CI_FENICSX_IMAGE_TAG))

CI_PREFLIGHT_IMAGE_TARGET_TAG  := $(or $(TARGET_TAG),latest)


PANDOC_MAJOR=$(shell ( which pandoc && pandoc --version | head  -n1 | cut -d ' ' -f 2 | cut -d '.' -f 1)) || echo "pandoc missing")
ifeq ($(PANDOC_MAJOR),1)
	PANDOC_FORMAT=-f markdown_github
endif

.PHONY: README test docs help

# The following self-documenting help target is inspired by https://marmelab.com/blog/2016/02/29/auto-documented-makefile.html.
help: ## print this help prompt
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "%-30s %s\n", $$1, $$2}'

README.html: README.md
	pandoc $(PANDOC_FORMAT) -t html $< > $@

README: README.html ## convert README.md to other formats

test: ## run tests
	xvfb-run pytest

docs: ## build the docs
	PYTHONPATH=${PWD}/src/:${PYTHONPATH} python ./docs/generate_demo_docs.py
	PYTHONPATH=${PWD}/src/:${PYTHONPATH} make -C docs html
	./docs/fix_myst_in_notebooks.sh

ci_preflight_image: ## build CI image used in preflight stage
	$(DOCKER) build -t pymor/ci-preflight -f $(THIS_DIR)/docker/Dockerfile.ci-preflight $(THIS_DIR)

CI_EXTRAS= \
	--extra ann \
	--extra dev \
	--extra gmsh \
	--extra gui \
	--extra ipyparallel \
	--extra jupyter \
	--extra mpi \
	--extra ngsolve \
	--extra pooch \
	--extra scikit-fem \
	--extra scikit-learn \
	--extra slycot \
	--extra vtk

ci_current_requirements:
	uv pip compile  \
		$(CI_EXTRAS) \
		--extra docs-additional \
		--python-version 3.14 \
		--python-platform x86_64-manylinux_2_31 \
		--extra-index-url https://download.pytorch.org/whl/cpu \
		--index-strategy unsafe-best-match \
		--emit-index-url \
		-o requirements-ci-current.txt \
		./pyproject.toml

ci_oldest_requirements:
	uv pip compile  \
		$(CI_EXTRAS) \
		--python-version 3.12 \
		--python-platform x86_64-manylinux_2_31 \
		--extra-index-url https://download.pytorch.org/whl/cpu \
		--index-strategy unsafe-best-match \
		--emit-index-url \
		-o requirements-ci-oldest.txt \
		./pyproject.toml ./requirements-ci-oldest-pins.in

ci_fenics_requirements:
	uv pip compile  \
		--extra docs_additional \
		--extra dev \
		--extra ann \
		--extra ipyparallel \
		--extra scikit-learn \
		--python-version 3.12 \
		--python-platform x86_64-manylinux_2_31 \
		--extra-index-url https://download.pytorch.org/whl/cpu \
		--index-strategy unsafe-best-match \
		--emit-index-url \
		-o requirements-ci-fenics.txt \
		./pyproject.toml ./requirements-ci-fenics-pins.in

ci_fenicsx_requirements:
	uv pip compile  \
		--extra docs_additional \
		--extra dev \
		--extra ann \
		--extra ipyparallel \
		--extra mpi \
		--python-version 3.12 \
		--python-platform x86_64-manylinux_2_31 \
		--extra-index-url https://download.pytorch.org/whl/cpu \
		--index-strategy unsafe-best-match \
		--emit-index-url \
		-o requirements-ci-fenicsx.txt \
		./pyproject.toml

CONDA_EXTRAS = \
	--extras ci-conda \
	--extras dev \
	--extras gui \
	--extras ipyparallel \
	--extras jupyter \
	--extras pooch \
	--extras slycot \
	--extras vtk
	# ngsolve, scikit-fem (no recent version) not available as conda-forge packages
	# pytorch not available for win64
	# docs-additional not needed
	# gmsh is incompatible with pyside6>=6.4.3 needed for windows ci not to hang
	# mpi segfaults on windows

ci_conda_requirements:
	conda-lock --micromamba -c conda-forge --filter-extras $(CONDA_EXTRAS) -f conda-base.yml -f pyproject.toml
	conda-lock render $(CONDA_EXTRAS)

ci_requirements: ci_current_requirements ci_oldest_requirements ci_fenics_requirements ci_fenicsx_requirements ci_conda_requirements ## build the CI requirement files

ci_current_image:
	$(DOCKER) build -t pymor/ci-current:$(CI_CURRENT_IMAGE_TAG) -f $(THIS_DIR)/docker/Dockerfile.ci-current $(THIS_DIR)

ci_oldest_image:
	$(DOCKER) build -t pymor/ci-oldest:$(CI_OLDEST_IMAGE_TAG) -f $(THIS_DIR)/docker/Dockerfile.ci-oldest $(THIS_DIR)

ci_fenics_image:
	$(DOCKER) build -t pymor/ci-fenics:$(CI_FENICS_IMAGE_TAG) -f $(THIS_DIR)/docker/Dockerfile.ci-fenics $(THIS_DIR)

ci_fenicsx_image:
	$(DOCKER) build -t pymor/ci-fenicsx:$(CI_FENICSX_IMAGE_TAG) -f $(THIS_DIR)/docker/Dockerfile.ci-fenicsx $(THIS_DIR)

ci_images: ci_current_image ci_oldest_image ci_fenics_image ci_fenicsx_image ## build the Docker CI images


ci_current_image_pull:  ## pull 'current' CI image from zivgitlab.wwu.io
	$(DOCKER) pull zivgitlab.wwu.io/pymor/pymor/ci-current:$(CI_CURRENT_IMAGE_TAG)

ci_oldest_image_pull:  ## pull 'oldest' CI image from zivgitlab.wwu.io
	$(DOCKER) pull zivgitlab.wwu.io/pymor/pymor/ci-oldest:$(CI_OLDEST_IMAGE_TAG)

ci_fenics_image_pull:  ## pull 'fenics' CI image from zivgitlab.wwu.io
	$(DOCKER) pull zivgitlab.wwu.io/pymor/pymor/ci-fenics:$(CI_FENICS_IMAGE_TAG)

ci_fenicsx_image_pull:  ## pull 'fenicsx' CI image from zivgitlab.wwu.io
	$(DOCKER) pull zivgitlab.wwu.io/pymor/pymor/ci-fenicsx:$(CI_FENICSX_IMAGE_TAG)

ci_images_pull: ci_current_image_pull ci_oldest_image_pull ci_fenics_image_pull ci_fenicsx_image_pull  ## pull all CI images from zivgitlab.wwu.io


ci_current_image_push:
	$(DOCKER) login $(DOCKER_LOGIN_ARGS) zivgitlab.wwu.io
	$(DOCKER) push pymor/ci-current:$(CI_CURRENT_IMAGE_TAG) \
		zivgitlab.wwu.io/pymor/pymor/ci-current:$(CI_CURRENT_IMAGE_TARGET_TAG)

ci_oldest_image_push:
	$(DOCKER) login $(DOCKER_LOGIN_ARGS) zivgitlab.wwu.io
	$(DOCKER) push pymor/ci-oldest:$(CI_OLDEST_IMAGE_TAG) \
		zivgitlab.wwu.io/pymor/pymor/ci-oldest:$(CI_OLDEST_IMAGE_TARGET_TAG)

ci_fenics_image_push:
	$(DOCKER) login $(DOCKER_LOGIN_ARGS) zivgitlab.wwu.io
	$(DOCKER) push pymor/ci-fenics:$(CI_FENICS_IMAGE_TAG) \
		zivgitlab.wwu.io/pymor/pymor/ci-fenics:$(CI_FENICS_IMAGE_TARGET_TAG)

ci_fenicsx_image_push:
	$(DOCKER) login $(DOCKER_LOGIN_ARGS) zivgitlab.wwu.io
	$(DOCKER) push pymor/ci-fenicsx:$(CI_FENICSX_IMAGE_TAG) \
		zivgitlab.wwu.io/pymor/pymor/ci-fenicsx:$(CI_FENICSX_IMAGE_TARGET_TAG)

ci_preflight_image_push:
	$(DOCKER) login $(DOCKER_LOGIN_ARGS) zivgitlab.wwu.io
	$(DOCKER) push pymor/ci-preflight \
		zivgitlab.wwu.io/pymor/pymor/ci-preflight

ci_images_push: ci_current_image_push ci_oldest_image_push ci_fenics_image_push ci_fenicsx_image_push ## push the CI images to zivgitlab.wwu.io


ci_current_image_run:  ## run the 'current' CI image (needs to be pulled first)
	$(DOCKER) run --rm -it -v=$(THIS_DIR):/src pymor/ci-current:$(CI_CURRENT_IMAGE_TAG)

ci_oldest_image_run:  ## run the 'oldest' CI image (needs to be pulled first)
	$(DOCKER) run --rm -it -v=$(THIS_DIR):/src pymor/ci-oldest:$(CI_OLDEST_IMAGE_TAG)

ci_fenics_image_run:  ## run the 'fenics' CI image (needs to be pulled first)
	$(DOCKER) run --rm -it -v=$(THIS_DIR):/src pymor/ci-fenics:$(CI_FENICS_IMAGE_TAG)

ci_fenicsx_image_run:  ## run the 'fenicsx' CI image (needs to be pulled first)
	$(DOCKER) run --rm -it -v=$(THIS_DIR):/src pymor/ci-fenicsx:$(CI_FENICSX_IMAGE_TAG)


ci_current_image_run_notebook:  ## run jupyter in 'current' CI image (needs to be pulled first)
	$(DOCKER) run --rm -it -p 8888:8888 -v=$(THIS_DIR):/src pymor/ci-current:$(CI_CURRENT_IMAGE_TAG) \
		bash -c "pip install -e . && jupyter notebook --allow-root --ip=0.0.0.0"

ci_oldest_image_run_notebook:  ## run jupyter in 'oldest' CI image (needs to be pulled first)
	$(DOCKER) run --rm -it -p 8888:8888 -v=$(THIS_DIR):/src pymor/ci-oldest:$(CI_OLDEST_IMAGE_TAG) \
		bash -c "pip install -e . && jupyter notebook --allow-root --ip=0.0.0.0"
