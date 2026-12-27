FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM python:3.14-slim-trixie
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/adapter
ENV UV_PROJECT_ENVIRONMENT=/opt/adapter/.venv
RUN --mount=type=bind,target=/src uv sync --project /src --locked --no-dev --no-cache --no-build
COPY cli.py core.py pkg_resources.py ./
ENV PATH="/opt/adapter/.venv/bin:$PATH" \
    MPLCONFIGDIR=/tmp/matplotlib \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1 \
    REPORT_FORMATS=h5 \
    ALGORITHM_SUBSTITUTION_POLICY=SIMILAR_VARIABLES \
    OMEX_METADATA_INPUT_FORMAT=rdfxml \
    OMEX_METADATA_OUTPUT_FORMAT=rdfxml-abbrev \
    OMEX_METADATA_SCHEMA=BioSimulations \
    VALIDATE_OMEX_MANIFESTS=1 \
    VALIDATE_SEDML=1 \
    VALIDATE_SEDML_MODELS=1 \
    VALIDATE_IMPORTED_MODEL_FILES=1 \
    VALIDATE_OMEX_METADATA=1 \
    VALIDATE_IMAGES=1 \
    VALIDATE_RESULTS=1 \
    COLLECT_COMBINE_ARCHIVE_RESULTS=0 \
    COLLECT_SED_DOCUMENT_RESULTS=0 \
    SAVE_PLOT_DATA=1 \
    H5_REPORTS_PATH=reports.h5 \
    REPORTS_PATH=reports.zip \
    VIZ_FORMATS=pdf \
    PLOTS_PATH=plots.zip \
    BUNDLE_OUTPUTS=1 \
    KEEP_INDIVIDUAL_OUTPUTS=1 \
    LOG=1 \
    LOG_PATH=log.yml \
    VERBOSE=1 \
    DEBUG=0
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 libgomp1 && rm -rf /var/lib/apt/lists/*
ARG VERSION
RUN python -c "from importlib.metadata import version; assert version('sbmlsim') == '$VERSION'" \
    && MPLCONFIGDIR=/opt/adapter/build-cache python cli.py --version
LABEL about.home="https://matthiaskoenig.github.io/sbmlsim/" \
      about.documentation="https://matthiaskoenig.github.io/sbmlsim/simulation/" \
      about.license="MIT AND CC-BY-SA-3.0" \
      about.license_file="https://github.com/matthiaskoenig/sbmlsim/blob/develop/LICENSE" \
      about.summary="Execute SBML time courses in COMBINE archives with sbmlsim" \
      about.tags="SBML,SED-ML,COMBINE" \
      base_image="python:3.14-slim-trixie" \
      maintainer="Matthias König" \
      software="sbmlsim" \
      software.version="${VERSION}" \
      version="${VERSION}" \
      org.opencontainers.image.title="sbmlsim" \
      org.opencontainers.image.source="https://github.com/matthiaskoenig/sbmlsim" \
      org.opencontainers.image.url="https://matthiaskoenig.github.io/sbmlsim/" \
      org.opencontainers.image.documentation="https://matthiaskoenig.github.io/sbmlsim/simulation/" \
      org.opencontainers.image.authors="Matthias König" \
      org.opencontainers.image.vendor="Matthias König" \
      org.opencontainers.image.description="Execute SBML time courses in COMBINE archives with sbmlsim" \
      org.opencontainers.image.licenses="MIT AND CC-BY-SA-3.0" \
      org.opencontainers.image.version="${VERSION}"
USER 0
ENTRYPOINT ["/opt/adapter/.venv/bin/python", "/opt/adapter/cli.py"]
