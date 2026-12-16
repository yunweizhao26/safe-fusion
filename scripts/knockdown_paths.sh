KNOCKDOWN_ROOT="${KNOCKDOWN_ROOT:-artifacts/paper_evidence/benchmark_builds/knockdown}"
NORMAN_SCREEN="${NORMAN_SCREEN:-artifacts/paper_evidence/benchmark_builds/fold_specific/norman_crispra}"
NORMAN_KNOCKDOWN="${NORMAN_KNOCKDOWN:-${KNOCKDOWN_ROOT}/norman_screen}"

knockdown_paths() {
  local screen="$1"
  kd_screen="${screen}"
  if [[ "${screen}" == norman_crispra ]]; then
    input="${NORMAN_SCREEN}/corrupted.h5ad"
    coordinates="${NORMAN_SCREEN}/coordinates.parquet"
    splits="${NORMAN_SCREEN}/splits.parquet"
    truth="${NORMAN_SCREEN}/prepared.h5ad"
    methods_root="${NORMAN_SCREEN}/methods"
    label_root="${NORMAN_KNOCKDOWN}/masked"
    out="${NORMAN_KNOCKDOWN}/deployment"
    deploy_methods="${out}/methods"
    fit=(--fit-split development)
  else
    deployment_paths "${screen}"
    label_root="${methods_root}"
  fi
}

kd_standard_output() {
  if [[ "${kd_screen}" == norman_crispra ]]; then
    echo "${NORMAN_KNOCKDOWN}/standard_imputers/$1"
  else
    echo "${KNOCKDOWN_ROOT}/standard_imputers/$1/${kd_screen}"
  fi
}
