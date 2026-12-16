PUBLISHED_ROOT="${PUBLISHED_ROOT:-artifacts/paper_evidence/inductive_analyses/comparators}"
PUBLISHED_MASKED=(pancreas_0 pancreas_1 pancreas_2 colon norman_crispra colon_cf_0 colon_cf_1 colon_cf_2)
PUBLISHED_DEPLOY=(deploy_pancreas_0 deploy_pancreas_1 deploy_pancreas_2 deploy_colon deploy_zebrafish deploy_norman_crispra deploy_adamson_crispri deploy_papalexi_eccite)
PUBLISHED_UNITS=("${PUBLISHED_MASKED[@]}" "${PUBLISHED_DEPLOY[@]}")

published_unit_paths() {
  local unit="$1" root
  local lf=artifacts/paper_evidence/benchmark_builds/fold_specific
  local deploy=artifacts/paper_evidence/downstream_deployment
  local colon=artifacts/tissue_benchmarks/colon/data/colon_epithelial
  recorded=""
  case "${unit}" in
    pancreas_*) root="${lf}/pancreas_crossfit/fold_${unit##*_}" ;;
    norman_crispra) root="${lf}/norman_crispra" ;;
    colon_cf_*) root=artifacts/paper_evidence/inductive_analyses/colon_crossfit/fold_${unit##*_} ;;
    colon)
      corrupted="${colon}/corrupted/mask_010.h5ad"
      coordinates="${colon}/coordinates/mask_010.parquet"
      splits="${colon}/splits.parquet"
      fits="${unit}"
      return 0
      ;;
    deploy_pancreas_*) root="${deploy}/pancreas/fold_${unit##*_}" ;;
    deploy_norman_crispra) root=artifacts/paper_evidence/benchmark_builds/knockdown/norman_screen/deployment ;;
    deploy_*) root="${deploy}/${unit#deploy_}" ;;
    *)
      echo "unknown unit ${unit}" >&2
      return 2
      ;;
  esac
  if [[ "${unit}" == deploy_* ]]; then
    corrupted="${root}/hybrid.h5ad"
    recorded="${root}/recorded.h5ad"
  else
    corrupted="${root}/corrupted.h5ad"
  fi
  coordinates="${root}/coordinates.parquet"
  splits="${root}/splits.parquet"
  fits="${unit}"
}
