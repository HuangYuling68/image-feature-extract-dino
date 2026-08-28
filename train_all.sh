#!/usr/bin/env bash
set -u

PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/conda/envs/Hyl/bin/python}"
CONFIG_PATH="${CONFIG_PATH:-./configs.json}"
LOG_ROOT="${LOG_ROOT:-./outputs/batch_logs}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    --continue-on-error)
      CONTINUE_ON_ERROR=1
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found or not executable: $PYTHON_BIN" >&2
  exit 1
fi

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config file not found: $CONFIG_PATH" >&2
  exit 1
fi

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$LOG_ROOT/$RUN_STAMP"
mkdir -p "$LOG_DIR"

TASKS=(
  "automation_equipment_parts main_ic"
  "automation_equipment_parts backplane_slots"
  "automation_equipment_parts lcd_screen"
  "automation_equipment_parts power_components"
  "automation_equipment_parts io_channel_array"
  "automation_equipment_parts relay_array"
  "automation_equipment_parts communication_ports"
  "pipe_elbow bend_angle"
  "pipe_elbow surface_color"
  "pipe_elbow material_appearance"
  "pipe_elbow connection_type"
  "residual_current_device appearance_type"
  "residual_current_device pole_configuration"
  "safety_helmet reinforcement_ribs_visible"
  "safety_helmet smart_module_visible"
  "safety_helmet face_shield_visible"
  "safety_helmet color"
  "safety_helmet helmet_form"
)

SUMMARY_PATH="$LOG_DIR/summary.csv"
echo "category_name,attribute_name,status,exit_code,log_path" > "$SUMMARY_PATH"

echo "Python: $PYTHON_BIN"
echo "Batch log dir: $LOG_DIR"
echo "Total tasks: ${#TASKS[@]}"

for task in "${TASKS[@]}"; do
  read -r CATEGORY ATTRIBUTE <<< "$task"
  LOG_PATH="$LOG_DIR/${CATEGORY}_${ATTRIBUTE}.log"

  CMD=(
    "$PYTHON_BIN"
    "train.py"
    "--config" "$CONFIG_PATH"
    "--category_name" "$CATEGORY"
    "--attribute_name" "$ATTRIBUTE"
  )

  echo ""
  echo "==> Training category=$CATEGORY attribute=$ATTRIBUTE"
  printf '%q ' "${CMD[@]}"
  echo ""

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "$CATEGORY,$ATTRIBUTE,dry_run,0,$LOG_PATH" >> "$SUMMARY_PATH"
    continue
  fi

  "${CMD[@]}" 2>&1 | tee "$LOG_PATH"
  EXIT_CODE="${PIPESTATUS[0]}"

  if [[ "$EXIT_CODE" == "0" ]]; then
    STATUS="success"
  else
    STATUS="failed"
  fi

  echo "$CATEGORY,$ATTRIBUTE,$STATUS,$EXIT_CODE,$LOG_PATH" >> "$SUMMARY_PATH"

  if [[ "$EXIT_CODE" != "0" && "$CONTINUE_ON_ERROR" != "1" ]]; then
    echo "Training failed for category=$CATEGORY attribute=$ATTRIBUTE. See log: $LOG_PATH" >&2
    exit "$EXIT_CODE"
  fi
done

echo ""
echo "Batch training finished. Summary: $SUMMARY_PATH"
