# Source this file to load external env vars (.env, $SINGULARITY_ENV_FILE, or ~/.config/singularity/default.env)
# and prepend $SINGULARITY_NODE_BIN (if set) to PATH:
#   source ./env.sh
_singularity_env_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -r "$_singularity_env_root/.env" ]; then
  set -a
  . "$_singularity_env_root/.env"
  set +a
elif [ -n "${SINGULARITY_ENV_FILE:-}" ] && [ -r "$SINGULARITY_ENV_FILE" ]; then
  set -a
  . "$SINGULARITY_ENV_FILE"
  set +a
elif [ -r "$HOME/.config/singularity/default.env" ]; then
  set -a
  . "$HOME/.config/singularity/default.env"
  set +a
fi

if [ -n "${SINGULARITY_NODE_BIN:-}" ]; then
  _singularity_node_dir="$SINGULARITY_NODE_BIN"
  if [ -f "$_singularity_node_dir" ]; then
    _singularity_node_dir="$(dirname "$_singularity_node_dir")"
  fi
  if [ -d "$_singularity_node_dir" ]; then
    case ":$PATH:" in
      *":$_singularity_node_dir:"*) ;;
      *) export PATH="$_singularity_node_dir:$PATH" ;;
    esac
  fi
  unset _singularity_node_dir
fi

unset _singularity_env_root
