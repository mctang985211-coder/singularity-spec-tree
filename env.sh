# Source this file to activate Node 24.9.0, pnpm 11.18.0, and Singularity env vars:
#   source ./env.sh
_singularity_env_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -d "/home/ROXY/.local/node-v24.9.0-linux-x64/bin" ]; then
  case ":$PATH:" in
    *":/home/ROXY/.local/node-v24.9.0-linux-x64/bin:"*) ;;
    *) export PATH="/home/ROXY/.local/node-v24.9.0-linux-x64/bin:$PATH" ;;
  esac
fi

if [ -r "$_singularity_env_root/.env" ]; then
  set -a
  . "$_singularity_env_root/.env"
  set +a
elif [ -r "$HOME/.config/singularity/default.env" ]; then
  set -a
  . "$HOME/.config/singularity/default.env"
  set +a
fi

unset _singularity_env_root
